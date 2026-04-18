from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_recall_fscore_support,
    ConfusionMatrixDisplay,
)
import matplotlib.ticker as mticker
import matplotlib.pyplot as plt
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image

import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe for servers


IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 25   # Phase 1 total (5 frozen warmup + 20 differential LR)
FINETUNE_EPOCHS = 10   # Phase 2: full fine-tuning at very low LR


# ──────────────────────────────────────────────────────────────────────────────
# SHARED INFERENCE TRANSFORM
# ──────────────────────────────────────────────────────────────────────────────

INFERENCE_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


# ──────────────────────────────────────────────────────────────────────────────
# ENSEMBLE MODEL  —  Swin-T  +  EfficientNet-B1
# ──────────────────────────────────────────────────────────────────────────────

class SwinEfficientEnsemble(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()

        # ── Swin Transformer Tiny ──────────────────────────────────────────
        swin = models.swin_t(weights=models.Swin_T_Weights.DEFAULT)
        swin_in = swin.head.in_features          # 768
        swin.head = nn.Identity()
        self.swin_backbone = swin
        self.swin_proj = nn.Sequential(
            nn.Linear(swin_in, 512),
            nn.GELU(),
            nn.Dropout(0.3),
        )

        # ── EfficientNet-B1 ───────────────────────────────────────────────
        eff = models.efficientnet_b1(
            weights=models.EfficientNet_B1_Weights.DEFAULT)
        eff_in = eff.classifier[1].in_features  # 1280
        eff.classifier = nn.Identity()
        self.eff_backbone = eff
        self.eff_proj = nn.Sequential(
            nn.Linear(eff_in, 512),
            nn.GELU(),
            nn.Dropout(0.3),
        )

        # ── Fusion head ───────────────────────────────────────────────────
        self.fusion_head = nn.Sequential(
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        swin_feat = self.swin_proj(self.swin_backbone(x))
        eff_feat = self.eff_proj(self.eff_backbone(x))
        fused = torch.cat([swin_feat, eff_feat], dim=1)
        return self.fusion_head(fused)


def build_model(num_classes: int) -> SwinEfficientEnsemble:
    return SwinEfficientEnsemble(num_classes)


# ──────────────────────────────────────────────────────────────────────────────
# FREEZE / UNFREEZE HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def _is_head(name: str) -> bool:
    return any(k in name for k in ("swin_proj", "eff_proj", "fusion_head"))


def freeze_backbone(model: SwinEfficientEnsemble):
    for name, param in model.named_parameters():
        param.requires_grad = _is_head(name)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  [Freeze] Trainable params: {trainable / 1e6:.1f}M (heads only)")


def unfreeze_all(model: SwinEfficientEnsemble):
    for param in model.parameters():
        param.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"  [Unfreeze] Trainable params: {trainable / 1e6:.1f}M (full ensemble)")


# ──────────────────────────────────────────────────────────────────────────────
# TRAIN / VALIDATE
# ──────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device, scaler):
    model.train()
    total_loss, correct = 0, 0
    use_amp = device.type == "cuda"

    for images, labels in tqdm(loader, leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        correct += (outputs.argmax(1) == labels).sum().item()

    return total_loss / len(loader), correct / len(loader.dataset)


def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct = 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()

    return total_loss / len(loader), correct / len(loader.dataset)


# ──────────────────────────────────────────────────────────────────────────────
# TEST-TIME AUGMENTATION (TTA)
# ──────────────────────────────────────────────────────────────────────────────

def tta_predict(model, image_tensor, device, n_aug=7):
    tta_transforms = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
    ])

    model.eval()
    preds = []

    with torch.no_grad():
        preds.append(torch.softmax(model(image_tensor.to(device)), dim=1))

        for _ in range(n_aug - 1):
            aug_img = _augment_normalized_tensor(
                image_tensor.squeeze(0), tta_transforms)
            aug_img = aug_img.unsqueeze(0).to(device)
            preds.append(torch.softmax(model(aug_img), dim=1))

    return torch.stack(preds).mean(0)


def _augment_normalized_tensor(tensor, aug_transform):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img = (tensor * std + mean).clamp(0, 1)
    pil = transforms.ToPILImage()(img)
    pil = aug_transform(pil)
    result = transforms.ToTensor()(pil)
    result = transforms.Normalize([0.485, 0.456, 0.406],
                                  [0.229, 0.224, 0.225])(result)
    return result


# ──────────────────────────────────────────────────────────────────────────────
# METRICS & VISUALISATION
# ──────────────────────────────────────────────────────────────────────────────

# ── 1. Accuracy / Loss curves ─────────────────────────────────────────────────

def plot_accuracy_loss(
    train_accs, val_accs,
    train_losses, val_losses,
    phase_label: str = "",
    save_path: str = "accuracy_loss_curve.png",
):
    """
    Save a two-panel figure:
      • Left  — Train vs Val accuracy over epochs
      • Right — Train vs Val loss over epochs

    Parameters
    ----------
    train_accs   : list[float]  — per-epoch training accuracy (0–1)
    val_accs     : list[float]  — per-epoch validation accuracy (0–1)
    train_losses : list[float]  — per-epoch training loss
    val_losses   : list[float]  — per-epoch validation loss
    phase_label  : str          — optional title suffix, e.g. "Phase 1b"
    save_path    : str          — output PNG path
    """
    epochs = range(1, len(train_accs) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"Training Curves — {phase_label}" if phase_label else "Training Curves",
        fontsize=14, fontweight="bold", y=1.01,
    )

    # Accuracy panel
    ax = axes[0]
    ax.plot(epochs, [a * 100 for a in train_accs],
            "b-o", markersize=4, label="Train Acc")
    ax.plot(epochs, [a * 100 for a in val_accs],
            "r-s", markersize=4, label="Val Acc")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

    # Loss panel
    ax = axes[1]
    ax.plot(epochs, train_losses, "b-o", markersize=4, label="Train Loss")
    ax.plot(epochs, val_losses,   "r-s", markersize=4, label="Val Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  📊 Accuracy/Loss curve saved → {save_path}")


# ── 2. Confusion matrix ───────────────────────────────────────────────────────

def plot_confusion_matrix(
    model,
    loader,
    device,
    class_names: list[str],
    save_path: str = "confusion_matrix.png",
    normalize: bool = True,
    max_display_classes: int = 40,
):
    
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="  Building confusion matrix", leave=False):
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(1).cpu()
            all_preds.append(preds)
            all_labels.append(labels)

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()

    cm = confusion_matrix(all_labels, all_preds)
    if normalize:
        cm_plot = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
    else:
        cm_plot = cm

    n_classes = len(class_names)
    fig_size = max(10, min(n_classes * 0.55, 40))
    annotate = n_classes <= max_display_classes

    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm_plot,
        display_labels=class_names,
    )
    disp.plot(
        ax=ax,
        colorbar=True,
        xticks_rotation="vertical",
        values_format=".2f" if normalize else "d",
        include_values=annotate,
    )
    title = "Confusion Matrix (row-normalised)" if normalize else "Confusion Matrix (counts)"
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  📊 Confusion matrix saved → {save_path}")


# ── 3. Per-class precision / recall / F1 ─────────────────────────────────────

def compute_and_save_metrics(
    model,
    loader,
    device,
    class_names: list[str],
    save_txt_path: str = "classification_report.txt",
    save_bar_path: str = "per_class_metrics.png",
    top_n_bar: int = 30,
):
  
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="  Computing metrics", leave=False):
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(1).cpu()
            all_preds.append(preds)
            all_labels.append(labels)

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()

    # ── Text report ───────────────────────────────────────────────────────
    report = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    with open(save_txt_path, "w") as fh:
        fh.write(report)
    print(f"  📄 Classification report saved → {save_txt_path}")
    print("\n" + report)

    # ── Per-class arrays ──────────────────────────────────────────────────
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds,
        labels=list(range(len(class_names))),
        zero_division=0,
    )

    # Sort by F1 descending; optionally limit to top_n_bar
    order = np.argsort(f1)[::-1]
    if len(class_names) > top_n_bar:
        order = order[:top_n_bar]
        chart_title = f"Top-{top_n_bar} Classes by F1 Score"
    else:
        chart_title = "Per-Class Precision / Recall / F1"

    names_sorted = [class_names[i] for i in order]
    precision_sorted = precision[order]
    recall_sorted = recall[order]
    f1_sorted = f1[order]

    # ── Bar chart ─────────────────────────────────────────────────────────
    y = np.arange(len(names_sorted))
    height = 0.25

    fig_h = max(8, len(names_sorted) * 0.38)
    fig, ax = plt.subplots(figsize=(12, fig_h))

    ax.barh(y + height,     precision_sorted, height,
            label="Precision", color="#4C72B0")
    ax.barh(y,              recall_sorted,    height,
            label="Recall",    color="#55A868")
    ax.barh(y - height,     f1_sorted,        height,
            label="F1 Score",  color="#C44E52")

    ax.set_yticks(y)
    ax.set_yticklabels(names_sorted, fontsize=8)
    ax.set_xlabel("Score")
    ax.set_xlim(0, 1.05)
    ax.set_title(chart_title, fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_bar_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  📊 Per-class metrics bar chart saved → {save_bar_path}")

    # Return macro averages for a quick summary
    macro = dict(
        precision=float(precision.mean()),
        recall=float(recall.mean()),
        f1=float(f1.mean()),
    )
    print(f"\n  Macro averages — Precision: {macro['precision']:.4f} | "
          f"Recall: {macro['recall']:.4f} | F1: {macro['f1']:.4f}")
    return macro


# ── 4. One-shot full evaluation helper ───────────────────────────────────────

def evaluate_model(
    model,
    loader,
    device,
    class_names: list[str],
    output_prefix: str = "eval",
):
    """
    Convenience wrapper: runs confusion matrix + metrics in one call.
    All output files are prefixed with `output_prefix`.

    Usage after training:
        evaluate_model(model, val_loader, device, class_names)
    """
    print(f"\n{'='*60}")
    print("  Full Evaluation (Confusion Matrix + Classification Report)")
    print(f"{'='*60}")

    plot_confusion_matrix(
        model, loader, device, class_names,
        save_path=f"{output_prefix}_confusion_matrix.png",
        normalize=True,
    )
    compute_and_save_metrics(
        model, loader, device, class_names,
        save_txt_path=f"{output_prefix}_classification_report.txt",
        save_bar_path=f"{output_prefix}_per_class_metrics.png",
    )


# ──────────────────────────────────────────────────────────────────────────────
# GENERIC EPOCH-BASED PHASE RUNNER  (now returns history lists)
# ──────────────────────────────────────────────────────────────────────────────

def run_phase(phase_name, model, train_loader, val_loader,
              optimizer, criterion, scheduler, scaler,
              device, num_epochs, best_acc, save_path="best_model.pth"):
    """
    Returns
    -------
    best_acc     : float
    history      : dict with keys train_acc, val_acc, train_loss, val_loss
                   (each a list of per-epoch values for the phase)
    """
    print(f"\n{'='*60}")
    print(f"  {phase_name}")
    print(f"{'='*60}")

    history = dict(train_acc=[], val_acc=[], train_loss=[], val_loss=[])

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, scaler
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\n  Epoch {epoch + 1}/{num_epochs}  |  LR: {current_lr:.2e}")
        print(
            f"    Train — Loss: {train_loss:.4f} | Acc: {train_acc * 100:.2f}%")
        print(
            f"    Val   — Loss: {val_loss:.4f}   | Acc: {val_acc * 100:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"    ✅ New best saved! (Val Acc: {best_acc * 100:.2f}%)")

    return best_acc, history


# ──────────────────────────────────────────────────────────────────────────────
# MAIN TRAINING
# ──────────────────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    base_path = r"C:\Users\kriti\Downloads\PlantVillage"
    train_dir = os.path.join(base_path, "train")
    val_dir = os.path.join(base_path, "val")

    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
        transforms.RandomGrayscale(p=0.05),
        transforms.GaussianBlur(3, sigma=(0.1, 1.5)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
    val_dataset = datasets.ImageFolder(
        val_dir,   transform=INFERENCE_TRANSFORM)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE,
        num_workers=4, pin_memory=True
    )

    class_names = train_dataset.classes
    with open("labels.txt", "w") as f:
        f.write("\n".join(class_names))
    print(f"Classes  : {len(class_names)}")

    model = build_model(len(class_names)).to(device)
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"Total params: {total_params:.1f}M  (Swin-T + EfficientNet-B1 ensemble)")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))
    best_acc = 0.0

    # Accumulate history across all phases for a combined curve at the end
    all_train_acc, all_val_acc = [], []
    all_train_loss, all_val_loss = [], []

    # ──────────────────────────────────────────────────────────────────────
    # PHASE 1a — Head warmup, 5 epochs
    # ──────────────────────────────────────────────────────────────────────
    freeze_backbone(model)

    optimizer_warmup = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=3e-4, weight_decay=1e-4
    )
    scheduler_warmup = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_warmup, T_max=5, eta_min=1e-5
    )
    best_acc, hist_1a = run_phase(
        "PHASE 1a — Head Warmup (5 epochs | both backbones frozen)",
        model, train_loader, val_loader,
        optimizer_warmup, criterion, scheduler_warmup, scaler,
        device, num_epochs=5, best_acc=best_acc
    )

    plot_accuracy_loss(
        hist_1a["train_acc"], hist_1a["val_acc"],
        hist_1a["train_loss"], hist_1a["val_loss"],
        phase_label="Phase 1a — Head Warmup",
        save_path="phase1a_curves.png",
    )
    all_train_acc += hist_1a["train_acc"]
    all_val_acc += hist_1a["val_acc"]
    all_train_loss += hist_1a["train_loss"]
    all_val_loss += hist_1a["val_loss"]

    # ──────────────────────────────────────────────────────────────────────
    # PHASE 1b — Differential LR, 20 epochs
    # ──────────────────────────────────────────────────────────────────────
    unfreeze_all(model)

    backbone_params = [p for n, p in model.named_parameters()
                       if not _is_head(n)]
    head_params = [p for n, p in model.named_parameters() if _is_head(n)]

    optimizer_p1 = optim.AdamW([
        {"params": backbone_params, "lr": 5e-5, "weight_decay": 1e-4},
        {"params": head_params,     "lr": 3e-4, "weight_decay": 1e-4},
    ])
    scheduler_p1 = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_p1, T_max=20, eta_min=1e-6
    )
    best_acc, hist_1b = run_phase(
        "PHASE 1b — Differential LR (20 epochs | all layers)",
        model, train_loader, val_loader,
        optimizer_p1, criterion, scheduler_p1, scaler,
        device, num_epochs=20, best_acc=best_acc
    )

    plot_accuracy_loss(
        hist_1b["train_acc"], hist_1b["val_acc"],
        hist_1b["train_loss"], hist_1b["val_loss"],
        phase_label="Phase 1b — Differential LR",
        save_path="phase1b_curves.png",
    )
    all_train_acc += hist_1b["train_acc"]
    all_val_acc += hist_1b["val_acc"]
    all_train_loss += hist_1b["train_loss"]
    all_val_loss += hist_1b["val_loss"]

    # ──────────────────────────────────────────────────────────────────────
    # PHASE 2 — Fine-tuning, 10 epochs (OneCycleLR)
    # ──────────────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  Loading best checkpoint for fine-tuning phase...")
    print(f"{'='*60}")
    model.load_state_dict(
        torch.load("best_model.pth", map_location=device, weights_only=True)
    )

    optimizer_ft = optim.AdamW(
        model.parameters(), lr=5e-6, weight_decay=1e-5
    )
    scheduler_ft = torch.optim.lr_scheduler.OneCycleLR(
        optimizer_ft,
        max_lr=2e-5,
        steps_per_epoch=len(train_loader),
        epochs=FINETUNE_EPOCHS,
        pct_start=0.2,
        anneal_strategy="cos"
    )

    print(f"\n{'='*60}")
    print("  PHASE 2 — Fine-Tuning (10 epochs | OneCycleLR)")
    print(f"{'='*60}")

    use_amp = device.type == "cuda"

    hist_ft = dict(train_acc=[], val_acc=[], train_loss=[], val_loss=[])

    for epoch in range(FINETUNE_EPOCHS):
        model.train()
        total_loss, correct = 0, 0

        for images, labels in tqdm(train_loader, leave=False):
            images, labels = images.to(device), labels.to(device)
            optimizer_ft.zero_grad()

            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer_ft)
            scaler.update()
            scheduler_ft.step()   # per-batch for OneCycleLR

            total_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()

        train_acc = correct / len(train_loader.dataset)
        train_loss = total_loss / len(train_loader)

        val_loss, val_acc = validate(model, val_loader, criterion, device)
        current_lr = optimizer_ft.param_groups[0]["lr"]

        hist_ft["train_acc"].append(train_acc)
        hist_ft["val_acc"].append(val_acc)
        hist_ft["train_loss"].append(train_loss)
        hist_ft["val_loss"].append(val_loss)

        print(
            f"\n  Epoch {epoch + 1}/{FINETUNE_EPOCHS}  |  LR: {current_lr:.2e}")
        print(
            f"    Train — Loss: {train_loss:.4f} | Acc: {train_acc * 100:.2f}%")
        print(
            f"    Val   — Loss: {val_loss:.4f}   | Acc: {val_acc * 100:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_model.pth")
            print(f"    ✅ New best saved! (Val Acc: {best_acc * 100:.2f}%)")

    plot_accuracy_loss(
        hist_ft["train_acc"], hist_ft["val_acc"],
        hist_ft["train_loss"], hist_ft["val_loss"],
        phase_label="Phase 2 — Fine-Tuning",
        save_path="phase2_curves.png",
    )
    all_train_acc += hist_ft["train_acc"]
    all_val_acc += hist_ft["val_acc"]
    all_train_loss += hist_ft["train_loss"]
    all_val_loss += hist_ft["val_loss"]

    # Combined curve spanning all 35 epochs
    plot_accuracy_loss(
        all_train_acc, all_val_acc,
        all_train_loss, all_val_loss,
        phase_label="All Phases Combined (35 epochs)",
        save_path="all_phases_curves.png",
    )

    print(f"\n✅ All training complete. Best Val Acc: {best_acc * 100:.2f}%")

    # ──────────────────────────────────────────────────────────────────────
    # POST-TRAINING EVALUATION on val set with best checkpoint
    # ──────────────────────────────────────────────────────────────────────
    print("\nLoading best checkpoint for final evaluation...")
    model.load_state_dict(
        torch.load("best_model.pth", map_location=device, weights_only=True)
    )
    evaluate_model(model, val_loader, device,
                   class_names, output_prefix="final")


# ──────────────────────────────────────────────────────────────────────────────
# INTERACTIVE TESTING
# ──────────────────────────────────────────────────────────────────────────────

def interactive_predict():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open("labels.txt") as f:
        class_names = f.read().splitlines()

    model = build_model(len(class_names))
    state_dict = torch.load(
        "best_model.pth", map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    print("\n🌿 Plant Disease Detection Ready! (Swin-T + EfficientNet-B1 Ensemble + TTA)")
    print("👉 Enter image path OR type 'exit'\n")

    while True:
        img_path = input("📂 Enter image path: ").strip().strip('"')

        if img_path.lower() == "exit":
            print("👋 Exiting...")
            break

        if not os.path.exists(img_path):
            print("❌ File not found\n")
            continue

        try:
            image = Image.open(img_path).convert("RGB")
            image_tensor = INFERENCE_TRANSFORM(image).unsqueeze(0)
            probs = tta_predict(model, image_tensor, device, n_aug=7)
            top3 = torch.topk(probs, 3)

            print("\n🌿 Top Predictions:")
            for i in range(3):
                idx = top3.indices[0][i].item()
                conf = top3.values[0][i].item() * 100
                print(f"  {i + 1}. {class_names[idx]:<45} ({conf:.2f}%)")

            if top3.values[0][0].item() * 100 < 50:
                print(
                    "  ⚠️  Low confidence — image may be unclear or out-of-distribution.")
            print()

        except Exception as e:
            print("⚠️ Error:", e)


# ──────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    main()
    interactive_predict()
