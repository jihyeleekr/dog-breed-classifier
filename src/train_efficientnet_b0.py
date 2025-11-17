import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models import EfficientNet_B0_Weights
from PIL import Image
import scipy.io as sio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix

# -------------------- Config --------------------

BATCH_SIZE = 32
NUM_CLASSES = 120

TOTAL_EPOCHS = 30
WARMUP_EPOCHS = 5 
HEAD_LR_WARMUP = 1e-3

BACKBONE_LR = 5e-5   
HEAD_LR = 5e-4        
WEIGHT_DECAY = 1e-4

IMG_SIZE = 224
RESIZE_SIZE = 256

ENABLE_MIXUP = True
MIXUP_ALPHA = 0.2

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
IMAGES_ROOT = os.path.join(DATA_DIR, "Images")
LISTS_ROOT = DATA_DIR

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------------------- Dataset --------------------

class StanfordDogsDataset(Dataset):
    def __init__(self, images_root, list_mat_path, transform=None):
        self.images_root = images_root
        self.transform = transform

        mat = sio.loadmat(list_mat_path)
        file_list = mat["file_list"]
        labels = mat["labels"].reshape(-1)

        self.img_paths = [
            os.path.join(images_root, file_list[i][0][0])
            for i in range(len(labels))
        ]
        self.labels = [int(labels[i]) - 1 for i in range(len(labels))]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = Image.open(self.img_paths[idx]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx]


def get_dataloaders(batch_size=BATCH_SIZE):
    train_transform = transforms.Compose([
        transforms.Resize((RESIZE_SIZE, RESIZE_SIZE)),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(
            degrees=10,
            translate=(0.05, 0.05),
            scale=(0.9, 1.1),
        ),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    test_transform = transforms.Compose([
        transforms.Resize((RESIZE_SIZE, RESIZE_SIZE)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    train_dataset = StanfordDogsDataset(
        IMAGES_ROOT,
        os.path.join(LISTS_ROOT, "train_list.mat"),
        transform=train_transform,
    )
    test_dataset = StanfordDogsDataset(
        IMAGES_ROOT,
        os.path.join(LISTS_ROOT, "test_list.mat"),
        transform=test_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    return train_loader, test_loader


# -------------------- Model --------------------

def build_efficientnet_b0(num_classes=NUM_CLASSES):
    model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.4, inplace=True),
        nn.Linear(in_features, num_classes),
    )

    # 처음엔 feature 전부 freeze (warmup 단계)
    for p in model.features.parameters():
        p.requires_grad = False

    return model


# -------------------- Mixup --------------------

def mixup_data(x, y, alpha=MIXUP_ALPHA):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# -------------------- Train / Eval utils --------------------

def accuracy(outputs, labels):
    preds = outputs.argmax(dim=1)
    return (preds == labels).float().mean().item()


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, total_acc = 0.0, 0.0

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        if ENABLE_MIXUP:
            images_mix, y_a, y_b, lam = mixup_data(images, labels, MIXUP_ALPHA)
            outputs = model(images_mix)
            loss = mixup_criterion(criterion, outputs, y_a, y_b, lam)
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_acc += accuracy(outputs, labels)

    return total_loss / len(loader), total_acc / len(loader)


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, total_acc = 0.0, 0.0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            total_acc += accuracy(outputs, labels)

    return total_loss / len(loader), total_acc / len(loader)


def run_phase(model,
              train_loader,
              test_loader,
              criterion,
              optimizer,
              scheduler,
              start_epoch,
              num_epochs,
              train_losses,
              val_losses,
              train_accs,
              val_accs,
              lrs,
              best_acc,
              best_epoch,
              ckpt_path):
    epoch = start_epoch
    for i in range(num_epochs):
        lr = optimizer.param_groups[-1]["lr"]
        lrs.append(lr)

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer
        )
        val_loss, val_acc = evaluate(model, test_loader, criterion)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(
            f"Epoch {epoch:02d}: "
            f"Train Loss={train_loss:.4f}, Train Acc={train_acc*100:.2f}%, "
            f"Val Loss={val_loss:.4f}, Val Acc={val_acc*100:.2f}%, "
            f"LR={lr:.6f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)

        scheduler.step()
        epoch += 1

    return model, best_acc, best_epoch, epoch


# -------------------- Plotting --------------------

def plot_curves(train_losses, val_losses, train_accs, val_accs, lrs,
                best_epoch, best_acc, out_base):
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(8, 10))

    # Loss
    plt.subplot(2, 1, 1)
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Valid Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Accuracy
    plt.subplot(2, 1, 2)
    plt.plot(epochs, [a * 100 for a in train_accs], label="Train Accuracy")
    plt.plot(epochs, [a * 100 for a in val_accs], label="Valid Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Training and Validation Accuracy")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.axvline(best_epoch, color="tab:blue", linestyle="--", alpha=0.6)
    plt.text(
        best_epoch + 0.2,
        best_acc * 100,
        f"Best: {best_acc*100:.2f}%\n(Epoch {best_epoch})",
        fontsize=9,
        va="bottom",
    )

    plt.tight_layout()
    plt.savefig(out_base + ".png", dpi=200)
    plt.savefig(out_base + ".pdf", dpi=200)
    plt.close()

    # LR plot
    ep = range(1, len(lrs) + 1)
    plt.figure(figsize=(6, 4))
    plt.plot(ep, lrs, marker="o")
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("Learning Rate Schedule")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_base + "_lr.png", dpi=200)
    plt.savefig(out_base + "_lr.pdf", dpi=200)
    plt.close()


# -------------------- Per-class stats / Confusion Matrix --------------------

def get_class_names(dataset, num_classes):
    class_names = [""] * num_classes
    seen = [False] * num_classes
    for path, label in zip(dataset.img_paths, dataset.labels):
        if not seen[label]:
            breed = os.path.basename(os.path.dirname(path))
            class_names[label] = breed
            seen[label] = True
        if all(seen):
            break
    return class_names


def per_class_accuracy(model, loader, num_classes):
    correct = torch.zeros(num_classes, dtype=torch.long)
    total = torch.zeros(num_classes, dtype=torch.long)
    model.eval()
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(images)
            preds = outputs.argmax(dim=1)

            all_labels.append(labels.cpu())
            all_preds.append(preds.cpu())

            for l, p in zip(labels, preds):
                total[l] += 1
                if p == l:
                    correct[l] += 1

    all_labels = torch.cat(all_labels).numpy()
    all_preds = torch.cat(all_preds).numpy()

    acc = correct.float() / total.clamp(min=1).float()
    return acc.cpu().numpy(), correct.cpu().numpy(), total.cpu().numpy(), all_labels, all_preds


def plot_per_class_accuracy(acc, class_names, out_base):
    idx = np.argsort(acc)
    acc_sorted = acc[idx]
    names_sorted = [class_names[i] for i in idx]

    plt.figure(figsize=(16, 6))
    plt.bar(range(len(acc_sorted)), acc_sorted * 100.0)
    plt.ylabel("Accuracy (%)")
    plt.xlabel("Breed (sorted by accuracy)")
    plt.title("Per-class Accuracy on Validation Set")
    plt.xticks(range(len(acc_sorted)), names_sorted, rotation=90, fontsize=5)
    plt.tight_layout()
    plt.savefig(out_base + ".png", dpi=200)
    plt.savefig(out_base + ".pdf", dpi=200)
    plt.close()

    print("\nTop 10 easiest breeds:")
    for i in idx[::-1][:10]:
        print(f"{class_names[i]:30s}  {acc[i]*100:5.2f}%")

    print("\nTop 10 hardest breeds:")
    for i in idx[:10]:
        print(f"{class_names[i]:30s}  {acc[i]*100:5.2f}%")


def plot_confusion_matrix(all_labels, all_preds, out_base, num_classes):
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))
    cm_norm = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    plt.figure(figsize=(10, 8))
    im = plt.imshow(cm_norm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title("Confusion Matrix (normalized)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(out_base + ".png", dpi=200)
    plt.savefig(out_base + ".pdf", dpi=200)
    plt.close()


# -------------------- Main --------------------

def main():
    train_loader, test_loader = get_dataloaders(BATCH_SIZE)
    model = build_efficientnet_b0(NUM_CLASSES).to(DEVICE)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # ---------- Stage 1: head-only warmup ----------
    head_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and "classifier" in n
    ]
    optimizer1 = optim.AdamW(
        [{"params": head_params, "lr": HEAD_LR_WARMUP}],
        weight_decay=WEIGHT_DECAY,
    )
    scheduler1 = optim.lr_scheduler.CosineAnnealingLR(
        optimizer1, T_max=WARMUP_EPOCHS, eta_min=1e-5
    )

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    lrs = []
    best_acc = 0.0
    best_epoch = 0

    ckpt_path = os.path.join(PROJECT_DIR, "efficientnet_b0_best.pth")

    model, best_acc, best_epoch, next_epoch = run_phase(
        model,
        train_loader,
        test_loader,
        criterion,
        optimizer1,
        scheduler1,
        start_epoch=1,
        num_epochs=WARMUP_EPOCHS,
        train_losses=train_losses,
        val_losses=val_losses,
        train_accs=train_accs,
        val_accs=val_accs,
        lrs=lrs,
        best_acc=best_acc,
        best_epoch=best_epoch,
        ckpt_path=ckpt_path,
    )

    # ---------- Stage 2: full fine-tuning ----------
    for p in model.features.parameters():
        p.requires_grad = True

    backbone_params = []
    head_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "classifier" in name:
            head_params.append(p)
        else:
            backbone_params.append(p)

    optimizer2 = optim.AdamW(
        [
            {"params": backbone_params, "lr": BACKBONE_LR},
            {"params": head_params, "lr": HEAD_LR},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    scheduler2 = optim.lr_scheduler.CosineAnnealingLR(
        optimizer2,
        T_max=TOTAL_EPOCHS - WARMUP_EPOCHS,
        eta_min=1e-6,
    )

    model, best_acc, best_epoch, _ = run_phase(
        model,
        train_loader,
        test_loader,
        criterion,
        optimizer2,
        scheduler2,
        start_epoch=next_epoch,
        num_epochs=TOTAL_EPOCHS - WARMUP_EPOCHS,
        train_losses=train_losses,
        val_losses=val_losses,
        train_accs=train_accs,
        val_accs=val_accs,
        lrs=lrs,
        best_acc=best_acc,
        best_epoch=best_epoch,
        ckpt_path=ckpt_path,
    )

    plot_base = os.path.join(PROJECT_DIR, "efficientnet_b0_training_plots")
    plot_curves(
        train_losses,
        val_losses,
        train_accs,
        val_accs,
        lrs,
        best_epoch,
        best_acc,
        plot_base,
    )

    print(f"\nBest Validation Accuracy: {best_acc*100:.2f}% (Epoch {best_epoch})")
    print(f"Plots saved to {plot_base}*.png and {plot_base}*.pdf")

    # ---------- Best Model per-class & confusion matrix ----------
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.to(DEVICE)

    class_names = get_class_names(train_loader.dataset, NUM_CLASSES)
    acc_per_class, correct_per_class, total_per_class, all_labels, all_preds = \
        per_class_accuracy(model, test_loader, NUM_CLASSES)

    per_class_out = os.path.join(
        PROJECT_DIR, "efficientnet_b0_per_class_accuracy"
    )
    plot_per_class_accuracy(acc_per_class, class_names, per_class_out)
    print(f"Per-class accuracy plots saved to {per_class_out}.png/.pdf")

    cm_out = os.path.join(PROJECT_DIR, "efficientnet_b0_confusion_matrix")
    plot_confusion_matrix(all_labels, all_preds, cm_out, NUM_CLASSES)
    print(f"Confusion matrix plots saved to {cm_out}.png/.pdf")


if __name__ == "__main__":
    main()
