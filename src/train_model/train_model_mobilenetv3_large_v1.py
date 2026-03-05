import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torch.optim.lr_scheduler import ReduceLROnPlateau

# =============================
# CONFIG
# =============================
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_HEAD = 15
EPOCHS_FINE = 25
BASE_DIR = "dataset"
EARLY_STOPPING = 7

CLASS_NAMES = [
    "ngengat",
    "padi",
    "ulat_grayak",
    "walang_sangit",
    "wereng_batang_coklat"
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================
# TRANSFORM
# =============================

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

# =============================
# DATASET
# =============================

train_dataset = datasets.ImageFolder(
    os.path.join(BASE_DIR, "train"),
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    os.path.join(BASE_DIR, "valid"),
    transform=val_transform
)

test_dataset = datasets.ImageFolder(
    os.path.join(BASE_DIR, "test"),
    transform=val_transform
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                          shuffle=True, num_workers=2, pin_memory=True)

val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                        num_workers=2, pin_memory=True)

test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE,
                         num_workers=2, pin_memory=True)

# =============================
# MODEL (MobileNetV3 Large)
# =============================

model = models.mobilenet_v3_large(
    weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1
)

# Freeze backbone
for param in model.features.parameters():
    param.requires_grad = False

in_features = model.classifier[3].in_features

model.classifier[3] = nn.Sequential(
    nn.Linear(in_features, 512),
    nn.ReLU(),
    nn.Dropout(0.4),
    nn.Linear(512, len(CLASS_NAMES))
)

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

# =============================
# TRAIN FUNCTION
# =============================

def train_model(model, optimizer, scheduler, epochs):

    best_acc = 0
    best_weights = copy.deepcopy(model.state_dict())
    patience_counter = 0

    history = {"train_acc":[], "val_acc":[],
               "train_loss":[], "val_loss":[]}

    for epoch in range(epochs):

        # ===== TRAIN =====
        model.train()
        train_correct, train_total, train_loss_total = 0, 0, 0

        for images, labels in train_loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss_total += loss.item()
            _, preds = torch.max(outputs, 1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

        train_acc = train_correct / train_total
        train_loss = train_loss_total / len(train_loader)

        # ===== VALID =====
        model.eval()
        val_correct, val_total, val_loss_total = 0, 0, 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss_total += loss.item()
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / val_total
        val_loss = val_loss_total / len(val_loader)

        scheduler.step(val_acc)

        print(f"Epoch [{epoch+1}/{epochs}] "
              f"Train Acc: {train_acc:.4f} "
              f"Val Acc: {val_acc:.4f}")

        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_acc > best_acc:
            best_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, "best_mobilenetv3_large.pth")
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= EARLY_STOPPING:
            print("Early stopping triggered.")
            break

    model.load_state_dict(best_weights)
    return model, history


# =============================
# TRAIN HEAD
# =============================

print("Training head...")

optimizer_head = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-3
)

scheduler_head = ReduceLROnPlateau(
    optimizer_head,
    mode='max',
    patience=3,
    factor=0.3
)

model, history_head = train_model(model, optimizer_head,
                                  scheduler_head, EPOCHS_HEAD)

# =============================
# UNFREEZE 30% TERAKHIR
# =============================

total_layers = len(model.features)
for i, layer in enumerate(model.features):
    if i > int(total_layers * 0.7):
        for param in layer.parameters():
            param.requires_grad = True

# =============================
# FINE TUNING
# =============================

print("Fine tuning...")

optimizer_fine = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=3e-5
)

scheduler_fine = ReduceLROnPlateau(
    optimizer_fine,
    mode='max',
    patience=3,
    factor=0.3
)

model, history_fine = train_model(model, optimizer_fine,
                                  scheduler_fine, EPOCHS_FINE)

# =============================
# PLOT TRAINING HISTORY
# =============================

def plot_history(history_head, history_fine):

    # Gabungkan history head + fine
    train_acc = history_head["train_acc"] + history_fine["train_acc"]
    val_acc   = history_head["val_acc"]   + history_fine["val_acc"]

    train_loss = history_head["train_loss"] + history_fine["train_loss"]
    val_loss   = history_head["val_loss"]   + history_fine["val_loss"]

    epochs = range(1, len(train_acc) + 1)

    plt.figure()
    plt.plot(epochs, train_acc)
    plt.plot(epochs, val_acc)
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend(["Train", "Validation"])
    plt.show()

    plt.figure()
    plt.plot(epochs, train_loss)
    plt.plot(epochs, val_loss)
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(["Train", "Validation"])
    plt.show()


plot_history(history_head, history_fine)

# =============================
# TEST
# =============================

model.eval()
correct, total = 0, 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

print(f"\nTest Accuracy: {correct/total:.4f}")

torch.save(model.state_dict(), "best_model/mobilenetv3_large_final_v1.pth")