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
EPOCHS_FINE = 20
BASE_DIR = "dataset"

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
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =============================
# DATASET
# =============================

train_dataset = datasets.ImageFolder(
    root=os.path.join(BASE_DIR, "train"),
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    root=os.path.join(BASE_DIR, "valid"),
    transform=val_test_transform
)

test_dataset = datasets.ImageFolder(
    root=os.path.join(BASE_DIR, "test"),
    transform=val_test_transform
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

# =============================
# MODEL
# =============================

model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)

# Freeze base
for param in model.features.parameters():
    param.requires_grad = False

# Replace classifier
in_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(in_features, len(CLASS_NAMES))

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = ReduceLROnPlateau(optimizer, patience=3, factor=0.3)

# =============================
# TRAIN FUNCTION
# =============================

def train_model(model, train_loader, val_loader, epochs):

    best_acc = 0
    best_model = copy.deepcopy(model.state_dict())
    patience_counter = 0

    history = {
        "train_acc": [],
        "val_acc": [],
        "train_loss": [],
        "val_loss": []
    }

    for epoch in range(epochs):

        # ===== TRAIN =====
        model.train()
        train_correct = 0
        train_total = 0
        train_loss_total = 0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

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
        val_correct = 0
        val_total = 0
        val_loss_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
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
              f"- Train Acc: {train_acc:.4f} "
              f"- Val Acc: {val_acc:.4f}")

        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_acc > best_acc:
            best_acc = val_acc
            best_model = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), "best_model.pth")
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= 7:
            print("Early stopping triggered")
            break

    model.load_state_dict(best_model)
    return model, history

# =============================
# TRAIN HEAD
# =============================

print("Training head...")
model, history_head = train_model(model, train_loader, val_loader, EPOCHS_HEAD)

# =============================
# FINE TUNING
# =============================

print("Fine tuning...")
model, history_fine = train_model(model, train_loader, val_loader, EPOCHS_FINE)

history = {
    "train_acc": history_head["train_acc"] + history_fine["train_acc"],
    "val_acc": history_head["val_acc"] + history_fine["val_acc"],
    "train_loss": history_head["train_loss"] + history_fine["train_loss"],
    "val_loss": history_head["val_loss"] + history_fine["val_loss"],
}

# Unfreeze 30% terakhir
total_layers = len(model.features)
for i, layer in enumerate(model.features):
    if i > int(total_layers * 0.7):
        for param in layer.parameters():
            param.requires_grad = True

optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-5)

model, history_fine2 = train_model(model, train_loader, val_loader, EPOCHS_FINE)


# =============================
# PLOT GRAPH
# =============================

epochs_range = range(1, len(history["train_acc"]) + 1)

plt.figure(figsize=(12,5))

# Accuracy
plt.subplot(1,2,1)
plt.plot(epochs_range, history["train_acc"], label="Train Accuracy")
plt.plot(epochs_range, history["val_acc"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training & Validation Accuracy")
plt.legend()

# Loss
plt.subplot(1,2,2)
plt.plot(epochs_range, history["train_loss"], label="Train Loss")
plt.plot(epochs_range, history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training & Validation Loss")
plt.legend()

plt.tight_layout()
plt.savefig("training_graph.png", dpi=300)
plt.show()

# =============================
# TEST
# =============================

model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

test_acc = correct / total
print(f"\nTest Accuracy: {test_acc:.4f}")

torch.save(model.state_dict(), "mobilenetv3_hama_final.pth")