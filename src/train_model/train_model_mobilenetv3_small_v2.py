import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# =============================
# CONFIG
# =============================

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_HEAD = 15
EPOCHS_FINE = 20
BASE_DIR = "dataset"
EARLY_STOPPING = 7

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================
# TRANSFORM
# =============================

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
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

train_dataset = datasets.ImageFolder(os.path.join(BASE_DIR, "train"), transform=train_transform)
val_dataset   = datasets.ImageFolder(os.path.join(BASE_DIR, "valid"), transform=val_test_transform)
test_dataset  = datasets.ImageFolder(os.path.join(BASE_DIR, "test"),  transform=val_test_transform)

CLASS_NAMES = train_dataset.classes
num_classes = len(CLASS_NAMES)

print("Detected Classes:", CLASS_NAMES)
print("Number of Classes:", num_classes)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE)

# =============================
# MODEL
# =============================

model = models.mobilenet_v3_small(
    weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
)

for param in model.features.parameters():
    param.requires_grad = False

in_features = model.classifier[3].in_features

model.classifier[3] = nn.Sequential(
    nn.Linear(in_features, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, num_classes)
)

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

# =============================
# TRAIN FUNCTION
# =============================

def train_model(model, train_loader, val_loader, optimizer, scheduler, epochs):

    best_acc = 0
    best_model = copy.deepcopy(model.state_dict())
    patience_counter = 0

    for epoch in range(epochs):

        # TRAIN
        model.train()
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            preds = torch.argmax(outputs, 1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

        train_acc = train_correct / train_total

        # VALIDATION
        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)
                preds = torch.argmax(outputs, 1)

                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / val_total

        scheduler.step(val_acc)

        print(f"Epoch [{epoch+1}/{epochs}] "
              f"- Train Acc: {train_acc:.4f} "
              f"- Val Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_model = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), "best_model_mobilenetv3_small_v4.pth")
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= EARLY_STOPPING:
            print("Early stopping triggered")
            break

    model.load_state_dict(best_model)
    return model


# =============================
# TRAIN HEAD
# =============================

optimizer_head = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
scheduler_head = ReduceLROnPlateau(optimizer_head, mode='max', patience=3, factor=0.3)

model = train_model(model, train_loader, val_loader, optimizer_head, scheduler_head, EPOCHS_HEAD)

# =============================
# FINE TUNING
# =============================

for param in model.features.parameters():
    param.requires_grad = True

optimizer_fine = optim.Adam(model.parameters(), lr=3e-5)
scheduler_fine = ReduceLROnPlateau(optimizer_fine, mode='max', patience=3, factor=0.3)

model = train_model(model, train_loader, val_loader, optimizer_fine, scheduler_fine, EPOCHS_FINE)

# =============================
# EVALUATION
# =============================

print("\nEvaluating on Test Set...")

model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        preds = torch.argmax(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

test_accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
print(f"\nTest Accuracy: {test_accuracy:.4f}")

print("\nClassification Report:\n")
print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES, digits=4))

cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix_mobilenetv3_small_v4.png", dpi=300)
plt.show()

torch.save(model.state_dict(), "best_model_mobilenetv3_small_v4.pth")
print("Final model saved.")