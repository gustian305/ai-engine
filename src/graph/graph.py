import torch
import torch.nn as nn
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report

# =============================
# CONFIG
# =============================

IMG_SIZE = 224
BATCH_SIZE = 32
MODEL_PATH = "mobilenetv3_hama_final_v3.pth"
TEST_DIR = "dataset/test"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================
# TRANSFORM (SAMA DENGAN VALIDATION)
# =============================

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =============================
# LOAD DATASET
# =============================

test_dataset = datasets.ImageFolder(TEST_DIR, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

CLASS_NAMES = test_dataset.classes
num_classes = len(CLASS_NAMES)

print("Detected Classes:", CLASS_NAMES)

# =============================
# BUILD MODEL (HARUS IDENTIK TRAINING)
# =============================

def build_model(num_classes):
    model = models.mobilenet_v3_small(weights=None)

    in_features = model.classifier[3].in_features

    model.classifier[3] = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes)
    )

    return model

model = build_model(num_classes)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

print("Model loaded successfully.")

# =============================
# EVALUATION
# =============================

all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# =============================
# ACCURACY
# =============================

accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
print(f"\nTest Accuracy: {accuracy:.4f}")

# =============================
# CLASSIFICATION REPORT
# =============================

print("\nClassification Report:\n")
print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES))

# =============================
# CONFUSION MATRIX
# =============================

cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(8,6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()