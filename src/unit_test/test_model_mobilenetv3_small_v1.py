import os
import copy
import time
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.cuda.amp import GradScaler, autocast
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# =============================
# CONFIG
# =============================

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_HEAD = 15
EPOCHS_FINE = 40
BASE_DIR = "dataset"
EARLY_STOPPING = 7
MODEL_NAME = "mobilenetv3_small"  # change here

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================
# TRANSFORM
# =============================

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.9, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

val_test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

# =============================
# DATASET
# =============================

train_dataset = datasets.ImageFolder(os.path.join(BASE_DIR,"train"), transform=train_transform)
val_dataset   = datasets.ImageFolder(os.path.join(BASE_DIR,"valid"), transform=val_test_transform)
test_dataset  = datasets.ImageFolder(os.path.join(BASE_DIR,"test"),  transform=val_test_transform)

CLASS_NAMES = train_dataset.classes
num_classes = len(CLASS_NAMES)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE)
test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE)

print("Classes:", CLASS_NAMES)

# =============================
# MODEL FACTORY
# =============================

def get_model(name, num_classes):

    if name == "mobilenetv3_small":
        model = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)

    elif name == "shufflenet_v2":
        model = models.shufflenet_v2_x1_0(
            weights=models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)

    else:
        raise ValueError("Model not supported")

    return model

model = get_model(MODEL_NAME, num_classes).to(DEVICE)

criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

# =============================
# TRAIN FUNCTION (FP32 / FP16)
# =============================

def train_model(model, optimizer, scheduler, epochs, use_amp=False):

    scaler = GradScaler(enabled=use_amp)
    best_acc = 0
    best_model = copy.deepcopy(model.state_dict())
    patience_counter = 0

    for epoch in range(epochs):

        model.train()
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            with autocast(enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            preds = torch.argmax(outputs,1)
            train_correct += (preds==labels).sum().item()
            train_total += labels.size(0)

        train_acc = train_correct/train_total

        # VALIDATION
        model.eval()
        val_correct=0
        val_total=0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)
                outputs = model(images)
                preds = torch.argmax(outputs,1)
                val_correct += (preds==labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct/val_total
        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(val_acc)
        else:
            scheduler.step()

        print(f"Epoch {epoch+1}/{epochs} | Train: {train_acc:.4f} | Val: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_model = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= EARLY_STOPPING:
            print("Early stopping")
            break

    model.load_state_dict(best_model)
    return model

# =============================
# HEAD TRAINING
# =============================

for param in model.parameters():
    param.requires_grad = False

for param in model.parameters():
    if param.requires_grad:
        pass

for param in model.children():
    pass

for name, param in model.named_parameters():
    if "classifier" in name or "fc" in name:
        param.requires_grad = True

optimizer_head = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-3,
    weight_decay=1e-4
)

scheduler_head = ReduceLROnPlateau(optimizer_head, mode='max', patience=3)

model = train_model(model, optimizer_head, scheduler_head, EPOCHS_HEAD, use_amp=True)

# =============================
# FINE TUNING
# =============================

for name, param in model.named_parameters():
    if "features.10" in name or "features.11" in name:
        param.requires_grad = True
    else:
        param.requires_grad = False

# tetap buka classifier
for name, param in model.named_parameters():
    if "classifier" in name:
        param.requires_grad = True

optimizer_fine = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-5,
    weight_decay=1e-4
)

scheduler_fine = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer_fine, 
    T_max=EPOCHS_FINE
)

model = train_model(
    model,
    optimizer_fine,
    scheduler_fine,
    EPOCHS_FINE,
    use_amp=True
)

# =============================
# EVALUATION
# =============================

def evaluate(model):
    model.eval()
    all_preds=[]
    all_labels=[]
    with torch.no_grad():
        for images,labels in test_loader:
            images=images.to(DEVICE)
            outputs=model(images)
            preds=torch.argmax(outputs,1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    acc=np.mean(np.array(all_preds)==np.array(all_labels))
    return acc, all_preds, all_labels

test_acc, all_preds, all_labels = evaluate(model)
print(f"\nTest Accuracy: {test_acc:.4f}")

print(classification_report(all_labels, all_preds,
                            target_names=CLASS_NAMES, digits=4))

cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES)
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(f"cm_{MODEL_NAME}.png", dpi=300)
plt.show()

# =============================
# BENCHMARK
# =============================

def benchmark_latency(model, device="cpu", runs=200):
    model.eval()
    dummy = torch.randn(1,3,IMG_SIZE,IMG_SIZE)

    if device=="cuda" and torch.cuda.is_available():
        model.cuda()
        dummy=dummy.cuda()

    with torch.no_grad():
        for _ in range(10):
            _=model(dummy)

        start=time.time()
        for _ in range(runs):
            _=model(dummy)
        end=time.time()

    return (end-start)/runs*1000

def get_model_size(model):
    torch.save(model.state_dict(),"temp.pth")
    size=os.path.getsize("temp.pth")/1e6
    os.remove("temp.pth")
    return size

lat_cpu = benchmark_latency(model,"cpu")
lat_gpu = benchmark_latency(model,"cuda") if torch.cuda.is_available() else 0
size_fp32 = get_model_size(model)

print(f"\nCPU Latency: {lat_cpu:.2f} ms")
print(f"GPU Latency: {lat_gpu:.2f} ms")
print(f"Model Size (FP32): {size_fp32:.2f} MB")

# =============================
# INT8 QUANTIZATION
# =============================

model_int8 = torch.quantization.quantize_dynamic(
    model.cpu(),
    {nn.Linear},
    dtype=torch.qint8
)

size_int8 = get_model_size(model_int8)
lat_int8 = benchmark_latency(model_int8,"cpu")

print(f"\nINT8 Size: {size_int8:.2f} MB")
print(f"INT8 CPU Latency: {lat_int8:.2f} ms")

# SAVE
torch.save(model.state_dict(), f"best_{MODEL_NAME}.pth")
print("Training & Benchmark Complete.")