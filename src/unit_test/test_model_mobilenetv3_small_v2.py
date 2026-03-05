import torch
import torch.nn as nn
from torchvision import transforms, models, datasets
from PIL import Image
import matplotlib.pyplot as plt
import os
import numpy as np

# =============================
# CONFIG
# =============================

IMG_SIZE = 224
MODEL_PATH = "best_efficientnet_b0.pth"   # sesuaikan
MODEL_NAME = "efficientnet_b0"            # mobilenetv3_small / shufflenet_v2 / efficientnet_b0
BASE_DIR = "dataset/train"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CONF_THRESHOLD = 0.5

# =============================
# LOAD CLASS NAMES
# =============================

dataset = datasets.ImageFolder(BASE_DIR)
CLASS_NAMES = dataset.classes
num_classes = len(CLASS_NAMES)

print("Detected Classes:", CLASS_NAMES)

# =============================
# MODEL FACTORY (HARUS IDENTIK TRAINING)
# =============================

def build_model(name, num_classes):

    if name == "mobilenetv3_small":
        model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)

    elif name == "shufflenet_v2":
        model = models.shufflenet_v2_x1_0(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)

    else:
        raise ValueError("Model not supported")

    return model


model = build_model(MODEL_NAME, num_classes)

# Load weights
state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(state_dict)

model = model.to(DEVICE)
model.eval()

print("Model loaded successfully.")

# =============================
# TRANSFORM (SAMA DENGAN VALIDATION)
# =============================

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

# =============================
# SINGLE IMAGE PREDICTION
# =============================

def predict_image(image_path, top_k=3, show_image=True):

    if not os.path.exists(image_path):
        print("Image not found.")
        return

    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)

        top_k = min(top_k, num_classes)
        top_prob, top_idx = torch.topk(probs, top_k)

    print("\nTop Predictions:")
    for i in range(top_k):
        cls = CLASS_NAMES[top_idx[0][i].item()]
        conf = top_prob[0][i].item()
        print(f"{i+1}. {cls} ({conf:.4f})")

    best_conf = top_prob[0][0].item()
    best_class = CLASS_NAMES[top_idx[0][0].item()]

    if best_conf < CONF_THRESHOLD:
        print("⚠ Confidence below threshold")

    if show_image:
        plt.imshow(image)
        plt.title(f"{best_class} ({best_conf:.4f})")
        plt.axis("off")
        plt.show()

    return best_class, best_conf


# =============================
# FOLDER EVALUATION (MINI TEST)
# =============================

def evaluate_folder(folder_path):

    if not os.path.exists(folder_path):
        print("Folder not found")
        return

    total = 0
    correct = 0

    for class_name in os.listdir(folder_path):

        class_dir = os.path.join(folder_path, class_name)
        if not os.path.isdir(class_dir):
            continue

        for file in os.listdir(class_dir):

            img_path = os.path.join(class_dir, file)
            pred_class, _ = predict_image(img_path, show_image=False)

            if pred_class == class_name:
                correct += 1

            total += 1

    acc = correct / total if total > 0 else 0
    print(f"\nFolder Accuracy: {acc:.4f}")
    print(f"Correct: {correct}/{total}")

    return acc


# =============================
# TEST IMAGE
# =============================

predict_image("image/test/test_image_1.jpg")

# Contoh evaluasi folder:
# evaluate_folder("dataset/test")