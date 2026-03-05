import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import os

# =============================
# CONFIG
# =============================

IMG_SIZE = 224
MODEL_PATH = "best_model/mobilenetv3_large_final_v1.pth"

CLASS_NAMES = [
    "ngengat",
    "padi",
    "ulat_grayak",
    "walang_sangit",
    "wereng_batang_coklat"
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================
# BUILD MODEL (HARUS IDENTIK)
# =============================

def build_model(num_classes):
    model = models.mobilenet_v3_large(weights=None)

    in_features = model.classifier[3].in_features

    model.classifier[3] = nn.Sequential(
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(512, num_classes)
    )

    return model


model = build_model(len(CLASS_NAMES))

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
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =============================
# PREDICT FUNCTION
# =============================

def predict_image(image_path):

    if not os.path.exists(image_path):
        print("Image not found.")
        return

    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        top3_prob, top3_idx = torch.topk(probabilities, 3)

    print("\nTop 3 Predictions:")
    for i in range(3):
        cls = CLASS_NAMES[top3_idx[0][i].item()]
        conf = top3_prob[0][i].item()
        print(f"{i+1}. {cls} ({conf:.4f})")

    # Tampilkan gambar
    plt.imshow(image)
    plt.title(
        f"Predicted: {CLASS_NAMES[top3_idx[0][0].item()]}\n"
        f"Confidence: {top3_prob[0][0].item():.4f}"
    )
    plt.axis("off")
    plt.show()


# =============================
# GANTI PATH GAMBAR DI SINI
# =============================

predict_image("image/test/test_image_2.jpg")