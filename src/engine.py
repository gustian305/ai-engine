# Hybrid Intelligent Expert System
# - Deep CNN Classification
# - Confidence-based reasoning
# - Rule-based inference
# - Quantitative dosage calculation
# - LLM Knowledge Augmentation Layer

import torch
import torch.nn as nn
from torchvision import transforms, models, datasets
from PIL import Image
import pandas as pd
from google import genai
import json
import os

GOOGLE_API_KEY = "AIzaSyC7i616awFAsQbgQIVvRQ1XX-9veOEXD0c"

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY belum diset")

client = genai.Client(api_key=GOOGLE_API_KEY)

print("\n=== AVAILABLE MODELS ===")
for m in client.models.list():
    print(m.name)

# =============================
# CONFIG
# =============================

IMG_SIZE = 224
MODEL_PATH = "best_model_mobilenetv3_small_v4.pth"
CSV_PATH = "dataset/dataset pestisida - Full Padi.csv"
BASE_DIR = "dataset/train"
CONF_THRESHOLD = 0.75
AIR_PER_HEKTAR = 300

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================
# LOAD CLASS
# =============================

dummy_dataset = datasets.ImageFolder(BASE_DIR)
CLASS_NAMES = dummy_dataset.classes
num_classes = len(CLASS_NAMES)

# =============================
# BUILD MODEL
# =============================


def build_model(num_classes):
    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[3].in_features

    model.classifier[3] = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes),
    )
    return model


model = build_model(num_classes)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

# =============================
# TRANSFORM
# =============================

transform = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

# =============================
# LOAD KNOWLEDGE BASE
# =============================

df = pd.read_csv(CSV_PATH)
df.columns = df.columns.str.lower().str.strip().str.replace(" ", "_")

if "hama_sasaran" not in df.columns:
    raise ValueError("Kolom 'hama_sasaran' tidak ditemukan!")

df["hama_sasaran"] = (
    df["hama_sasaran"].astype(str).str.lower().str.replace(" ", "_").str.strip()
)

# =============================
# CALCULATION ENGINE
# =============================


def hitung_kebutuhan(dosis_nilai, dosis_satuan, luas_lahan):
    try:
        dosis_nilai = str(dosis_nilai).replace(".", "").replace(",", ".")
        dosis_nilai = float(dosis_nilai)
    except:
        return "Format dosis tidak valid"

    dosis_satuan = dosis_satuan.lower()

    if "ha" in dosis_satuan:
        total = dosis_nilai * luas_lahan
        return f"{round(total,2)} {dosis_satuan.split('/')[0]}"

    elif "ml/l" in dosis_satuan:
        total_air = AIR_PER_HEKTAR * luas_lahan
        total = dosis_nilai * total_air
        return f"{round(total,2)} ml (untuk {total_air} liter air)"

    elif "g/l" in dosis_satuan:
        total_air = AIR_PER_HEKTAR * luas_lahan
        total = dosis_nilai * total_air
        return f"{round(total,2)} gram (untuk {total_air} liter air)"

    else:
        return "Satuan tidak dikenali"


# =============================
# RULE-BASED ENGINE
# =============================


def ambil_rekomendasi(hama, luas_lahan):
    rekomendasi = df[df["hama_sasaran"] == hama]
    hasil = []

    for _, row in rekomendasi.head(3).iterrows():
        total = hitung_kebutuhan(row["dosis_nilai"], row["dosis_satuan"], luas_lahan)

        hasil.append(
            {
                "nama": row["nama_pestisida"],
                "bahan_aktif": row["bahan_aktif"],
                "dosis": f"{row['dosis_nilai']} {row['dosis_satuan']}",
                "total_kebutuhan": total,
            }
        )

    return hasil


# =============================
# LLM KNOWLEDGE AUGMENTATION
# =============================


def generate_natural_response(data):

    rekom_text = ""
    for r in data["rekomendasi"]:
        rekom_text += f"""
- {r['nama']} ({r['bahan_aktif']})
  Dosis: {r['dosis']}
  Total kebutuhan: {r['total_kebutuhan']}
"""

    prompt = f"""
Anda adalah pakar proteksi tanaman padi.

Hama terdeteksi: {data['hama']}
Confidence: {round(data['confidence']*100,2)}%
Luas lahan: {data['luas_lahan']} hektar

Rekomendasi pestisida:
{rekom_text}

Tolong jelaskan secara profesional namun mudah dipahami:
1. Penjelasan singkat hama
2. Saran aplikasi
3. Pencegahan
4. Peringatan resistensi
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text


# =============================
# MAIN EXPERT SYSTEM
# =============================


def sistem_pakar(image_path, luas_lahan):

    if not os.path.exists(image_path):
        print("Image not found.")
        return

    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        top2_prob, top2_idx = torch.topk(probs, 2)

    hama_1 = CLASS_NAMES[top2_idx[0][0].item()]
    conf_1 = top2_prob[0][0].item()

    hama_2 = CLASS_NAMES[top2_idx[0][1].item()]
    conf_2 = top2_prob[0][1].item()

    if conf_1 >= CONF_THRESHOLD:
        rekom = ambil_rekomendasi(hama_1, luas_lahan)
        structured = {
            "hama": hama_1,
            "confidence": conf_1,
            "luas_lahan": luas_lahan,
            "rekomendasi": rekom,
        }

        final_text = generate_natural_response(structured)
        print(final_text)

    else:
        print("Confidence rendah. Kemungkinan kedua hama:")
        print(hama_1, round(conf_1, 4))
        print(hama_2, round(conf_2, 4))


# =============================
# TEST
# =============================

sistem_pakar("image/test/test_image_1.jpg", luas_lahan=2)
