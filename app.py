import streamlit as st
from PIL import Image
import torch
import torchvision.transforms as transforms
from torchvision import models
import json
import os
from datetime import datetime

# Setup
os.makedirs("images", exist_ok=True)
os.makedirs("data", exist_ok=True)

DATA_FILE = "data/found_items.json"

def load_data():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r") as f:
            return json.load(f)
    return []

def save_data(data):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=4)

# Modell laden (KEIN OPENCV)
model = models.resnet50(pretrained=True)
model.eval()

# ImageNet Labels (vereinfacht)
labels_map = {i: f"Klasse {i}" for i in range(1000)}

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

st.title("🔍 KI Fundbüro (stabile Version)")

menu = st.sidebar.radio("Menü", ["Fund melden", "Funde anzeigen"])
data = load_data()

if menu == "Fund melden":
    file = st.file_uploader("Bild hochladen", type=["jpg", "png", "jpeg"])

    if file:
        image = Image.open(file)
        st.image(image)

        if st.button("Erkennen"):
            img = transform(image).unsqueeze(0)

            with torch.no_grad():
                outputs = model(img)
                _, predicted = outputs.max(1)

            label = labels_map[predicted.item()]

            st.success(f"Erkannt: {label}")

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = f"images/{timestamp}.jpg"
            image.save(path)

            entry = {
                "time": timestamp,
                "label": label,
                "image": path
            }

            data.append(entry)
            save_data(data)

else:
    for item in reversed(data):
        st.image(item["image"], width=200)
        st.write(item["label"])
        st.write(item["time"])
        st.markdown("---")
