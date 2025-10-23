"""
Streamlit Web App for APL Detection
-----------------------------------
Usage:
    streamlit run predict_app.py
"""

import streamlit as st
import torch
import cv2
import numpy as np
from torchvision import transforms, models
from torch import nn
from pathlib import Path
from PIL import Image

# ---------------- CONFIG ----------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224
PROJECT_ROOT = Path.cwd()
MODEL_PATHS = [
    PROJECT_ROOT / "best_apl_model.pth",
    PROJECT_ROOT / "models" / "best_apl_model.pth",
    PROJECT_ROOT / "output_pytorch" / "best_apl_model.pth"
]

# ---------------- MODEL HELPERS ----------------
def find_model_file():
    """Find model file automatically in common locations."""
    for path in MODEL_PATHS:
        if path.exists():
            return path
    for p in PROJECT_ROOT.rglob("*.pth"):
        if "apl" in p.name.lower() or "best" in p.name.lower():
            return p
    return None

def build_model():
    """Recreate the same architecture as training."""
    model = models.resnet50()
    for p in model.parameters():
        p.requires_grad = False
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.BatchNorm1d(256),
        nn.Dropout(0.3),
        nn.Linear(256, 2)
    )
    return model.to(DEVICE)

@st.cache_resource
def load_model():
    """Load trained APL model."""
    model_path = find_model_file()
    if not model_path:
        st.error("❌ Model file not found! Please ensure 'best_apl_model.pth' is in the project folder.")
        return None
    
    model = build_model()
    try:
        checkpoint = torch.load(model_path, map_location=DEVICE)
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            new_state = {k.replace("module.", ""): v for k, v in checkpoint.items()}
            model.load_state_dict(new_state)
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return None
    
    model.eval()
    return model

def predict_image(model, image):
    """Run prediction on uploaded image."""
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    
    img = np.array(image)
    if len(img.shape) == 2:  # grayscale
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:  # RGBA
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)

    img_tensor = transform(img).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_idx].item()
    
    label = "APL" if pred_idx == 1 else "AML"
    return label, confidence

# ---------------- STREAMLIT UI ----------------
st.set_page_config(page_title="APL Detection", page_icon="🧬", layout="centered")
st.title("🧬 APL Leukemia Detection System")
st.write("Upload a **blood smear image**, and the AI model will classify it as **APL** or **AML**.")

model = load_model()

uploaded_file = st.file_uploader("📤 Upload an image", type=["jpg", "jpeg", "png", "tif", "tiff"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("🔍 Predict"):
        with st.spinner("Analyzing image..."):
            label, confidence = predict_image(model, image)
        
        st.success(f"### 🩸 Prediction: **{label}**")
        st.info(f"Confidence: {confidence*100:.2f}%")
