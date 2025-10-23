"""
predict.py — Single image prediction for APL detection
------------------------------------------------------
Usage:
    python predict.py --image "path_to_image.jpg"
"""

import os
import argparse
from pathlib import Path
import torch
import cv2
import numpy as np
from torchvision import transforms, models
from torch import nn

# ---------------- CONFIG ----------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224
PROJECT_ROOT = Path.cwd()
MODEL_PATHS = [
    PROJECT_ROOT / "best_apl_model.pth",
    PROJECT_ROOT / "models" / "best_apl_model.pth",
    PROJECT_ROOT / "output_pytorch" / "best_apl_model.pth"
]

# ---------------- MODEL ----------------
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

# ---------------- PREDICTION ----------------
def predict_image(image_path):
    model_path = find_model_file()
    if not model_path:
        print("❌ Model file not found! Please ensure 'best_apl_model.pth' is in the project folder.")
        return

    # Load model
    model = build_model()
    try:
        checkpoint = torch.load(model_path, map_location=DEVICE)
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            # Strip "module." if present
            new_state = {}
            for k, v in checkpoint.items():
                new_state[k.replace("module.", "")] = v
            model.load_state_dict(new_state)
    except Exception as e:
        print("❌ Error loading model weights:", e)
        return

    model.eval()
    print(f"✅ Model loaded from: {model_path}")
    print(f"📟 Using device: {DEVICE}")

    # Load and preprocess image
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return

    img = cv2.imread(image_path)
    if img is None:
        print("❌ Failed to read image. Please check the path or file format.")
        return

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    img_tensor = transform(img).unsqueeze(0).to(DEVICE)

    # Predict
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_idx].item()

    label = "APL" if pred_idx == 1 else "AML"
    print(f"\n🧬 Prediction Result:")
    print(f"   ➤ Class: {label}")
    print(f"   ➤ Confidence: {confidence*100:.2f}%")
    print("------------------------------------------------------")

# ---------------- MAIN ----------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="APL Prediction Script")
    parser.add_argument("--image", type=str, required=True, help="Path to image for prediction")
    args = parser.parse_args()

    predict_image(args.image)
