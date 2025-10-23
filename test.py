"""
Standalone test script for APL detection.
- Does NOT import train.py (avoids ModuleNotFoundError)
- Loads best_apl_model.pth if found in project root or models/
- Recursively scans 'data' folder for images and predicts each image
- Saves results to results/predictions.csv
"""

import os
import sys
from pathlib import Path
import torch
import cv2
import numpy as np
import pandas as pd
from torchvision import transforms, models
from torch import nn
from tqdm import tqdm

# ---------- CONFIG ----------
PROJECT_ROOT = Path.cwd()
DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_MODEL_NAMES = ["best_apl_model.pth", "best_model.pth"]
MODEL_SEARCH_PATHS = [PROJECT_ROOT, PROJECT_ROOT / "models", PROJECT_ROOT / "output_pytorch", PROJECT_ROOT / "output"]
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)
PREDICTIONS_CSV = RESULTS_DIR / "predictions.csv"

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

IMG_SIZE = 224
BATCH_SIZE = 8  # not used for batching here but okay if adapted
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 70)
print("Standalone APL model tester")
print(f"Project root: {PROJECT_ROOT}")
print(f"Using device: {DEVICE}")
print("=" * 70)

# ---------- helper functions ----------
def find_model_file():
    # Try explicit default names and common folders
    for path in MODEL_SEARCH_PATHS:
        for name in DEFAULT_MODEL_NAMES:
            cand = Path(path) / name
            if cand.exists():
                return cand.resolve()
    # last resort: search entire project for any .pth that looks like 'apl' or 'best'
    for p in PROJECT_ROOT.rglob("*.pth"):
        if "apl" in p.name.lower() or "best" in p.name.lower():
            return p.resolve()
    return None

def build_model(device=DEVICE):
    # Build ResNet50 and attach classifier head exactly as training
    model = models.resnet50()  # instantiate without trying to download weights
    # Freeze base params (as in your train version)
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
    return model.to(device)

# image transform (same normalization as training)
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def find_images(root):
    root = Path(root)
    if not root.exists() or not root.is_dir():
        return []
    imgs = []
    # If dataset has nested directory with unusual names, search recursively
    for ext in IMG_EXTS:
        imgs.extend(list(root.rglob(f"*{ext}")))
    # Deduplicate and sort
    imgs = sorted(list({p.resolve() for p in imgs}))
    return imgs

def read_image_rgb(path):
    img = cv2.imread(str(path))
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# ---------- main ----------
def main():
    # 1) find images
    print("Scanning for images under:", DATA_ROOT)
    images = find_images(DATA_ROOT)
    if not images:
        print("\n❌ No images found under the data folder.")
        print("Check that your images are inside the 'data' folder, e.g.:")
        print("  data/Patient_01/Signed slides/Promyelocyte/xxx.jpg")
        print("or at least any image files under data/ (the script searches recursively).")
        print("\nFolders found directly under data/:")
        for p in sorted(Path(DATA_ROOT).iterdir())[:50] if DATA_ROOT.exists() else []:
            print("  ", p.name)
        return

    print(f"✅ Found {len(images)} images.")

    # 2) locate model file
    model_file = find_model_file()
    if not model_file:
        print("\n❌ Could not find model file (best_apl_model.pth).")
        print("Put your model file (best_apl_model.pth) into the project root or a 'models/' folder.")
        print("Searched common locations:", MODEL_SEARCH_PATHS)
        return

    print("Loading model from:", model_file)

    # 3) build model and load checkpoint
    model = build_model()
    try:
        checkpoint = torch.load(model_file, map_location=DEVICE)
    except Exception as e:
        print("❌ Failed to load the checkpoint:", e)
        return

    # handle both dict or checkpoint dict
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and all(k.startswith("module.") or k in model.state_dict() for k in checkpoint.keys()):
        # it may already be a state_dict
        state = checkpoint
    else:
        # try common nested keys
        if "state_dict" in checkpoint:
            state = checkpoint["state_dict"]
        else:
            # if it's not a dict-like state, attempt to use it directly (will likely fail)
            state = checkpoint

    # Some checkpoints were saved with 'module.' prefix; strip if needed
    new_state = {}
    try:
        for k, v in state.items():
            new_key = k
            if k.startswith("module."):
                new_key = k[len("module."):]
            new_state[new_key] = v
        model.load_state_dict(new_state)
    except Exception as e:
        # fallback: try loading directly
        try:
            model.load_state_dict(state)
        except Exception as e2:
            print("❌ Failed to load state_dict into model:", e2)
            return

    model.eval()
    print("✅ Model loaded to", DEVICE)

    # 4) Predict images and save results
    results = []
    print("\nPredicting... (this may take a while depending on number of images)\n")
    for img_path in tqdm(images):
        try:
            arr = read_image_rgb(img_path)
            if arr is None:
                results.append({"path": str(img_path), "pred": "ERROR_READ", "confidence": 0.0})
                continue

            img_tensor = transform(arr).unsqueeze(0).to(DEVICE)  # 1 x C x H x W
            with torch.no_grad():
                outputs = model(img_tensor)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]  # [p0, p1]
                pred_idx = int(probs.argmax())
                confidence = float(probs[pred_idx])
                label = "APL" if pred_idx == 1 else "AML"
                results.append({"path": str(img_path), "pred": label, "confidence": confidence})
        except Exception as e:
            results.append({"path": str(img_path), "pred": "ERROR", "confidence": 0.0})
            print("Warning: failed on", img_path, "->", e)

    # 5) Save CSV
    df = pd.DataFrame(results)
    df.to_csv(PREDICTIONS_CSV, index=False)
    print(f"\n✅ Predictions saved to: {PREDICTIONS_CSV}")
    # show quick counts
    print(df['pred'].value_counts(dropna=False))

    # 6) Print top few predictions
    print("\nSample predictions:")
    print(df.head(10).to_string(index=False))

if __name__ == "__main__":
    main()
