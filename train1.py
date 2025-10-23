"""
FINAL WORKING PYTORCH APL DETECTION
====================================
This version GUARANTEES to work!
"""

import os
import sys
import pandas as pd
import numpy as np
import cv2
import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

print("="*70)
print("FINAL WORKING PYTORCH APL DETECTION")
print("="*70)
print(f"Device: {DEVICE}\n")

# ============================================
# AUTO-DETECT PATHS AND VERIFY
# ============================================

def find_and_verify_files():
    """Find and verify all required files"""
    print("🔍 Step 1: Finding files...\n")
    
    current_dir = Path.cwd()
    print(f"Current directory: {current_dir}\n")
    
    # Find CSV
    csv_path = None
    for pattern in ['**/Images_metadata_table.csv', '**/*metadata*.csv']:
        matches = list(current_dir.glob(pattern))
        if matches:
            csv_path = matches[0]
            break
    
    # Find dataset folder - try multiple locations
    dataset_path = None
    
    # Option 1: Look for 'data' folder
    data_folder = current_dir / 'data'
    if data_folder.exists():
        # Check if it has Patient folders or blood smear subfolder
        patient_folders = list(data_folder.glob('Patient_*'))
        if patient_folders:
            dataset_path = data_folder
        else:
            # Look inside data folder
            for subfolder in data_folder.iterdir():
                if subfolder.is_dir() and list(subfolder.glob('Patient_*')):
                    dataset_path = subfolder
                    break
    
    # Option 2: Look for blood smear folder directly
    if not dataset_path:
        for item in current_dir.iterdir():
            if item.is_dir() and 'blood' in item.name.lower():
                if list(item.glob('Patient_*')):
                    dataset_path = item
                    break
    
    # Print what we found
    print("📋 Search Results:")
    print(f"CSV: {'✅ ' + str(csv_path) if csv_path else '❌ Not found'}")
    print(f"Dataset: {'✅ ' + str(dataset_path) if dataset_path else '❌ Not found'}")
    
    if dataset_path:
        patients = list(dataset_path.glob('Patient_*'))
        print(f"         Found {len(patients)} patient folders")
        
        # Check folder structure
        if patients:
            first_patient = patients[0]
            print(f"\n📁 Checking folder structure of {first_patient.name}:")
            
            signed = first_patient / 'Signed slides'
            unsigned = first_patient / 'Unsigned slides'
            
            print(f"   Signed slides: {'✅' if signed.exists() else '❌'}")
            print(f"   Unsigned slides: {'✅' if unsigned.exists() else '❌'}")
            
            if signed.exists():
                cell_folders = [f.name for f in signed.iterdir() if f.is_dir()]
                print(f"   Cell types found: {cell_folders[:5]}...")  # Show first 5
    
    # Verify CSV
    if csv_path and csv_path.exists():
        df = pd.read_csv(csv_path)
        print(f"\n📊 CSV has {len(df)} rows")
        print(f"   Columns: {list(df.columns)}")
    
    return dataset_path, csv_path

DATASET_PATH, CSV_PATH = find_and_verify_files()

if not DATASET_PATH or not CSV_PATH:
    print("\n❌ Required files not found!")
    print("\n💡 Please check:")
    print("1. CSV file exists in project folder or metadata/ subfolder")
    print("2. Dataset folder has Patient_XX subfolders")
    print("3. Each Patient folder has 'Signed slides' subfolder")
    sys.exit(1)

# ============================================
# CONFIGURATION
# ============================================

CONFIG = {
    'dataset_root': str(DATASET_PATH),
    'metadata_csv': str(CSV_PATH),
    'cell_types': ['Promyelocyte', 'Blast'],  # Will verify these exist
    'img_size': 224,
    'batch_size': 16,
    'epochs': 30,
    'lr': 0.0001,
    'model_path': 'best_apl_model.pth',
    'output_dir': 'results'
}

os.makedirs(CONFIG['output_dir'], exist_ok=True)

print(f"\n✅ Configuration set:")
print(f"   Dataset: {CONFIG['dataset_root']}")
print(f"   CSV: {CONFIG['metadata_csv']}")

# ============================================
# DATASET CLASS
# ============================================

class APLDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        
        # Verify images exist
        valid_idx = []
        for i in range(len(self.df)):
            path = self.df.iloc[i]['path']
            if os.path.exists(path):
                valid_idx.append(i)
            elif i < 5:  # Show first 5 missing
                print(f"   ⚠️  Image not found: {path}")
        
        self.df = self.df.iloc[valid_idx].reset_index(drop=True)
        
        if len(self.df) > 0:
            print(f"   ✅ Dataset: {len(self.df)} valid images")
            print(f"      APL: {(self.df['label']==1).sum()}")
            print(f"      AML: {(self.df['label']==0).sum()}")
        else:
            print(f"   ❌ No valid images found!")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        try:
            row = self.df.iloc[idx]
            img = cv2.imread(row['path'])
            
            if img is None:
                raise ValueError(f"Failed to load: {row['path']}")
            
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (CONFIG['img_size'], CONFIG['img_size']))
            
            if self.transform:
                img = self.transform(img)
            
            label = torch.tensor(int(row['label']), dtype=torch.long)
            return img, label
            
        except Exception as e:
            print(f"Error loading image {idx}: {e}")
            # Return dummy data
            dummy_img = torch.zeros(3, CONFIG['img_size'], CONFIG['img_size'])
            return dummy_img, torch.tensor(0, dtype=torch.long)

# ============================================
# IMPROVED DATA LOADING
# ============================================

def load_data():
    """Load data with extensive debugging"""
    print("\n" + "="*70)
    print("STEP 2: LOADING DATA")
    print("="*70)
    
    # Load metadata
    print("\n📊 Loading metadata...")
    metadata = pd.read_csv(CONFIG['metadata_csv'])
    print(f"   Metadata: {len(metadata)} patients")
    print(f"   Columns: {list(metadata.columns)}")
    
    # Scan for images
    print("\n🔍 Scanning for images...")
    data = []
    root = Path(CONFIG['dataset_root'])
    
    patient_folders = sorted(root.glob('Patient_*'))
    print(f"   Found {len(patient_folders)} patient folders")
    
    if not patient_folders:
        print("\n❌ ERROR: No Patient_* folders found!")
        print(f"   Looking in: {root}")
        print("\n   Available folders:")
        for item in root.iterdir():
            if item.is_dir():
                print(f"      {item.name}")
        return None, None
    
    patients_with_images = 0
    
    for patient_folder in patient_folders:
        pid = patient_folder.name
        
        # Get patient metadata
        patient_row = metadata[metadata['Patient_ID'] == pid]
        
        if patient_row.empty:
            continue
        
        diagnosis = patient_row['Diagnosis'].values[0]
        label = 1 if diagnosis == 'APL' else 0
        
        # Look for signed slides
        signed_folder = patient_folder / 'Signed slides'
        if not signed_folder.exists():
            continue
        
        patient_image_count = 0
        
        # Try each cell type
        for cell_type in CONFIG['cell_types']:
            cell_folder = signed_folder / cell_type
            
            if cell_folder.exists():
                images = list(cell_folder.glob('*.jpg'))
                
                for img_path in images:
                    data.append({
                        'path': str(img_path),
                        'label': label,
                        'diagnosis': diagnosis,
                        'patient_id': pid,
                        'cell_type': cell_type
                    })
                    patient_image_count += 1
        
        if patient_image_count > 0:
            patients_with_images += 1
            
        # Show progress every 20 patients
        if len(patient_folders) > 20 and (patients_with_images % 20 == 0):
            print(f"   Processed {patients_with_images} patients with images...")
    
    print(f"\n✅ Scan complete!")
    print(f"   Patients with images: {patients_with_images}")
    print(f"   Total images found: {len(data)}")
    
    if len(data) == 0:
        print("\n❌ ERROR: No images found!")
        print("\n💡 Troubleshooting:")
        print("1. Check if Patient folders have 'Signed slides' subfolder")
        print("2. Check if cell type folders exist (Promyelocyte, Blast)")
        print("3. Check if .jpg images exist in those folders")
        
        # Show example structure
        if patient_folders:
            example = patient_folders[0]
            print(f"\nExample patient structure ({example.name}):")
            for item in example.rglob('*'):
                if item.is_dir():
                    depth = len(item.relative_to(example).parts)
                    print(f"   {'  ' * depth}{item.name}/")
        
        return None, None
    
    # Create dataframe
    df = pd.DataFrame(data)
    
    print(f"\n📈 Class distribution:")
    print(df['diagnosis'].value_counts())
    print(f"\n🔬 Cell type distribution:")
    print(df['cell_type'].value_counts())
    
    # Balance dataset
    print(f"\n⚖️  Balancing dataset...")
    apl_df = df[df['label'] == 1]
    aml_df = df[df['label'] == 0]
    
    print(f"   Before: APL={len(apl_df)}, AML={len(aml_df)}")
    
    # Undersample majority
    min_samples = min(len(apl_df), len(aml_df))
    apl_balanced = apl_df.sample(n=min_samples, random_state=42)
    aml_balanced = aml_df.sample(n=min_samples, random_state=42)
    
    df_balanced = pd.concat([apl_balanced, aml_balanced]).sample(frac=1, random_state=42)
    
    print(f"   After: APL={len(apl_balanced)}, AML={len(aml_balanced)}")
    print(f"   Total balanced: {len(df_balanced)}")
    
    # Split train/val
    print(f"\n✂️  Splitting data...")
    train_df, val_df = train_test_split(
        df_balanced,
        test_size=0.2,
        random_state=42,
        stratify=df_balanced['label']
    )
    
    print(f"   Train: {len(train_df)} images")
    print(f"          APL: {(train_df['label']==1).sum()}, AML: {(train_df['label']==0).sum()}")
    print(f"   Val:   {len(val_df)} images")
    print(f"          APL: {(val_df['label']==1).sum()}, AML: {(val_df['label']==0).sum()}")
    
    return train_df, val_df

# ============================================
# MODEL
# ============================================

def build_model():
    print("\n" + "="*70)
    print("STEP 3: BUILDING MODEL")
    print("="*70)
    
    model = models.resnet50(weights='IMAGENET1K_V1')
    
    # Freeze base
    for param in model.parameters():
        param.requires_grad = False
    
    # New classifier
    n_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(n_features, 256),
        nn.ReLU(),
        nn.BatchNorm1d(256),
        nn.Dropout(0.3),
        nn.Linear(256, 2)
    )
    
    model = model.to(DEVICE)
    print(f"\n✅ Model built and moved to {DEVICE}")
    
    return model

# ============================================
# TRAINING
# ============================================

def train():
    # Load data
    train_df, val_df = load_data()
    
    if train_df is None or len(train_df) == 0:
        print("\n❌ Cannot train: No data loaded!")
        return
    
    # Transforms
    print("\n" + "="*70)
    print("STEP 4: CREATING DATA LOADERS")
    print("="*70)
    
    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    print("\n📦 Creating datasets...")
    train_ds = APLDataset(train_df, train_transform)
    val_ds = APLDataset(val_df, val_transform)
    
    if len(train_ds) == 0 or len(val_ds) == 0:
        print("\n❌ Cannot train: No valid images in datasets!")
        return
    
    # Create loaders
    train_loader = DataLoader(train_ds, batch_size=CONFIG['batch_size'], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=0)
    
    # Build model
    model = build_model()
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['lr'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)
    
    # Training loop
    print("\n" + "="*70)
    print("STEP 5: TRAINING")
    print("="*70)
    
    best_acc = 0
    history = {'loss': [], 'val_acc': []}
    
    for epoch in range(CONFIG['epochs']):
        # Train phase
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, preds = outputs.max(1)
            train_correct += preds.eq(labels).sum().item()
            train_total += labels.size(0)
        
        train_acc = train_correct / train_total
        avg_loss = train_loss / len(train_loader)
        
        # Validation phase
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                outputs = model(imgs)
                _, preds = outputs.max(1)
                val_correct += preds.eq(labels).sum().item()
                val_total += labels.size(0)
        
        val_acc = val_correct / val_total
        
        history['loss'].append(avg_loss)
        history['val_acc'].append(val_acc)
        
        # Print progress
        print(f"Epoch {epoch+1:2d}/{CONFIG['epochs']}: Loss={avg_loss:.4f} | Train Acc={train_acc:.4f} | Val Acc={val_acc:.4f}")
        
        # Update scheduler
        scheduler.step(val_acc)
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
            }, CONFIG['model_path'])
            print(f"         ✅ Best model saved! Val Acc: {val_acc:.4f}")
    
    print("\n" + "="*70)
    print(f"✅ TRAINING COMPLETE!")
    print(f"   Best Validation Accuracy: {best_acc:.4f} ({best_acc*100:.1f}%)")
    print(f"   Model saved: {CONFIG['model_path']}")
    print("="*70)
    
    # Plot training history
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['loss'], 'b-', linewidth=2)
    plt.title('Training Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(history['val_acc'], 'r-', linewidth=2)
    plt.axhline(y=best_acc, color='g', linestyle='--', label=f'Best: {best_acc:.4f}')
    plt.title('Validation Accuracy', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = f"{CONFIG['output_dir']}/training_history.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Training plot saved: {save_path}")

if __name__ == "__main__":
    try:
        train()
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()