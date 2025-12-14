import os
import cv2
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch
import torchvision.transforms as T

def preprocess_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Không đọc được ảnh: {img_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # --- CLAHE ---
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    img = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

    # --- Mask tròn ---
    h, w, _ = img.shape
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (w//2, h//2), min(w, h)//2, 255, -1)
    img = cv2.bitwise_and(img, img, mask=mask)

    # --- Resize ---
    img = cv2.resize(img, (224, 224))
    img = img.astype(np.uint8) 

    return img


class DRDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform

        self.samples = []
        for label in range(5):
            class_dir = os.path.join(root_dir, str(label))
            if not os.path.exists(class_dir):
                continue
            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append((os.path.join(class_dir, fname), label))
        
    def __len__(self):
        return len(self.samples)


    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        img = preprocess_image(img_path)

        if self.transform:
            img = self.transform(img)

        return img, torch.tensor(label, dtype=torch.long)


def get_loaders(train_dir, val_dir, batch_size=16, train_tf=None, val_tf=None):
    train_ds = DRDataset(train_dir, transform=train_tf)
    val_ds   = DRDataset(val_dir,   transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=2)

    return train_loader, val_loader

def get_test_loader(test_dir, transform, batch_size=16):
    test_ds = DRDataset(test_dir, transform=transform)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return test_loader

