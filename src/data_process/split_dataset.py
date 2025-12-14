import os
import shutil
import random

BASE = "D:\Model\mode_eye\data\raw\archive\aptos-augmented-images"

OUTPUT = "D:\Model\mode_eye\data\splits"

classes = ['0', '1', '2', '3', '4'] 

for split in ['train', 'val', 'test']:
    for cls in classes:
        os.makedirs(os.path.join(OUTPUT, split, cls), exist_ok=True)

# Chia dataset
for cls in classes:
    class_dir = os.path.join(BASE, cls)
    images = [f for f in os.listdir(class_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]

    random.shuffle(images)

    total = len(images)
    train_n = int(total * 0.8)
    val_n   = int(total * 0.1)
    test_n  = total - train_n - val_n

    train_imgs = images[:train_n]
    val_imgs   = images[train_n:train_n + val_n]
    test_imgs  = images[train_n + val_n:]

    # Copy hình
    for img in train_imgs:
        shutil.copy(os.path.join(class_dir, img), os.path.join(OUTPUT, "train", cls))

    for img in val_imgs:
        shutil.copy(os.path.join(class_dir, img), os.path.join(OUTPUT, "val", cls))

    for img in test_imgs:
        shutil.copy(os.path.join(class_dir, img), os.path.join(OUTPUT, "test", cls))

print("Done! Dataset đã chia 80-10-10.")
