import os
import shutil
import random

# ── apna actual path yahan check karke daalo ──
SOURCE_REAL = "data/real"   # change karo agar alag hai
SOURCE_FAKE = "data/fake"   # change karo agar alag hai

DEST_TRAIN_REAL = "data/train/real"
DEST_TRAIN_FAKE = "data/train/fake"
DEST_VAL_REAL   = "data/val/real"
DEST_VAL_FAKE   = "data/val/fake"

for path in [DEST_TRAIN_REAL, DEST_TRAIN_FAKE,
             DEST_VAL_REAL,   DEST_VAL_FAKE]:
    os.makedirs(path, exist_ok=True)

def split_and_copy(src, train_dst, val_dst, split=0.8):
    imgs = [f for f in os.listdir(src)
            if f.endswith(('.jpg', '.png', '.jpeg'))]
    random.shuffle(imgs)
    cut       = int(len(imgs) * split)
    train_imgs = imgs[:cut]
    val_imgs   = imgs[cut:]

    for img in train_imgs:
        shutil.copy(os.path.join(src, img),
                    os.path.join(train_dst, img))
    for img in val_imgs:
        shutil.copy(os.path.join(src, img),
                    os.path.join(val_dst, img))

    print(f"{src} → Train: {len(train_imgs)}, Val: {len(val_imgs)}")

split_and_copy(SOURCE_REAL, DEST_TRAIN_REAL, DEST_VAL_REAL)
split_and_copy(SOURCE_FAKE, DEST_TRAIN_FAKE, DEST_VAL_FAKE)

print("\n✅ Data preparation complete!")
print("Train real:", len(os.listdir(DEST_TRAIN_REAL)))
print("Train fake:", len(os.listdir(DEST_TRAIN_FAKE)))
print("Val real:  ", len(os.listdir(DEST_VAL_REAL)))
print("Val fake:  ", len(os.listdir(DEST_VAL_FAKE)))
