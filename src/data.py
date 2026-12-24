"""Dataset constants and image loading for MVTec AD."""
import os
import numpy as np
import pandas as pd
from PIL import Image

# Relative to the folder the notebook runs in (the repo root)
DATASET_ROOT = "./MVTecAD"

TEXTURE_CATEGORIES = ["carpet", "leather", "tile", "wood"]
OBJECT_CATEGORIES = ["hazelnut", "metal_nut", "bottle", "capsule"]
ALL_CATEGORIES = TEXTURE_CATEGORIES + OBJECT_CATEGORIES

IMG_SIZE = (128, 128)


def get_image_paths(folder):
    """Returns sorted paths to all PNG/JPG images in a folder, ignoring hidden files."""
    valid_exts = (".png", ".jpg", ".jpeg")
    return sorted([
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if not f.startswith(".") and f.lower().endswith(valid_exts)
    ])


def explore_dataset(dataset_root, categories):
    records = []
    for cat in categories:
        cat_group = "Texture" if cat in TEXTURE_CATEGORIES else "Object"
        good_dir = os.path.join(dataset_root, cat, "train", "good")
        n_good = len(get_image_paths(good_dir))

        test_dir = os.path.join(dataset_root, cat, "test")
        defect_folders = sorted([
            d for d in os.listdir(test_dir)
            if os.path.isdir(os.path.join(test_dir, d)) and d not in ["good", "combined"]
        ])

        for defect in defect_folders:
            n_imgs = len(get_image_paths(os.path.join(test_dir, defect)))
            records.append({
                "Group": cat_group, # texture/object
                "Category": cat, # eg. carpet, wood, bottle, etc.
                "Defect_Type": defect, #eg. cut, hole, crack, etc.
                "Train_Good_Count": n_good,
                "Test_Defect_Count": n_imgs
            })

    return pd.DataFrame(records)


def load_category_images(dataset_root, category, img_size=(128, 128)):
    good_paths = get_image_paths(os.path.join(dataset_root, category, "train", "good"))
    X_good = []
    for p in good_paths:
        img = Image.open(p).convert("RGB").resize(img_size) #convert to RGB (3 channels) and resize
        X_good.append(np.asarray(img, dtype=np.float32) / 255.0) # normalize ([0.0 , 1.0])
    X_good = np.array(X_good)

    test_dir = os.path.join(dataset_root, category, "test")
    defect_names = sorted([
        d for d in os.listdir(test_dir)
        if os.path.isdir(os.path.join(test_dir, d)) and d not in ["good", "combined"]
    ])

    X_defects, y_defects = [], []
    for label_idx, defect in enumerate(defect_names):
        defect_paths = get_image_paths(os.path.join(test_dir, defect))
        for p in defect_paths:
            img = Image.open(p).convert("RGB").resize(img_size) #convert to RGB (3 channels) and resize
            X_defects.append(np.asarray(img, dtype=np.float32) / 255.0) # normalize ([0.0 , 1.0])
            y_defects.append(label_idx)

    return X_good, np.array(X_defects), np.array(y_defects), defect_names


# TODO: add a function that reads the ground-truth masks
# (MVTecAD/<category>/ground_truth/<defect>/<nr>_mask.png) and computes the
# defect area as the share of the image covered by the mask, per defect type.
# Only for analysing defect size (hypothesis test). NEVER use it as a feature
# or model input, since that would leak information about the answer.
