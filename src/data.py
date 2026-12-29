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


def compute_mask_areas(dataset_root, categories):
    """
    Share of each defect image that the ground-truth mask marks as defect (0 = nothing, 1 = the whole image).
    Only for the hypothesis about defect size. NEVER use it as a feature or model input:
    the mask is drawn from the answer, so it would leak the label.
    Returns one row per defect image: category, defect, image, area.
    """
    records = []
    for cat in categories:
        test_dir = os.path.join(dataset_root, cat, "test")
        defect_names = sorted([
            d for d in os.listdir(test_dir)
            if os.path.isdir(os.path.join(test_dir, d)) and d not in ["good", "combined"]
        ])
        for defect in defect_names:
            for image_path in get_image_paths(os.path.join(test_dir, defect)):
                name = os.path.splitext(os.path.basename(image_path))[0]
                mask_path = os.path.join(dataset_root, cat, "ground_truth", defect, f"{name}_mask.png")
                if not os.path.exists(mask_path):
                    raise FileNotFoundError(f"No mask for {image_path}")
                mask = Image.open(mask_path)
                # The mask must belong to this image, so it must have the same size
                if mask.size != Image.open(image_path).size:
                    raise ValueError(f"Mask and image have different sizes: {mask_path}")
                # Full resolution, since resizing would blur the edges of small defects
                area = np.mean(np.asarray(mask.convert("L")) > 0)
                records.append({"category": cat, "defect": defect, "image": os.path.basename(image_path),
                                "area": float(area)})
    return pd.DataFrame(records)
