"""Computes and loads the handcrafted features, so all notebooks use the same definitions.

01_data_features.ipynb computes the features and saves them in features.csv.
02_clustering.ipynb and 03_supervised.ipynb read them with load_features.
"""
import numpy as np
import pandas as pd

FEATURES_FILE = "features.csv"


def load_features(category):
    """
    Reads the features for one category from features.csv.
    Returns X (one row per image, one named column per feature),
    y (label numbers) and defect_names, where defect_names[y[i]] is the defect type of image i.
    """
    df = pd.read_csv(FEATURES_FILE)
    df = df[df["category"] == category].reset_index(drop=True)

    # Turn the defect names into numbers 0, 1, 2, ... in alphabetical order
    y, defect_names = pd.factorize(df["label"], sort=True)

    # The label must never be part of X, since that would give the model the answer
    X = df.drop(columns=["category", "label"])
    return X, y, list(defect_names)


def build_feature_names():
    """Returns readable names for all 45 handcrafted features."""
    names = []
    for prefix in ["raw", "diff"]:
        for ch in ["R", "G", "B"]:
            for stat in ["mean", "std", "p95"]:
                names.append(f"{prefix}_{ch}_{stat}")
    for thresh in ["z2.0", "z3.5", "z5.0"]:
        names.append(f"area_ratio_{thresh}")
    for prefix in ["raw_grad", "diff_grad"]:
        for stat in ["mean", "std", "max"]:
            names.append(f"{prefix}_{stat}")
    for r in range(3):
        for c in range(3):
            names.append(f"grid_r{r}c{c}_mean")
            names.append(f"grid_r{r}c{c}_max")
    return names


def extract_handcrafted_features(X_images, X_good):
    """
    Computes 45 domain-engineered features per image using 'train/good'
    as the normal reference distribution.
    """
    mu_good = np.mean(X_good, axis=0)
    sigma_good = np.std(X_good, axis=0) + 1e-6 #+ 1e-6 prevents division by zero

    features = []
    for img in X_images:
        diff = np.abs(img - mu_good)
        row = []

        # Color & intensity statistics (9 raw + 9 diff = 18 features)
        for arr in [img, diff]:
            for ch in range(3):
                channel_vals = arr[:, :, ch]
                row.extend([
                    np.mean(channel_vals),
                    np.std(channel_vals),
                    np.percentile(channel_vals, 95)
                ])

        # Estimated defect area ratio above normal noise thresholds (3 features)
        z_map = np.mean(diff / sigma_good, axis=2)
        for thresh in [2.0, 3.5, 5.0]:
            row.append(np.mean(z_map > thresh))

        # Edge / gradient magnitude statistics (3 raw + 3 diff = 6 features)
        for arr in [img, diff]:
            gray = np.mean(arr, axis=2)
            gx = np.abs(gray[:, 1:] - gray[:, :-1])
            gy = np.abs(gray[1:, :] - gray[:-1, :])
            grad_mag = np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)
            row.extend([np.mean(grad_mag), np.std(grad_mag), np.max(grad_mag)])

        # Spatial 3x3 grid pooling on grayscale difference map (18 features)
        gray_diff = np.mean(diff, axis=2)
        h, w = gray_diff.shape
        h_splits = np.array_split(np.arange(h), 3)
        w_splits = np.array_split(np.arange(w), 3)
        for hs in h_splits:
            for ws in w_splits:
                patch = gray_diff[np.ix_(hs, ws)]
                row.extend([np.mean(patch), np.max(patch)])

        features.append(row)

    return np.array(features, dtype=np.float32)
