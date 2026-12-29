"""Computes and loads the 90 handcrafted features, so all notebooks use the same definitions.

01_data_features.ipynb computes the features and saves them in features.csv.
02_clustering.ipynb and 03_supervised.ipynb read them with load_features.
"""
import numpy as np
import pandas as pd
from scipy.ndimage import sobel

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
    """Returns readable names for all 90 handcrafted features, in the same order as extract_handcrafted_features."""
    return build_pixel_feature_names() + build_histogram_feature_names()


def extract_handcrafted_features(X_images, X_good):
    """All 90 features per image: 45 that compare each pixel with train/good and 45 histograms."""
    return np.hstack([extract_pixel_features(X_images, X_good), extract_histogram_features(X_images)])


def build_pixel_feature_names():
    """Returns readable names for the 45 features that compare each pixel with train/good."""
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


def extract_pixel_features(X_images, X_good):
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


# ---------------------------------------------------------------- histogram features
# These describe how much of something an image contains, not where it is, so they do not depend on
# the object lying in the same place as in train/good (unlike the pixel features above).

N_BINS = 8
SOBEL_MAX = 2.0   # stronger edges are counted in the last bin
LBP_CODES = 10    # 0-8: uniform patterns by number of brighter neighbours, 9: all other patterns


def build_histogram_feature_names():
    """Returns readable names for the 45 histogram features."""
    names = [f"hist_{ch}_{b}" for ch in ["R", "G", "B"] for b in range(N_BINS)]
    names += [f"sobel_hist_{b}" for b in range(N_BINS)] + ["sobel_mean", "sobel_std", "sobel_p99"]
    names += [f"lbp_{code}" for code in range(LBP_CODES)]
    return names


def lbp_codes(gray):
    """
    Rotation-invariant uniform LBP code (8 neighbours) for every pixel except the border.
    For each pixel, the 8 neighbours are marked 1 if they are at least as bright as the pixel.
    Patterns with at most two changes between 0 and 1 around the circle (edges, corners, spots, flat areas)
    get the number of ones as code (0-8); all other patterns get code 9. Rotating the image does not change it.
    """
    centre = gray[1:-1, 1:-1]
    h, w = gray.shape
    neighbours = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]   # in a circle
    bits = np.stack([gray[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx] >= centre for dy, dx in neighbours])
    changes = np.sum(bits != np.roll(bits, 1, axis=0), axis=0)
    return np.where(changes <= 2, bits.sum(axis=0), LBP_CODES - 1)


def lbp_histogram(gray):
    """Share of pixels with each LBP code."""
    codes = lbp_codes(gray)
    return np.bincount(codes.ravel(), minlength=LBP_CODES) / codes.size


def sobel_magnitude(gray):
    """Edge strength per pixel: how fast the brightness changes, in any direction."""
    return np.hypot(sobel(gray, axis=0), sobel(gray, axis=1))


def extract_histogram_features(X_images):
    """Computes 45 histogram features per image: colour (24), Sobel edge strength (11) and LBP texture (10)."""
    features = []
    for img in X_images:
        gray = np.mean(img, axis=2)
        row = []

        # Colour histogram: share of pixels in each of 8 brightness levels, per RGB channel (24 features)
        for ch in range(3):
            row.extend(np.histogram(img[:, :, ch], bins=N_BINS, range=(0, 1))[0] / gray.size)

        # Sobel edge strength: histogram, mean, spread and the strongest 1% (8 + 3 = 11 features)
        grad = sobel_magnitude(gray)
        row.extend(np.histogram(np.clip(grad, 0, SOBEL_MAX), bins=N_BINS, range=(0, SOBEL_MAX))[0] / grad.size)
        row.extend([np.mean(grad), np.std(grad), np.percentile(grad, 99)])

        # LBP texture: share of each local pattern (10 features)
        row.extend(lbp_histogram(gray))

        features.append(row)

    return np.array(features, dtype=np.float32)
