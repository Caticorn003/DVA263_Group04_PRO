"""Tests for the handcrafted features (src/features.py) and the saved features.csv.

Most tests use small made-up images, so they need neither the dataset nor much time.
"""
import os

import numpy as np
import pandas as pd
import pytest

from src.data import ALL_CATEGORIES, DATASET_ROOT, IMG_SIZE, load_category_images
from src.features import (FEATURES_FILE, build_feature_names, build_histogram_feature_names, extract_handcrafted_features,
                          extract_histogram_features, lbp_histogram, load_features)

N_FEATURES = 90

# Number of images per defect type, counted in the MVTecAD folders ("combined" is left out)
EXPECTED_COUNTS = {
    "carpet": {"color": 19, "cut": 17, "hole": 17, "metal_contamination": 17, "thread": 19},
    "leather": {"color": 19, "cut": 19, "fold": 17, "glue": 19, "poke": 18},
    "tile": {"crack": 17, "glue_strip": 18, "gray_stroke": 16, "oil": 18, "rough": 15},
    "wood": {"color": 8, "hole": 10, "liquid": 10, "scratch": 21},
    "hazelnut": {"crack": 18, "cut": 17, "hole": 18, "print": 17},
    "metal_nut": {"bent": 25, "color": 22, "flip": 23, "scratch": 23},
    "bottle": {"broken_large": 20, "broken_small": 22, "contamination": 21},
    "capsule": {"crack": 23, "faulty_imprint": 22, "poke": 21, "scratch": 23, "squeeze": 20},
}


@pytest.fixture(scope="module")
def fake_images():
    """Ten made-up 'good' images and six made-up images to compute features for."""
    rng = np.random.default_rng(0)
    X_good = rng.random((10, 32, 32, 3), dtype=np.float32)
    X_images = rng.random((6, 32, 32, 3), dtype=np.float32)
    return X_images, X_good


# ---------------------------------------------------------------- the feature function

def test_there_are_90_unique_feature_names():
    names = build_feature_names()
    assert len(names) == N_FEATURES
    assert len(set(names)) == N_FEATURES, "Two features have the same name"


def test_one_row_with_90_numbers_per_image(fake_images):
    X_images, X_good = fake_images
    F = extract_handcrafted_features(X_images, X_good)
    assert F.shape == (len(X_images), N_FEATURES)
    assert np.isfinite(F).all(), "A feature is NaN or infinite"


def test_each_image_gets_the_same_features_alone_as_in_a_batch(fake_images):
    """If this holds, an image's features do not depend on the other defect images,
    so no information can leak between dev and eval."""
    X_images, X_good = fake_images
    batch = extract_handcrafted_features(X_images, X_good)
    for i in range(len(X_images)):
        alone = extract_handcrafted_features(X_images[i:i + 1], X_good)
        np.testing.assert_allclose(alone[0], batch[i], err_msg=f"Image {i} differs alone and in a batch")


def test_same_input_gives_same_features(fake_images):
    X_images, X_good = fake_images
    np.testing.assert_array_equal(extract_handcrafted_features(X_images, X_good),
                                  extract_handcrafted_features(X_images, X_good))


def test_an_image_equal_to_the_good_mean_has_no_difference(fake_images):
    """D = |X - mean of good| is zero for the mean image itself, so every diff feature must be 0."""
    _, X_good = fake_images
    mean_image = X_good.mean(axis=0, keepdims=True)
    F = pd.DataFrame(extract_handcrafted_features(mean_image, X_good), columns=build_feature_names())
    diff_columns = [c for c in F.columns if c.startswith(("diff_", "area_ratio_", "grid_"))]
    np.testing.assert_allclose(F[diff_columns].to_numpy(), 0, atol=1e-6)


# ---------------------------------------------------------------- the histogram features

def histogram_table(images):
    return pd.DataFrame(extract_histogram_features(images), columns=build_histogram_feature_names())


def test_each_histogram_counts_every_pixel_once(fake_images):
    """A histogram gives the share of pixels in each bin, so the bins of one histogram add up to 1."""
    F = histogram_table(fake_images[0])
    for prefix in ["hist_R_", "hist_G_", "hist_B_", "sobel_hist_", "lbp_"]:
        columns = [c for c in F.columns if c.startswith(prefix)]
        np.testing.assert_allclose(F[columns].sum(axis=1), 1, atol=1e-6, err_msg=f"{prefix} does not add up to 1")


def test_a_one_colour_image_fills_one_colour_bin_and_has_no_edges():
    image = np.empty((1, 16, 16, 3), dtype=np.float32)
    image[..., :] = [0.3, 0.6, 0.9]          # bins of width 1/8: 0.3 -> bin 2, 0.6 -> bin 4, 0.9 -> bin 7
    F = histogram_table(image).iloc[0]
    for ch, expected_bin in zip("RGB", [2, 4, 7]):
        assert F[f"hist_{ch}_{expected_bin}"] == pytest.approx(1), f"channel {ch} is not in the right bin"
    assert F["sobel_hist_0"] == pytest.approx(1) and F["sobel_mean"] == pytest.approx(0)
    assert F["lbp_8"] == pytest.approx(1), "in a flat area every neighbour is as bright as the pixel"


@pytest.mark.parametrize("patch, expected_code", [
    ([[1, 1, 1], [1, 0, 1], [1, 1, 1]], 8),        # a dark spot: all 8 neighbours brighter
    ([[0, 0, 0], [0, 1, 0], [0, 0, 0]], 0),        # a bright spot: no neighbour brighter
    ([[1, 1, 1], [0, .5, 0], [0, 0, 0]], 3),       # an edge: the 3 neighbours above are brighter
    ([[1, 0, 1], [0, .5, 0], [1, 0, 1]], 9),       # brighter and darker alternate: not a simple pattern
])
def test_lbp_gives_the_right_code(patch, expected_code):
    """One 3x3 patch has one centre pixel, so all of it must get the expected code."""
    histogram = lbp_histogram(np.array(patch, dtype=float))
    assert histogram[expected_code] == pytest.approx(1)


def test_the_histogram_columns_hold_the_histogram_features(fake_images):
    """The names say which column is which (03 groups the columns by name), so the columns
    called hist_, sobel_ and lbp_ must hold exactly the histogram features."""
    X_images, X_good = fake_images
    F = pd.DataFrame(extract_handcrafted_features(X_images, X_good), columns=build_feature_names())
    np.testing.assert_allclose(F[build_histogram_feature_names()].to_numpy(), extract_histogram_features(X_images))


def test_histograms_do_not_depend_on_where_things_are(fake_images):
    """The reason for these features: turning the image 90 degrees moves every pixel but must not change them."""
    images = fake_images[0]
    turned = np.rot90(images, k=1, axes=(1, 2)).copy()
    np.testing.assert_allclose(extract_histogram_features(turned), extract_histogram_features(images), atol=1e-5)


# ---------------------------------------------------------------- the saved features.csv

@pytest.fixture(scope="module")
def features_table():
    return pd.read_csv(FEATURES_FILE)


def test_features_csv_has_the_right_columns(features_table):
    assert list(features_table.columns) == ["category", "label"] + build_feature_names()


def test_features_csv_has_no_missing_or_infinite_values(features_table):
    numbers = features_table[build_feature_names()].to_numpy()
    assert np.isfinite(numbers).all(), "features.csv contains NaN or infinite values"


def test_features_csv_has_every_defect_image(features_table):
    counts = features_table.groupby("category")["label"].value_counts()
    for cat in ALL_CATEGORIES:
        assert counts[cat].to_dict() == EXPECTED_COUNTS[cat], f"Wrong images per defect type in {cat}"
    assert len(features_table) == 649


def test_combined_and_masks_are_not_used(features_table):
    assert "combined" not in set(features_table["label"]), "'combined' has several defects per image"
    mask_columns = [c for c in features_table.columns if "mask" in c.lower()]
    assert not mask_columns, f"Mask information must never be a feature: {mask_columns}"


def test_load_features_never_returns_the_label():
    X, y, defect_names = load_features("wood")
    assert "label" not in X.columns and "category" not in X.columns
    assert defect_names == sorted(defect_names)
    assert len(X) == len(y) == 49


def test_label_numbers_are_alphabetical_whatever_the_row_order(features_table, tmp_path, monkeypatch):
    """03 saves y_true as numbers, so number 0 must always mean the same defect type:
    the first in alphabetical order. That must not depend on the order of the rows in features.csv."""
    shuffled = features_table.sample(frac=1, random_state=0)
    shuffled.to_csv(tmp_path / "features.csv", index=False)
    monkeypatch.setattr("src.features.FEATURES_FILE", str(tmp_path / "features.csv"))

    for cat in ALL_CATEGORIES:
        _, y, defect_names = load_features(cat)
        true_labels = shuffled.loc[shuffled["category"] == cat, "label"].to_numpy()
        assert defect_names == sorted(EXPECTED_COUNTS[cat]), f"{cat}: defect types not numbered alphabetically"
        assert list(np.array(defect_names)[y]) == list(true_labels), f"{cat}: a label number points at the wrong type"


# ---------------------------------------------------------------- needs the images (slower)

@pytest.mark.skipif(not os.path.isdir(DATASET_ROOT), reason="needs the MVTecAD folder")
def test_features_csv_matches_the_feature_function(features_table):
    """Recomputes bottle (the smallest category) and compares with features.csv.
    Fails if someone changes the feature code without rerunning 01."""
    X_good, X_defects, y_defects, defect_names = load_category_images(DATASET_ROOT, "bottle", IMG_SIZE)
    recomputed = extract_handcrafted_features(X_defects, X_good)
    saved = features_table[features_table["category"] == "bottle"]
    assert list(saved["label"]) == [defect_names[i] for i in y_defects]
    np.testing.assert_allclose(saved[build_feature_names()].to_numpy(), recomputed, atol=1e-4,
                               err_msg="features.csv is out of date: rerun 01_data_features.ipynb")
