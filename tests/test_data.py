"""Tests for loading the images and masks (src/data.py).

They use a tiny made-up dataset with the same folders as MVTecAD, so they need neither the real data nor much time.
"""
import os

import numpy as np
import pytest
from PIL import Image

from src.data import compute_mask_areas, explore_dataset, load_category_images

# Made-up masks (16 x 16 = 256 pixels) and the share of white pixels in each
MASK_WHITE_PIXELS = {"hole/000": 128, "hole/001": 4, "cut/000": 16, "combined/000": 200, "combined/001": 200}


def save_mask(path, n_white):
    mask = np.zeros(256, dtype=np.uint8)
    mask[:n_white] = 255
    Image.fromarray(mask.reshape(16, 16), mode="L").save(path)


@pytest.fixture
def fake_dataset(tmp_path):
    """A tiny made-up category with the same folders as MVTecAD, including 'good' and 'combined' in test/."""
    folders = {"train/good": 3, "test/good": 2, "test/combined": 2, "test/hole": 2, "test/cut": 1}
    for folder, n_images in folders.items():
        path = tmp_path / "fake" / folder
        path.mkdir(parents=True)
        for i in range(n_images):
            Image.new("RGB", (16, 16), color=(i * 40, 0, 0)).save(path / f"{i:03d}.png")
    for name, n_white in MASK_WHITE_PIXELS.items():
        defect, number = name.split("/")
        (tmp_path / "fake" / "ground_truth" / defect).mkdir(parents=True, exist_ok=True)
        save_mask(tmp_path / "fake" / "ground_truth" / defect / f"{number}_mask.png", n_white)
    return str(tmp_path)


def test_loading_skips_good_and_combined_in_test(fake_dataset):
    """Only single-defect images may be loaded as defects: test/good has no defect and
    test/combined has several defects in one image."""
    X_good, X_defects, y_defects, defect_names = load_category_images(fake_dataset, "fake", (8, 8))
    assert defect_names == ["cut", "hole"]
    assert len(X_defects) == len(y_defects) == 3
    assert len(X_good) == 3, "The defect-free reference must come from train/good only"


def test_data_exploration_skips_good_and_combined_in_test(fake_dataset):
    table = explore_dataset(fake_dataset, ["fake"])
    assert sorted(table["Defect_Type"]) == ["cut", "hole"]


# ---------------------------------------------------------------- mask area

def test_mask_area_is_the_share_of_white_pixels(fake_dataset):
    areas = compute_mask_areas(fake_dataset, ["fake"]).set_index(["defect", "image"])["area"]
    assert areas["hole", "000.png"] == pytest.approx(128 / 256)
    assert areas["hole", "001.png"] == pytest.approx(4 / 256)
    assert areas["cut", "000.png"] == pytest.approx(16 / 256)


def test_mask_area_has_one_row_per_single_defect_image(fake_dataset):
    """The same images as the features: no defect-free images and no 'combined'."""
    areas = compute_mask_areas(fake_dataset, ["fake"])
    assert sorted(zip(areas["defect"], areas["image"])) == [("cut", "000.png"), ("hole", "000.png"), ("hole", "001.png")]


def test_a_missing_mask_is_an_error(fake_dataset):
    """A missing mask must stop the run, not silently give a smaller defect type."""
    os.remove(os.path.join(fake_dataset, "fake", "ground_truth", "hole", "001_mask.png"))
    with pytest.raises(FileNotFoundError):
        compute_mask_areas(fake_dataset, ["fake"])


def test_a_mask_of_another_size_is_an_error(fake_dataset):
    """A mask with another size than its image cannot belong to it."""
    Image.new("L", (8, 8)).save(os.path.join(fake_dataset, "fake", "ground_truth", "cut", "000_mask.png"))
    with pytest.raises(ValueError):
        compute_mask_areas(fake_dataset, ["fake"])
