"""Tests for loading the images (src/data.py).

They use a tiny made-up dataset with the same folders as MVTecAD, so they need neither the real data nor much time.
"""
import pytest
from PIL import Image

from src.data import explore_dataset, load_category_images


@pytest.fixture
def fake_dataset(tmp_path):
    """A tiny made-up category with the same folders as MVTecAD, including 'good' and 'combined' in test/."""
    folders = {"train/good": 3, "test/good": 2, "test/combined": 2, "test/hole": 2, "test/cut": 1}
    for folder, n_images in folders.items():
        path = tmp_path / "fake" / folder
        path.mkdir(parents=True)
        for i in range(n_images):
            Image.new("RGB", (16, 16), color=(i * 40, 0, 0)).save(path / f"{i:03d}.png")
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
