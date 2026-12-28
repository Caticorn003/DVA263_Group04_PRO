"""Tests for the shared dev/eval splits (src/splits.py)."""
import os

import numpy as np
import pandas as pd
import pytest

from src.data import ALL_CATEGORIES
from src.features import load_features
from src.splits import N_SPLITS, get_dev_indices, get_eval_indices, make_split

MAX_K = 5  # the largest k in the k-shot experiment

SPLIT_SEEDS = list(range(N_SPLITS))


@pytest.fixture(scope="module")
def data():
    """data[category] = (X, y) for every category, read once."""
    return {cat: load_features(cat)[:2] for cat in ALL_CATEGORIES}


@pytest.mark.parametrize("cat", ALL_CATEGORIES)
@pytest.mark.parametrize("split_seed", SPLIT_SEEDS)
def test_dev_and_eval_share_no_images(data, cat, split_seed):
    X, y = data[cat]
    dev_idx, eval_idx = get_dev_indices(y, split_seed), get_eval_indices(y, split_seed)
    assert not set(dev_idx) & set(eval_idx), "An image is in both dev and eval"
    assert sorted(np.concatenate([dev_idx, eval_idx])) == list(range(len(y))), "Dev and eval are not all images once"


@pytest.mark.parametrize("cat", ALL_CATEGORIES)
@pytest.mark.parametrize("split_seed", SPLIT_SEEDS)
def test_the_indices_point_at_the_dev_and_eval_images(data, cat, split_seed):
    """01 uses get_dev_indices and the error analysis get_eval_indices, so both must match make_split."""
    X, y = data[cat]
    _, y_dev, _, y_eval = make_split(X, y, split_seed)
    np.testing.assert_array_equal(y[get_dev_indices(y, split_seed)], y_dev)
    np.testing.assert_array_equal(y[get_eval_indices(y, split_seed)], y_eval)


@pytest.mark.parametrize("cat", ALL_CATEGORIES)
def test_every_defect_type_has_at_least_max_k_dev_images_and_some_eval_images(data, cat):
    X, y = data[cat]
    n_classes = len(np.unique(y))
    for split_seed in SPLIT_SEEDS:
        _, y_dev, _, y_eval = make_split(X, y, split_seed)
        assert np.bincount(y_dev, minlength=n_classes).min() >= MAX_K, f"{cat} split {split_seed}: k={MAX_K} impossible"
        assert np.bincount(y_eval, minlength=n_classes).min() >= 1, f"{cat} split {split_seed}: a type is missing in eval"


def test_same_seed_gives_the_same_split_and_other_seeds_differ(data):
    X, y = data["carpet"]
    first, again, other = make_split(X, y, 0), make_split(X, y, 0), make_split(X, y, 1)
    for a, b in zip(first, again):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(get_eval_indices(y, 0), get_eval_indices(y, 1))


@pytest.mark.parametrize("cat", ALL_CATEGORIES)
def test_scaler_is_fitted_on_dev_only(data, cat):
    """After scaling, the dev features have mean 0. If eval had been used, dev would not be exactly 0."""
    X, y = data[cat]
    X_dev, _, X_eval, _ = make_split(X, y, 0, use_pca=False)
    np.testing.assert_allclose(X_dev.mean(axis=0), 0, atol=1e-6)
    assert X_dev.shape[1] == X_eval.shape[1] == X.shape[1]


@pytest.mark.parametrize("cat", ALL_CATEGORIES)
def test_pca_is_fitted_on_dev_only(data, cat):
    """PCA has two known properties on the images it was fitted on: every component has mean 0,
    and the components are uncorrelated. If eval were part of the fit, neither would hold for dev."""
    X, y = data[cat]
    X_dev, _, _, _ = make_split(X, y, 0, use_pca=True)
    np.testing.assert_allclose(X_dev.mean(axis=0), 0, atol=1e-6, err_msg="PCA was not centred on dev")
    cov = np.cov(X_dev, rowvar=False)
    off_diagonal = cov - np.diag(np.diag(cov))
    assert np.abs(off_diagonal).max() < 1e-6 * np.abs(cov).max(), "PCA components are correlated on dev"


PREDS_FILE = "results/supervised_preds.csv"


@pytest.mark.skipif(not os.path.exists(PREDS_FILE), reason="needs the results from 03")
def test_03_used_the_same_eval_images_as_splits_py(data):
    """03 has its own copy of the split code. This fails if the two stop giving the same eval images."""
    preds = pd.read_csv(PREDS_FILE, usecols=["category", "split", "model", "k", "draw", "orig_idx"])
    one_run = preds[(preds["model"] == "svm_rbf") & (preds["k"] == 1) & (preds["draw"] == 0)]
    for (cat, split_seed), rows in one_run.groupby(["category", "split"]):
        _, y = data[cat]
        assert sorted(rows["orig_idx"]) == sorted(get_eval_indices(y, split_seed)), \
            f"{cat} split {split_seed}: 03 used other eval images than src/splits.py"
