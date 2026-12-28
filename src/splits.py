"""Shared dev/eval splits, so both notebooks use exactly the same images.

Used by 02_clustering.ipynb and 03_supervised.ipynb.
Changes here affect all results, so both notebooks must be rerun.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

N_SPLITS = 10        # number of different splits (split_seed = 0, 1, ..., 9)
EVAL_RATIO = 0.40    # share of the images that is only used for testing
PCA_VARIANCE = 0.95  # keep enough components to explain 95% of the variance
RANDOM_STATE = 42    # fixed seed for PCA


def make_split(X, y, split_seed, use_pca=True):
    """
    Splits one category into dev and eval, then scales the features and applies PCA.
    Set use_pca=False to only split and scale (for the comparison with and without PCA).
    Returns X_dev, y_dev, X_eval, y_eval.
    """
    # Same split_seed -> same split. stratify keeps the share of each defect type equal.
    X_dev, X_eval, y_dev, y_eval = train_test_split(
        X, y, test_size=EVAL_RATIO, stratify=y, random_state=split_seed
    )

    # Fit on dev only, so nothing about the eval images leaks into the preprocessing
    scaler = StandardScaler().fit(X_dev)
    X_dev = scaler.transform(X_dev)
    X_eval = scaler.transform(X_eval)

    if use_pca:
        pca = PCA(n_components=PCA_VARIANCE, random_state=RANDOM_STATE).fit(X_dev)
        X_dev = pca.transform(X_dev)
        X_eval = pca.transform(X_eval)

    return X_dev, y_dev, X_eval, y_eval


def get_dev_indices(y, split_seed):
    """
    Returns the row numbers of the dev images in the same order as X_dev and y_dev from make_split.
    Used in 01 to compare feature sets on dev only, without touching the eval images.
    """
    dev_indices, _ = train_test_split(
        np.arange(len(y)), test_size=EVAL_RATIO, stratify=y, random_state=split_seed
    )
    return dev_indices


def get_eval_indices(y, split_seed):
    """
    Returns the row numbers of the eval images in the same order as X_eval and y_eval
    from make_split. Used in the error analysis to find the misclassified images.
    """
    # Same settings as in make_split, but splits the row numbers instead of the features
    _, eval_indices = train_test_split(
        np.arange(len(y)), test_size=EVAL_RATIO, stratify=y, random_state=split_seed
    )
    return eval_indices
