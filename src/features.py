"""Loads the saved features, so both notebooks read them in the same way.

features.csv is created in 01_data_features.ipynb.
Used by 02_clustering.ipynb and 03_supervised.ipynb.
"""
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
