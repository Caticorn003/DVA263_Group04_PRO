"""Clustering, and turning clusters into defect-type predictions.

Used by 02_clustering.ipynb. Kept here so that the tests in tests/test_clustering.py can check it.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import confusion_matrix

CLUSTERING_METHODS = ["kmeans", "ward"]
KMEANS_N_INIT = 20   # k-means is started 20 times and the best run is kept, so one bad start does not decide
RANDOM_STATE = 42


def match_clusters_to_labels(y_dev, dev_clusters, n_classes):
    """
    Decides which defect type each cluster stands for, using the dev labels.
    Every cluster gets its own defect type (one-to-one), chosen so that as many dev images as possible
    are correct (the Hungarian algorithm, linear_sum_assignment).
    Returns mapping, where mapping[cluster] is the defect type of that cluster.
    """
    # counts[t, c] = number of dev images of defect type t in cluster c
    counts = confusion_matrix(y_dev, dev_clusters, labels=np.arange(n_classes))
    # linear_sum_assignment minimises, so the counts are negated to maximise them
    types, clusters = linear_sum_assignment(-counts)
    mapping = np.empty(n_classes, dtype=int)
    mapping[clusters] = types
    return mapping


def predict_nearest_centroid(X_dev, dev_clusters, X_eval, n_clusters):
    """
    Puts each eval image in the cluster whose centre (mean of its dev images) is closest.
    Needed for Ward, which has no predict(). An empty cluster can never be chosen.
    """
    centres = np.full((n_clusters, X_dev.shape[1]), np.inf)
    for c in range(n_clusters):
        if np.any(dev_clusters == c):
            centres[c] = X_dev[dev_clusters == c].mean(axis=0)
    distances = np.linalg.norm(X_eval[:, None, :] - centres[None, :, :], axis=2)
    return np.argmin(distances, axis=1)


def cluster_dev(method, X_dev, n_clusters):
    """Clusters the dev images without looking at any labels. Returns (cluster per dev image, fitted model)."""
    if method == "kmeans":
        model = KMeans(n_clusters=n_clusters, n_init=KMEANS_N_INIT, random_state=RANDOM_STATE).fit(X_dev)
    elif method == "ward":
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward").fit(X_dev)
    else:
        raise ValueError(f"Unknown clustering method: {method}")
    return model.labels_, model


def cluster_and_predict(method, X_dev, y_dev, X_eval, n_classes):
    """
    The whole clustering step for one split:
    1. cluster the dev images (no labels), 2. match the clusters to defect types (dev labels),
    3. put the eval images in clusters and give them that cluster's defect type.
    The eval labels are never used. Returns (y_pred for eval, cluster per dev image).
    """
    dev_clusters, model = cluster_dev(method, X_dev, n_classes)
    mapping = match_clusters_to_labels(y_dev, dev_clusters, n_classes)
    if method == "kmeans":
        eval_clusters = model.predict(X_eval)
    else:
        eval_clusters = predict_nearest_centroid(X_dev, dev_clusters, X_eval, n_classes)
    return mapping[eval_clusters], dev_clusters
