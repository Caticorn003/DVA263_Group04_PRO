"""Tests for turning clusters into defect-type predictions (src/clustering.py).

Small made-up examples where the right answer is known in advance.
"""
import numpy as np
import pytest

from src.clustering import (CLUSTERING_METHODS, cluster_and_predict, cluster_dev, match_clusters_to_labels,
                            predict_nearest_centroid)


@pytest.fixture(scope="module")
def clear_groups():
    """Three defect types that form three clearly separated groups, 10 dev and 5 eval images each."""
    rng = np.random.default_rng(0)
    centres = np.array([[0, 0], [10, 0], [0, 10]])

    def make(n_per_type):
        X = np.vstack([c + rng.normal(scale=0.5, size=(n_per_type, 2)) for c in centres])
        y = np.repeat(np.arange(3), n_per_type)
        return X, y

    X_dev, y_dev = make(10)
    X_eval, y_eval = make(5)
    return X_dev, y_dev, X_eval, y_eval


# ---------------------------------------------------------------- matching clusters to defect types

def test_perfect_clusters_with_other_numbers_are_matched_exactly():
    """The cluster numbers are arbitrary, so perfect clusters must give perfect predictions."""
    y_dev = np.array([0, 0, 1, 1, 2, 2])
    dev_clusters = np.array([2, 2, 0, 0, 1, 1])
    mapping = match_clusters_to_labels(y_dev, dev_clusters, n_classes=3)
    np.testing.assert_array_equal(mapping[dev_clusters], y_dev)


def test_every_cluster_gets_its_own_defect_type():
    """Even if one type is the majority in every cluster, two clusters may not get the same type,
    otherwise some type could never be predicted."""
    y_dev = np.array([0, 0, 0, 1, 0, 0, 2, 0])
    dev_clusters = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    mapping = match_clusters_to_labels(y_dev, dev_clusters, n_classes=3)
    assert sorted(mapping) == [0, 1, 2]


def test_matching_gets_as_many_dev_images_right_as_possible():
    """Cluster 0 has 3 of type 0 and 2 of type 1, cluster 1 has 3 of type 0.
    Giving cluster 0 type 0 gets 3 right; giving it type 1 (and cluster 1 type 0) gets 2 + 3 = 5 right."""
    y_dev = np.array([0, 0, 0, 1, 1, 0, 0, 0])
    dev_clusters = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    mapping = match_clusters_to_labels(y_dev, dev_clusters, n_classes=2)
    np.testing.assert_array_equal(mapping, [1, 0])


# ---------------------------------------------------------------- putting eval images in clusters

def test_an_eval_image_goes_to_the_closest_cluster_centre():
    X_dev = np.array([[0.0, 0.0], [2.0, 0.0], [10.0, 0.0], [12.0, 0.0]])
    dev_clusters = np.array([0, 0, 1, 1])        # centres at x = 1 and x = 11
    X_eval = np.array([[4.0, 0.0], [7.0, 0.0]])  # 4 is closer to 1, 7 is closer to 11
    np.testing.assert_array_equal(predict_nearest_centroid(X_dev, dev_clusters, X_eval, 2), [0, 1])


def test_an_empty_cluster_is_never_chosen():
    X_dev = np.array([[10.0], [11.0]])
    dev_clusters = np.array([0, 0])              # cluster 1 has no images, so it has no centre
    X_eval = np.array([[0.0], [10.5]])           # 0.0 is far from 10.5, but there is nothing else to choose
    np.testing.assert_array_equal(predict_nearest_centroid(X_dev, dev_clusters, X_eval, 2), [0, 0])


@pytest.mark.parametrize("method", CLUSTERING_METHODS)
def test_each_eval_image_is_predicted_on_its_own(method, clear_groups):
    """An eval image's prediction must not depend on the other eval images,
    otherwise information would leak between the eval images."""
    X_dev, y_dev, X_eval, _ = clear_groups
    batch, _ = cluster_and_predict(method, X_dev, y_dev, X_eval, n_classes=3)
    for i in range(len(X_eval)):
        alone, _ = cluster_and_predict(method, X_dev, y_dev, X_eval[i:i + 1], n_classes=3)
        assert alone[0] == batch[i], f"Eval image {i} is predicted differently alone than in a batch"


@pytest.mark.parametrize("method", CLUSTERING_METHODS)
def test_more_eval_images_do_not_change_the_predictions(method, clear_groups):
    """The clusters are learnt from dev only. Adding 20 strange eval images far away must not change
    the predictions for the others; it would if eval were used to fit the clusters."""
    X_dev, y_dev, X_eval, _ = clear_groups
    before, _ = cluster_and_predict(method, X_dev, y_dev, X_eval, n_classes=3)
    far_away = np.full((20, 2), 100.0)
    after, _ = cluster_and_predict(method, X_dev, y_dev, np.vstack([X_eval, far_away]), n_classes=3)
    np.testing.assert_array_equal(after[:len(X_eval)], before)


# ---------------------------------------------------------------- the whole step

@pytest.mark.parametrize("method", CLUSTERING_METHODS)
def test_clear_groups_are_found_and_named_correctly(method, clear_groups):
    """If the defect types form clear groups, clustering plus matching must get every eval image right."""
    X_dev, y_dev, X_eval, y_eval = clear_groups
    y_pred, dev_clusters = cluster_and_predict(method, X_dev, y_dev, X_eval, n_classes=3)
    np.testing.assert_array_equal(y_pred, y_eval)
    assert len(dev_clusters) == len(X_dev)


@pytest.mark.parametrize("method", CLUSTERING_METHODS)
def test_clustering_gives_the_same_result_every_time(method):
    """Data without any groups, where a different random start would give different clusters.
    The fixed seed must still make every run identical (reproducibility)."""
    X_dev = np.random.default_rng(1).random((60, 4))
    first, _ = cluster_dev(method, X_dev, 5)
    again, _ = cluster_dev(method, X_dev, 5)
    np.testing.assert_array_equal(first, again)
