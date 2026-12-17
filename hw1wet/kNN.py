"""k-Nearest Neighbors classifier for labels in {-1, +1} (HW1, Task C).

Fully vectorized: no Python-level loops, lists, map or lambda.
"""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, ClassifierMixin


class kNN(BaseEstimator, ClassifierMixin):
    def __init__(self, n_neighbors: int = 3):
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        # k-NN is a "lazy" learner: fitting only memorizes (copies) the training set.
        self.X_train_ = np.copy(np.asarray(X, dtype=float))
        self.y_train_ = np.copy(np.asarray(y)).ravel().astype(int)
        self.classes_ = np.array([-1, 1])  # labels are always -1 / +1
        return self

    def predict(self, X):
        # Note: You can use self.n_neighbors here
        X = np.asarray(X, dtype=float)
        k = min(self.n_neighbors, self.X_train_.shape[0])

        # (n_test, m) matrix of Euclidean distances to all training points
        distances = cdist(X, self.X_train_, metric="euclidean")

        # Indices of the k closest training points of every query (unordered among themselves);
        # argpartition runs in linear time, unlike a full O(m log m) argsort.
        neighbor_idx = np.argpartition(distances, kth=k - 1, axis=1)[:, :k]

        # Majority vote: labels are +-1, so the sign of their sum is the majority label.
        votes = self.y_train_[neighbor_idx].sum(axis=1)

        # A tie (possible only for even k) is broken by the label of the single nearest neighbor.
        nearest_label = self.y_train_[np.argmin(distances, axis=1)]
        predictions = np.where(votes > 0, 1, np.where(votes < 0, -1, nearest_label))
        return predictions
