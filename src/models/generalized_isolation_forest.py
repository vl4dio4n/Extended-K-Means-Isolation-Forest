import numpy as np

from pyod.models.base import BaseDetector
from sklearn.utils.validation import check_is_fitted
from sklearn.utils import check_array, check_random_state
from utils.cfactor import c_factor


class GIFNode:
    def __init__(self, size):
        self.size = size
        self.left = None
        self.right = None
        self.normal = None
        self.threshold = None
        self.is_leaf = True


class GIFTree:
    def __init__(self, max_depth, random_state):
        self.max_depth = max_depth
        self.rng = random_state
        self.root = None

    def fit(self, X):
        self.root = self._build_tree(X, current_depth=0)
        return self

    def _build_tree(self, X, current_depth):
        n_samples, n_features = X.shape

        if current_depth >= self.max_depth or n_samples <= 1:
            return GIFNode(size=n_samples)

        w = self.rng.normal(0, 1, size=n_features)
        w_norm = np.linalg.norm(w)
        if w_norm == 0:
            return GIFNode(size=n_samples)
        w = w / w_norm

        projections = np.dot(X, w)

        p_min = projections.min()
        p_max = projections.max()

        if p_min == p_max:
            return GIFNode(size=n_samples)

        p = self.rng.uniform(p_min, p_max)

        left_mask = projections <= p
        X_left = X[left_mask]
        X_right = X[~left_mask]

        node = GIFNode(size=n_samples)
        node.is_leaf = False
        node.normal = w
        node.threshold = p

        node.left = self._build_tree(X_left, current_depth + 1)
        node.right = self._build_tree(X_right, current_depth + 1)

        return node

    def path_length(self, x):
        return self._path_length_recursive(x, self.root, current_depth=0)

    def _path_length_recursive(self, x, node, current_depth):
        if node.is_leaf:
            return current_depth + c_factor(node.size)

        if np.dot(x, node.normal) <= node.threshold:
            return self._path_length_recursive(x, node.left, current_depth + 1)
        return self._path_length_recursive(x, node.right, current_depth + 1)


class GIF(BaseDetector):
    def __init__(
        self, n_estimators=100, max_samples="auto", contamination=0.1, random_state=None
    ):
        super(GIF, self).__init__(contamination=contamination)
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state

    def fit(self, X, y=None):
        X = check_array(X)
        self._set_n_classes(y)
        self.rng_ = check_random_state(self.random_state)

        n_samples, _ = X.shape

        if self.max_samples == "auto":
            self._max_samples = min(256, n_samples)
        elif isinstance(self.max_samples, float):
            self._max_samples = int(self.max_samples * n_samples)
        else:
            self._max_samples = self.max_samples

        self.max_depth_ = int(np.ceil(np.log2(self._max_samples)))

        self.trees_ = []
        for _ in range(self.n_estimators):
            indices = self.rng_.choice(n_samples, self._max_samples, replace=False)
            X_sub = X[indices]

            tree = GIFTree(self.max_depth_, self.rng_)
            tree.fit(X_sub)
            self.trees_.append(tree)

        self.decision_scores_ = self.decision_function(X)

        self._process_decision_scores()

        return self

    def decision_function(self, X):
        check_is_fitted(self, ["trees_"])
        X = check_array(X)

        n_samples = X.shape[0]
        avg_path_lengths = np.zeros(n_samples)

        for tree in self.trees_:
            for i in range(n_samples):
                avg_path_lengths[i] += tree.path_length(X[i])

        avg_path_lengths /= self.n_estimators

        c_norm = c_factor(self._max_samples)
        if c_norm == 0:
            scores = np.ones(n_samples)
        else:
            scores = 2 ** (-avg_path_lengths / c_norm)

        return scores
