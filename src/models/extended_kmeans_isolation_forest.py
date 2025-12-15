import numpy as np

from pyod.models.base import BaseDetector
from sklearn.cluster import KMeans
from sklearn.utils.validation import check_is_fitted
from sklearn.utils import check_array, check_random_state
from scipy.special import expit


class ExtendedKMeansIFNode:
    def __init__(self, size):
        self.size = size
        self.features = None
        self.projection_matrix = None
        self.centers = None
        self.radii = None
        self.children = []
        self.is_leaf = True


class ExtendedKMeansIFTree:
    def __init__(self, max_depth, extension_level, max_k, min_radius, random_state):
        self.max_depth = max_depth
        self.extension_level = extension_level
        self.max_k = max_k
        self.min_radius = min_radius
        self.rng = random_state
        self.root = None

    def fit(self, X):
        self.root = self._build_tree(X, current_depth=0)
        return self

    def _build_tree(self, X, current_depth):
        n_samples, n_features = X.shape

        if current_depth >= self.max_depth or n_samples <= 1:
            return ExtendedKMeansIFNode(size=n_samples)

        n_subspace_dims = min(n_features, 1 + self.extension_level)
        projection_matrix = self.rng.normal(0, 1, (n_features, n_subspace_dims))
        X_sub = np.dot(X, projection_matrix)

        n_distinct = len(np.unique(X_sub, axis=0))
        if n_distinct < 2:
            return ExtendedKMeansIFNode(size=n_distinct)

        best_k = 2
        best_centers = None
        best_labels = None

        max_possible_k = min(self.max_k, n_distinct)
        if max_possible_k < 2:
            return ExtendedKMeansIFNode(size=n_samples)

        prev_sse = None
        for k in range(2, max_possible_k + 1):
            kmeans = KMeans(n_clusters=k, n_init=3, random_state=self.rng)
            kmeans.fit(X_sub)
            sse = kmeans.inertia_

            if prev_sse is not None:
                if prev_sse == 0:
                    drop = 0
                else:
                    drop = (prev_sse - sse) / prev_sse
                if drop < 0.2:
                    break

            best_k = k
            best_centers = kmeans.cluster_centers_
            best_labels = kmeans.labels_
            prev_sse = sse

        radii = np.zeros(best_k)
        children_data = [[] for _ in range(best_k)]

        for idx, label in enumerate(best_labels):
            pt = X_sub[idx]
            center = best_centers[label]
            dist = np.linalg.norm(pt - center)
            radii[label] = max(radii[label], dist)
            children_data[label].append(X[idx])

        radii[radii < self.min_radius] = self.min_radius

        node = ExtendedKMeansIFNode(size=n_samples)
        node.is_leaf = False
        node.projection_matrix = projection_matrix
        node.centers = best_centers
        node.radii = radii

        for child_X in children_data:
            if len(child_X) == 0:
                node.children.append(ExtendedKMeansIFNode(0))
            else:
                node.children.append(
                    self._build_tree(np.array(child_X), current_depth + 1)
                )

        return node

    def get_score_contribution(self, x):
        return self._score_recursive(x, self.root)

    def _score_recursive(self, x, node):
        if node.is_leaf:
            return 0

        x_sub = np.dot(x, node.projection_matrix)

        dists = np.linalg.norm(node.centers - x_sub, axis=1)
        idx = np.argmin(dists)

        dist = dists[idx]
        radius = node.radii[idx]

        s = 1 - (dist / radius)
        return s + self._score_recursive(x, node.children[idx])

    def get_path_score(self, x):
        return max(0, self._score_recursive(x, self.root))


class ExtendedKMeansIF(BaseDetector):
    def __init__(
        self,
        n_estimators=100,
        max_samples="auto",
        extension_level=0,
        max_k=4,
        min_radius=0.1,
        contamination=0.1,
        random_state=None,
    ):
        super(ExtendedKMeansIF, self).__init__(contamination=contamination)
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.extension_level = extension_level
        self.max_k = max_k
        self.min_radius = min_radius
        self.random_state = random_state

    def fit(self, X, y=None):
        X = check_array(X)
        self._set_n_classes(y)
        self.rng_ = check_random_state(self.random_state)
        n_samples = X.shape[0]

        if self.max_samples == "auto":
            self.sample = min(256, n_samples)
        elif isinstance(self.max_samples, float):
            self.sample = int(self.max_samples * n_samples)
        else:
            self.sample = self.max_samples

        self.max_depth_ = int(np.ceil(np.log2(self.sample)))

        self.trees_ = []
        for _ in range(self.n_estimators):
            indices = self.rng_.choice(n_samples, self.sample, replace=False)
            tree = ExtendedKMeansIFTree(
                self.max_depth_,
                self.extension_level,
                self.max_k,
                self.min_radius,
                self.rng_,
            )
            tree.fit(X[indices])
            self.trees_.append(tree)

        self.decision_scores_ = self.decision_function(X)
        self._process_decision_scores()
        return self

    def decision_function(self, X):
        check_is_fitted(self, ["trees_"])
        X = check_array(X)
        n_samples = X.shape[0]
        total_scores = np.zeros(n_samples)

        for tree in self.trees_:
            for i in range(n_samples):
                total_scores[i] += tree.get_score_contribution(X[i])

        raw_scores = 1 - (total_scores / self.n_estimators)
        scores = expit(raw_scores - 1.0)
        return scores
