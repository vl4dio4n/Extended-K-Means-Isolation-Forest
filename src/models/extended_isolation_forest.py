import numpy as np

from pyod.models.base import BaseDetector
from sklearn.utils.validation import check_is_fitted
from sklearn.utils import check_array, check_random_state
from utils.cfactor import c_factor


class EIFNode(object):
    def __init__(self, X, n, p, e, left, right, node_type=""):
        self.e = e
        self.size = len(X)
        self.X = X
        self.n = n
        self.p = p
        self.left = left
        self.right = right
        self.ntype = node_type


class EIFTree(object):
    def __init__(self, X, e, l, exlevel=0, rng=None):
        self.exlevel = exlevel
        self.e = e
        self.X = X
        self.size = len(X)
        self.dim = self.X.shape[1]
        self.Q = np.arange(np.shape(X)[1], dtype="int")
        self.l = l
        self.p = None
        self.n = None
        self.exnodes = 0
        self.rng = rng if rng is not None else np.random.RandomState()
        self.root = self.make_tree(X, e, l)

    def make_tree(self, X, e, l):
        self.e = e
        if e >= l or len(X) <= 1:
            left = None
            right = None
            self.exnodes += 1
            return EIFNode(X, self.n, self.p, e, left, right, node_type="exNode")
        else:
            mins = X.min(axis=0)
            maxs = X.max(axis=0)
            idxs = self.rng.choice(
                range(self.dim), self.dim - self.exlevel - 1, replace=False
            )
            self.n = self.rng.normal(0, 1, self.dim)
            self.n[idxs] = 0
            self.p = self.rng.uniform(mins, maxs)
            w = (X - self.p).dot(self.n) < 0
            return EIFNode(
                X,
                self.n,
                self.p,
                e,
                left=self.make_tree(X[w], e + 1, l),
                right=self.make_tree(X[~w], e + 1, l),
                node_type="inNode",
            )


class PathFactor(object):
    def __init__(self, x, itree):
        self.path_list = []
        self.x = x
        self.e = 0
        self.path = self.find_path(itree.root)

    def find_path(self, T):
        if T.ntype == "exNode":
            if T.size <= 1:
                return self.e
            else:
                self.e = self.e + c_factor(T.size)
                return self.e
        else:
            p = T.p
            n = T.n
            self.e += 1
            if (self.x - p).dot(n) < 0:
                self.path_list.append("L")
                return self.find_path(T.left)
            else:
                self.path_list.append("R")
                return self.find_path(T.right)


class EIF(BaseDetector):
    def __init__(
        self,
        n_estimators=100,
        max_samples="auto",
        extension_level=0,
        contamination=0.1,
        random_state=None,
    ):
        super(EIF, self).__init__(contamination=contamination)
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.extension_level = extension_level
        self.random_state = random_state

    def fit(self, X, y=None):
        X = check_array(X)
        self._set_n_classes(y)
        self.rng_ = check_random_state(self.random_state)

        self.nobjs = len(X)

        if self.max_samples == "auto":
            self.sample = min(256, self.nobjs)
        elif isinstance(self.max_samples, float):
            self.sample = int(self.max_samples * self.nobjs)
        else:
            self.sample = self.max_samples

        dim = X.shape[1]
        if self.extension_level < 0:
            raise Exception(
                f"Extension level has to be an integer between 0 and {dim - 1}."
            )
        if self.extension_level > dim - 1:
            raise Exception(
                f"Your data has {dim} dimensions. Extension level can't be higher than {dim - 1}."
            )

        self.limit = int(np.ceil(np.log2(self.sample)))
        self.c = c_factor(self.sample)

        self.Trees = []
        for i in range(self.n_estimators):
            ix = self.rng_.choice(range(self.nobjs), self.sample, replace=False)
            X_p = X[ix]
            self.Trees.append(
                EIFTree(X_p, 0, self.limit, exlevel=self.extension_level, rng=self.rng_)
            )

        self.decision_scores_ = self.decision_function(X)
        self._process_decision_scores()
        return self

    def decision_function(self, X):
        check_is_fitted(self, ["Trees"])
        X = check_array(X)
        S = np.zeros(len(X))

        for i in range(len(X)):
            h_temp = 0
            for j in range(self.n_estimators):
                h_temp += PathFactor(X[i], self.Trees[j]).path * 1.0
            Eh = h_temp / self.n_estimators
            S[i] = 2.0 ** (-Eh / self.c)

        return S
