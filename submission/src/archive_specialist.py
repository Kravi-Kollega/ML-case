"""Pair refinement for classes K3 and K7."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.validation import check_is_fitted


class PairRefinedClassifier(ClassifierMixin, BaseEstimator):
    """Split the joint pair probability using a model trained on the pair."""

    def __init__(self, base, pair, pair_classes=(2, 6), merge=False, strength=1.0):
        self.base = base
        self.pair = pair
        self.pair_classes = pair_classes
        self.merge = merge
        self.strength = strength

    def fit(self, X, y):
        low, high = self.pair_classes
        self.classes_ = np.unique(y)
        pair_rows = np.isin(y, self.pair_classes)
        target = np.where(y == high, low, y) if self.merge else y
        self.base_ = clone(self.base).fit(X, target)
        self.pair_ = clone(self.pair).fit(X[pair_rows], y[pair_rows])
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "base_")
        base = self.base_.predict_proba(X)
        proba = np.zeros((len(X), len(self.classes_)))
        proba[:, np.searchsorted(self.classes_, self.base_.classes_)] = base
        columns = np.searchsorted(self.classes_, self.pair_.classes_)
        mass = proba[:, columns].sum(axis=1, keepdims=True)
        pair = self.pair_.predict_proba(X)
        proba[:, columns] = (1 - self.strength) * proba[:, columns] + self.strength * mass * pair
        return proba

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
