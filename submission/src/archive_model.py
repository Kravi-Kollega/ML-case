"""Estimators and shared data contract for the archive classification case."""

import numpy as np
from scipy.special import logsumexp, softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.mixture import GaussianMixture
from sklearn.utils.validation import check_array, check_is_fitted


FEATURES = [f"f{i}" for i in range(1, 13)]
CLASSES = np.array([f"K{i}" for i in range(1, 8)])


def geometry(X):
    squares = X**2
    observed = np.sum(np.isfinite(X), axis=1)
    sum_squares = np.nansum(squares, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        row_std = np.sqrt(np.maximum(sum_squares / observed - (np.nansum(X, axis=1) / observed) ** 2, 0))
    return np.column_stack([
        X,
        np.sqrt(sum_squares),
        row_std,
        X[:, 9] - X[:, 10],
        X[:, 9] + X[:, 10],
        X[:, 9] * X[:, 10],
        squares[:, 9] + squares[:, 10],
    ])


def pair_markers(X):
    return X[:, [9, 10]]


def warp_values(X, warp):
    if warp == "raw":
        return X
    if warp == "atanh":
        return np.arctanh(np.clip(X, -0.999999, 0.999999))
    if warp == "arcsin":
        return np.arcsin(np.clip(X, -1.0, 1.0))
    raise ValueError(f"Unknown warp: {warp}")


def missing_groups(X):
    patterns, inverse = np.unique(np.isfinite(X), axis=0, return_inverse=True)
    return [
        (X[rows][:, pattern], rows, np.flatnonzero(pattern), np.flatnonzero(~pattern))
        for i, pattern in enumerate(patterns)
        if (rows := np.flatnonzero(inverse == i)).size
    ]


def gaussian_terms(values, observed, mean, covariance):
    delta = values - mean[observed]
    if not observed.size:
        return np.zeros(len(values)), delta, np.empty((0, 0))
    block = covariance[np.ix_(observed, observed)]
    inverse = np.linalg.inv(block)
    log_det = np.linalg.slogdet(block)[1]
    whitened = delta @ inverse
    log_density = -0.5 * (
        len(observed) * np.log(2 * np.pi) + log_det + np.sum(delta * whitened, axis=1)
    )
    return log_density, whitened, inverse


class MarginalGaussianClassifier(ClassifierMixin, BaseEstimator):
    """Regularized class-conditional Gaussian mixture with observed-data EM."""

    def __init__(
        self, n_components=1, warp="raw", reg=0.005, shrinkage=0.0, max_iter=25,
        tol=1e-4, random_state=42,
    ):
        self.n_components = n_components
        self.warp = warp
        self.reg = reg
        self.shrinkage = shrinkage
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X, y):
        X = check_array(X, ensure_all_finite="allow-nan")
        self.n_features_in_ = X.shape[1]
        X = warp_values(X, self.warp)
        if np.isnan(X).all(axis=0).any():
            raise ValueError("A training feature is entirely missing")
        center = np.nanmean(X, axis=0)
        scale = np.nanstd(X, axis=0)
        self.center_ = center
        self.scale_ = np.where(scale > 1e-9, scale, 1.0)
        X = (X - self.center_) / self.scale_
        self.classes_, counts = np.unique(y, return_counts=True)
        self.log_priors_ = np.log(counts / len(y))
        self.components_ = [
            self._fit_class(X[y == label]) for label in self.classes_
        ]
        return self

    def _fit_class(self, X):
        n_rows, n_features = X.shape
        groups = missing_groups(X)
        counts = np.isfinite(X).sum(axis=0)
        initial_means = np.divide(np.nansum(X, axis=0), counts, out=np.zeros(n_features), where=counts > 0)
        initial = np.where(np.isnan(X), initial_means, X)
        eye = np.eye(n_features)
        if self.n_components == 1:
            weights = np.ones(1)
            means = initial.mean(axis=0, keepdims=True)
            covariances = np.cov(initial.T, ddof=0).reshape(1, n_features, n_features)
            covariances = covariances + self.reg * eye
        else:
            mixture = GaussianMixture(
                self.n_components, reg_covar=self.reg, max_iter=200,
                random_state=self.random_state,
            ).fit(initial)
            weights, means, covariances = mixture.weights_, mixture.means_, mixture.covariances_
        previous = -np.inf
        for _ in range(self.max_iter):
            mass = np.zeros(self.n_components)
            first = np.zeros_like(means)
            second = np.zeros_like(covariances)
            likelihood = 0.0
            for values, _, observed, missing in groups:
                scores = np.empty((len(values), self.n_components))
                completed = []
                uncertainties = []
                for k, (mean, cov) in enumerate(zip(means, covariances)):
                    scores[:, k], whitened, inverse = gaussian_terms(values, observed, mean, cov)
                    if not missing.size:
                        completed.append(values)
                        uncertainties.append(np.empty((0, 0)))
                        continue
                    cross = cov[np.ix_(observed, missing)]
                    estimate = np.tile(mean, (len(values), 1))
                    estimate[:, observed] = values
                    estimate[:, missing] += whitened @ cross
                    completed.append(estimate)
                    uncertainties.append(cov[np.ix_(missing, missing)] - cross.T @ inverse @ cross)
                joint = scores + np.log(weights)
                normalizer = logsumexp(joint, axis=1, keepdims=True)
                likelihood += normalizer.sum()
                responsibility = np.exp(joint - normalizer)
                for k, estimate in enumerate(completed):
                    weighted = responsibility[:, k, None] * estimate
                    group_mass = responsibility[:, k].sum()
                    mass[k] += group_mass
                    first[k] += weighted.sum(axis=0)
                    second[k] += weighted.T @ estimate
                    second[k][np.ix_(missing, missing)] += group_mass * uncertainties[k]
            mass = np.maximum(mass, 1e-10)
            weights = mass / mass.sum()
            means = first / mass[:, None]
            covariances = second / mass[:, None, None] - np.einsum("ki,kj->kij", means, means)
            covariances = (covariances + covariances.transpose(0, 2, 1)) / 2
            diagonal = np.diagonal(covariances, axis1=1, axis2=2)[:, :, None] * eye
            covariances = (1 - self.shrinkage) * covariances + self.shrinkage * diagonal
            covariances += self.reg * eye
            if abs(likelihood - previous) / n_rows < self.tol:
                break
            previous = likelihood
        return weights, means, covariances

    def predict_log_joint(self, X):
        check_is_fitted(self, "components_")
        X = check_array(X, ensure_all_finite="allow-nan")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}")
        X = (warp_values(X, self.warp) - self.center_) / self.scale_
        result = np.empty((len(X), len(self.classes_)))
        for values, rows, observed, _ in missing_groups(X):
            for c, (weights, means, covariances) in enumerate(self.components_):
                component_log_density = np.column_stack([
                    gaussian_terms(values, observed, mean, cov)[0]
                    for mean, cov in zip(means, covariances)
                ])
                result[rows, c] = logsumexp(component_log_density + np.log(weights), axis=1)
        return result + self.log_priors_

    def predict_proba(self, X):
        return softmax(self.predict_log_joint(X), axis=1)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
