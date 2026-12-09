"""A latent-class Gaussian mixture with an explicit observation model for labels."""

import numpy as np
from scipy.special import logsumexp
from sklearn.utils.validation import check_array

from .archive_model import MarginalGaussianClassifier, gaussian_terms, missing_groups, warp_values


class RobustMarginalGaussian(MarginalGaussianClassifier):
    """Estimate latent distributions jointly, allowing an observed label to be noisy."""

    def __init__(
        self, n_components=1, warp="atanh", noise=0.15, reg=0.012, shrinkage=0.02,
        max_iter=25, tol=1e-4, pair_pooling=0.0, transition_prior=None,
    ):
        super().__init__(n_components=n_components, warp=warp, reg=reg, shrinkage=shrinkage,
                         max_iter=max_iter, tol=tol)
        self.noise = noise
        self.pair_pooling = pair_pooling
        self.transition_prior = transition_prior

    def fit(self, X, y):
        if not 0 < self.noise < 1 or self.max_iter < 1:
            raise ValueError("noise must be between 0 and 1 and max_iter must be positive")
        if not 0 <= self.pair_pooling <= 1:
            raise ValueError("pair_pooling must be between 0 and 1")
        if self.transition_prior is not None and self.transition_prior <= 0:
            raise ValueError("transition_prior must be positive when learning the transition")
        super().fit(X, y)
        X = (warp_values(check_array(X, ensure_all_finite="allow-nan"), self.warp) - self.center_) / self.scale_
        n_rows, n_features = X.shape
        n_classes = len(self.classes_)
        n_total = n_classes * self.n_components
        class_index = np.repeat(np.arange(n_classes), self.n_components)
        labels = np.searchsorted(self.classes_, y)
        observation = np.full((n_classes, n_classes), self.noise / n_classes)
        observation += np.eye(n_classes) * (1 - self.noise)
        observation_anchor = None
        if self.transition_prior is not None:
            observation_anchor = observation * self.transition_prior
            observed_labels = np.eye(n_classes)[labels]
        log_observation = np.log(observation[labels][:, class_index])
        use_pooling = self.pair_pooling and np.isin([2, 6], self.classes_).all()
        if use_pooling:
            pair = np.isin(self.classes_[class_index], [2, 6])
        weights = np.concatenate([w * np.exp(lp) for (w, _, _), lp in zip(self.components_, self.log_priors_)])
        means = np.concatenate([m for _, m, _ in self.components_])
        covariances = np.concatenate([cov for _, _, cov in self.components_])
        identity = np.eye(n_features)
        grouped = missing_groups(X)
        previous = -np.inf
        for _ in range(self.max_iter):
            mass = np.zeros(n_total)
            first = np.zeros_like(means)
            second = np.zeros_like(covariances)
            if observation_anchor is not None:
                observation_counts = np.zeros((n_classes, n_total))
            likelihood = 0.0
            for values, rows, observed, missing in grouped:
                scores = np.empty((len(rows), n_total))
                completed = []
                uncertainties = []
                for k, (mean, cov) in enumerate(zip(means, covariances)):
                    scores[:, k], whitened, inverse = gaussian_terms(values, observed, mean, cov)
                    estimate = np.tile(mean, (len(values), 1)) if missing.size else values
                    if missing.size:
                        cross = cov[np.ix_(observed, missing)]
                        estimate[:, observed] = values
                        estimate[:, missing] += whitened @ cross
                        uncertainties.append(cov[np.ix_(missing, missing)] - cross.T @ inverse @ cross)
                    completed.append(estimate)
                joint = scores + np.log(weights) + log_observation[rows]
                normalizer = logsumexp(joint, axis=1, keepdims=True)
                responsibility = np.exp(joint - normalizer)
                if observation_anchor is not None:
                    observation_counts += observed_labels[rows].T @ responsibility
                likelihood += normalizer.sum()
                for k, estimate in enumerate(completed):
                    weighted = responsibility[:, k, None] * estimate
                    group_mass = responsibility[:, k].sum()
                    mass[k] += group_mass
                    first[k] += weighted.sum(axis=0)
                    second[k] += weighted.T @ estimate
                    if missing.size:
                        second[k][np.ix_(missing, missing)] += group_mass * uncertainties[k]
            mass = np.maximum(mass, 1e-10)
            class_mass = mass.reshape(n_classes, self.n_components).sum(axis=1)
            priors = (class_mass + 1) / (mass.sum() + n_classes)
            weights = (mass / class_mass[class_index]) * priors[class_index]
            means = first / mass[:, None]
            covariances = second / mass[:, None, None] - np.einsum("ki,kj->kij", means, means)
            covariances = (covariances + covariances.transpose(0, 2, 1)) / 2
            if use_pooling:
                common = np.average(covariances[pair], weights=mass[pair], axis=0)
                covariances[pair] = (1 - self.pair_pooling) * covariances[pair] + self.pair_pooling * common
            diagonal = np.diagonal(covariances, axis1=1, axis2=2)[:, :, None] * identity
            covariances = (1 - self.shrinkage) * covariances + self.shrinkage * diagonal
            covariances += self.reg * identity
            if observation_anchor is not None:
                observation = observation_anchor + observation_counts.reshape(n_classes, n_classes, -1).sum(axis=2)
                observation /= observation.sum(axis=0, keepdims=True)
                log_observation = np.log(observation[labels][:, class_index])
            if abs(likelihood - previous) / n_rows < self.tol:
                break
            previous = likelihood
        self.log_priors_ = np.log(priors)
        self.observation_ = observation
        self.components_ = [
            (weights[class_index == c] / priors[c], means[class_index == c], covariances[class_index == c])
            for c in range(n_classes)
        ]
        return self

    def predict_observed_proba(self, X):
        """Return probabilities of recorded labels under the learned observation model."""
        return self.predict_proba(X) @ self.observation_.T
