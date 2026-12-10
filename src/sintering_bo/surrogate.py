"""Gaussian Process surrogate (Matern-5/2 + white noise, ARD length scales)."""
from __future__ import annotations
import numpy as np
import warnings
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.exceptions import ConvergenceWarning


class GPSurrogate:
    def __init__(self, bounds, n_restarts: int = 5, seed: int = 0):
        self.bounds = np.asarray(bounds, float)
        self.lo, self.hi = self.bounds[:, 0], self.bounds[:, 1]
        d = len(self.bounds)
        kernel = (ConstantKernel(1.0, (1e-2, 1e2))
                  * Matern(length_scale=np.ones(d) * 0.5, length_scale_bounds=(5e-2, 5.0), nu=2.5)
                  + WhiteKernel(1e-2, (1e-6, 1.0)))
        self.gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                           n_restarts_optimizer=n_restarts,
                                           random_state=seed)

    def scale(self, X):
        return (np.atleast_2d(X) - self.lo) / (self.hi - self.lo)

    def fit(self, X, y):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.gp.fit(self.scale(X), np.asarray(y, float))
        return self

    def predict(self, X):
        mu, sd = self.gp.predict(self.scale(X), return_std=True)
        return mu, sd

    @property
    def kernel_(self):
        return self.gp.kernel_
