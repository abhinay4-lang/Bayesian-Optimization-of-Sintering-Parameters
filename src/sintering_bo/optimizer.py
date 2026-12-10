"""Bayesian optimization loop: GP surrogate + EI / UCB acquisition (maximisation)."""
from __future__ import annotations
import warnings
import numpy as np
from scipy.stats import norm, qmc
from .surrogate import GPSurrogate


def expected_improvement(mu, sigma, best, xi: float = 0.01):
    sigma = np.maximum(sigma, 1e-12)
    imp = mu - best - xi
    z = imp / sigma
    return imp * norm.cdf(z) + sigma * norm.pdf(z)


def upper_confidence_bound(mu, sigma, kappa: float = 2.0):
    return mu + kappa * sigma


class BayesianOptimizer:
    """Ask/tell Bayesian optimizer.

    Typical use (lab-in-the-loop):
        opt = BayesianOptimizer(bounds)
        opt.tell(X_done, y_done)
        x_next = opt.ask()          # run this experiment, then tell() the result
    """

    def __init__(self, bounds, acquisition: str = "ei", n_init: int = 5,
                 xi: float = 0.01, kappa: float = 2.0, seed: int = 0,
                 n_candidates: int = 4096):
        assert acquisition in {"ei", "ucb"}
        self.bounds = np.asarray(bounds, float)
        self.acq, self.n_init, self.xi, self.kappa = acquisition, n_init, xi, kappa
        self.seed, self.n_cand = seed, n_candidates
        self.rng = np.random.default_rng(seed)
        self.X: list = []
        self.y: list = []
        self.model = GPSurrogate(self.bounds, seed=seed)

    # -- helpers --
    def _unscale(self, U):
        return self.bounds[:, 0] + U * (self.bounds[:, 1] - self.bounds[:, 0])

    def initial_design(self, n: int | None = None):
        """Space-filling (Sobol) initial experiments."""
        n = n or self.n_init
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            u = qmc.Sobol(d=len(self.bounds), scramble=True, seed=self.seed).random(n)
        return self._unscale(u)

    def tell(self, X, y):
        X = np.atleast_2d(X)
        for xi_, yi in zip(X, np.atleast_1d(y)):
            self.X.append(np.asarray(xi_, float))
            self.y.append(float(yi))

    def acquisition_values(self, Xc):
        mu, sd = self.model.predict(Xc)
        if self.acq == "ei":
            return expected_improvement(mu, sd, max(self.y), self.xi)
        return upper_confidence_bound(mu, sd, self.kappa)

    def ask(self):
        if len(self.X) < 2:
            return self.initial_design(1)[0]
        self.model.fit(np.array(self.X), np.array(self.y))
        cand = self._unscale(qmc.Sobol(d=len(self.bounds), scramble=True,
                                       seed=int(self.rng.integers(1 << 31))).random_base2(12))
        # local candidates around the incumbent for fine resolution
        inc = np.array(self.X)[int(np.argmax(self.y))]
        span = self.bounds[:, 1] - self.bounds[:, 0]
        local = np.clip(inc + self.rng.normal(0, 0.05, (512, len(inc))) * span,
                        self.bounds[:, 0], self.bounds[:, 1])
        cand = np.vstack([cand, local])
        return cand[int(np.argmax(self.acquisition_values(cand)))]

    def ask_batch(self, q: int = 3):
        """Batch suggestions via the 'constant liar' (kriging-believer) heuristic."""
        X0, y0 = list(self.X), list(self.y)
        out = []
        for _ in range(q):
            x = self.ask()
            out.append(x)
            mu, _ = self.model.predict(x)
            self.tell(x, mu)
        self.X, self.y = X0, y0
        return np.array(out)

    @property
    def best(self):
        i = int(np.argmax(self.y))
        return self.X[i], self.y[i]
