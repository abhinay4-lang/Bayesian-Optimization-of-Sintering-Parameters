"""Benchmark: BO (EI / UCB) vs random search on the synthetic simulator."""
from __future__ import annotations
import numpy as np
from .simulator import SinteringSimulator
from .optimizer import BayesianOptimizer


def global_optimum(sim: SinteringSimulator, n: int = 400):
    T = np.linspace(*sim.bounds[0], n)
    t = np.linspace(*sim.bounds[1], n)
    TT, tt = np.meshgrid(T, t)
    Z = sim.true_objective(TT, tt)
    i = np.unravel_index(np.argmax(Z), Z.shape)
    return float(Z[i]), (float(TT[i]), float(tt[i]))


def run_strategy(strategy: str, seed: int, budget: int = 25, n_init: int = 5):
    """Returns (best-so-far TRUE objective curve, optimizer or None, evaluated X)."""
    sim = SinteringSimulator(seed=seed)
    rng = np.random.default_rng(seed + 1000)
    X, y = [], []
    opt = None
    if strategy == "random":
        for _ in range(budget):
            x = sim.bounds[:, 0] + rng.random(2) * (sim.bounds[:, 1] - sim.bounds[:, 0])
            X.append(x); y.append(sim(x))
    else:
        opt = BayesianOptimizer(sim.bounds, acquisition=strategy, n_init=n_init, seed=seed)
        for x in opt.initial_design():
            opt.tell(x, sim(x))
        while len(opt.X) < budget:
            x = opt.ask()
            opt.tell(x, sim(x))
        X, y = opt.X, opt.y
    X = np.array(X)
    true_vals = sim.true_objective(X[:, 0], X[:, 1])
    return np.maximum.accumulate(true_vals), opt, X, sim
