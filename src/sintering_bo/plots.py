"""Publication-style figures. Synthetic-data figures are watermarked."""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SYN = "SYNTHETIC DATA - not experimental"


def _wm(ax):
    ax.text(0.99, 0.01, SYN, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7, color="gray", alpha=0.8)


def convergence(curves: dict, optimum: float, path):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name, C in curves.items():
        C = np.array(C); x = np.arange(1, C.shape[1] + 1)
        m, s = C.mean(0), C.std(0)
        ax.plot(x, m, label=name, lw=2); ax.fill_between(x, m - s, m + s, alpha=0.2)
    ax.axhline(optimum, ls="--", c="k", lw=1, label="global optimum")
    ax.set_xlabel("Number of experiments"); ax.set_ylabel("Best objective so far")
    ax.set_title("Optimization convergence (mean ± sd over seeds)")
    ax.legend(); ax.grid(alpha=0.3); _wm(ax); fig.tight_layout()
    fig.savefig(path, dpi=200); plt.close(fig)


def _grid(bounds, n=100):
    T = np.linspace(*bounds[0], n); t = np.linspace(*bounds[1], n)
    TT, tt = np.meshgrid(T, t)
    return TT, tt, np.column_stack([TT.ravel(), tt.ravel()])


def response_surface(opt, sim, path):
    TT, tt, G = _grid(sim.bounds)
    mu, _ = opt.model.predict(G)
    true = sim.true_objective(TT, tt)
    X = np.array(opt.X)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, Z, ttl in [(axs[0], true, "True objective (simulator)"),
                       (axs[1], mu.reshape(TT.shape), "GP posterior mean")]:
        cs = ax.contourf(TT, tt, Z, 20, cmap="viridis")
        ax.scatter(X[:, 0], X[:, 1], c="w", edgecolor="k", s=25, label="experiments")
        ax.set_xlabel("Sintering temperature (°C)"); ax.set_title(ttl)
        fig.colorbar(cs, ax=ax, label="objective"); _wm(ax)
    axs[0].set_ylabel("Holding time (h)"); axs[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def uncertainty_map(opt, bounds, path, synthetic=True):
    TT, tt, G = _grid(bounds)
    _, sd = opt.model.predict(G)
    X = np.array(opt.X)
    fig, ax = plt.subplots(figsize=(6, 4.3))
    cs = ax.contourf(TT, tt, sd.reshape(TT.shape), 20, cmap="magma")
    ax.scatter(X[:, 0], X[:, 1], c="w", edgecolor="k", s=25)
    fig.colorbar(cs, ax=ax, label="GP predictive std")
    ax.set_xlabel("Sintering temperature (°C)"); ax.set_ylabel("Holding time (h)")
    ax.set_title("Prediction uncertainty")
    if synthetic: _wm(ax)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def parity(y_true, mu, sd, path, label="objective", synthetic=True):
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    ax.errorbar(y_true, mu, yerr=2 * sd, fmt="o", ms=4, alpha=0.7, capsize=2)
    lim = [min(y_true.min(), mu.min()) - 1, max(y_true.max(), mu.max()) + 1]
    ax.plot(lim, lim, "k--", lw=1)
    rmse = float(np.sqrt(np.mean((y_true - mu) ** 2)))
    ax.set_title(f"Model validation (RMSE = {rmse:.2f})")
    ax.set_xlabel(f"Observed {label}"); ax.set_ylabel(f"Predicted {label} (±2σ)")
    if synthetic: _wm(ax)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
