"""Stage 1 prototype: benchmark BO vs random search on the SYNTHETIC simulator
and produce all four project figures into results/."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from sintering_bo.benchmark import run_strategy, global_optimum
from sintering_bo.simulator import SinteringSimulator
from sintering_bo import plots

OUT = pathlib.Path(__file__).resolve().parents[1] / "results"; OUT.mkdir(exist_ok=True)
SEEDS, BUDGET = 10, 25

sim0 = SinteringSimulator()
opt_val, opt_x = global_optimum(sim0)
print(f"Global optimum (synthetic): {opt_val:.2f} at T={opt_x[0]:.0f} C, t={opt_x[1]:.1f} h")

curves, last = {}, {}
for name, key in [("BO (EI)", "ei"), ("BO (UCB)", "ucb"), ("Random search", "random")]:
    cs = []
    for s in range(SEEDS):
        c, opt, X, sim = run_strategy(key, s, BUDGET)
        cs.append(c)
        if s == 0: last[key] = (opt, sim)
    curves[name] = cs
    arr = np.array(cs)
    hit = [(np.argmax(c >= opt_val - 0.5) + 1) if (c >= opt_val - 0.5).any() else np.nan for c in arr]
    print(f"{name:14s} final best = {arr[:, -1].mean():.2f} ± {arr[:, -1].std():.2f}"
          f" | experiments to reach within 0.5 of optimum: median {np.nanmedian(hit):.0f}"
          f" ({int(np.isnan(hit).sum())}/{SEEDS} runs never reached)")

plots.convergence(curves, opt_val, OUT / "1_convergence.png")
opt, sim = last["ei"]
plots.uncertainty_map(opt, sim.bounds, OUT / "2_uncertainty.png")
plots.response_surface(opt, sim, OUT / "3_response_surface.png")

# 4. Model validation on held-out synthetic experiments
rng = np.random.default_rng(123)
Xt = sim.bounds[:, 0] + rng.random((30, 2)) * (sim.bounds[:, 1] - sim.bounds[:, 0])
yt = np.array([sim(x) for x in Xt])
mu, sd = opt.model.predict(Xt)
plots.parity(yt, mu, sd, OUT / "4_validation.png")
bx, by = opt.best
print(f"BO(EI) seed0 recommended: T={bx[0]:.0f} C, t={bx[1]:.1f} h (observed objective {by:.2f})")
print("Figures saved to", OUT)
