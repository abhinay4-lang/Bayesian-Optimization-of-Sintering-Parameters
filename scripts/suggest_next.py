"""Stage 2/3: lab-in-the-loop. Read REAL experiments from CSV, suggest next runs.

CSV columns (see data/experiments_template.csv):
    temperature_C, hold_time_h, <target column>
Example:
    python scripts/suggest_next.py --csv data/lc50_experiments.csv \
        --target relative_density --batch 3
"""
import sys, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sintering_bo import BayesianOptimizer, plots

p = argparse.ArgumentParser()
p.add_argument("--csv", required=True)
p.add_argument("--target", default="relative_density", help="column to MAXIMISE")
p.add_argument("--minimize", action="store_true", help="minimise the target instead (e.g. porosity)")
p.add_argument("--T-range", nargs=2, type=float, default=[1200, 1600])
p.add_argument("--t-range", nargs=2, type=float, default=[1, 3])
p.add_argument("--acq", choices=["ei", "ucb"], default="ei")
p.add_argument("--batch", type=int, default=3)
p.add_argument("--plots", action="store_true", help="save uncertainty map to results/")
a = p.parse_args()

df = pd.read_csv(a.csv).dropna(subset=["temperature_C", "hold_time_h", a.target])
if len(df) < 3:
    sys.exit("Need at least 3 completed experiments (use a space-filling initial design first).")
X = df[["temperature_C", "hold_time_h"]].to_numpy(float)
y = df[a.target].to_numpy(float) * (-1 if a.minimize else 1)
bounds = np.array([a.T_range, a.t_range])

opt = BayesianOptimizer(bounds, acquisition=a.acq)
opt.tell(X, y)
batch = opt.ask_batch(a.batch)
mu, sd = opt.model.predict(batch)
sgn = -1 if a.minimize else 1
print(f"{len(df)} experiments loaded. Fitted kernel: {opt.model.kernel_}")
bx, by = opt.best
print(f"Best so far: T={bx[0]:.0f} C, t={bx[1]:.1f} h -> {a.target} = {sgn*by:.3f}\n")
print("Suggested next experiments:")
for i, (x, m, s) in enumerate(zip(batch, mu, sd), 1):
    print(f"  {i}. T = {x[0]:7.0f} C | hold = {x[1]:4.1f} h | predicted {a.target} = {sgn*m:.3f} ± {s:.3f}")
if a.plots:
    out = pathlib.Path(__file__).resolve().parents[1] / "results"; out.mkdir(exist_ok=True)
    plots.uncertainty_map(opt, bounds, out / "real_uncertainty.png", synthetic=False)
    print("Saved results/real_uncertainty.png")
