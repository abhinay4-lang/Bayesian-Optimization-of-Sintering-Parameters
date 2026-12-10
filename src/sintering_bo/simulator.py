"""SYNTHETIC sintering simulator -- NOT experimental data.

A physically-motivated toy model used only to prototype and benchmark the
optimizer (Stage 1). Never present its outputs as LC50 experimental findings.

Model (hold time limited to 1-3 h by the furnace schedule)
-----
* Grain growth (cubic law):  G^3 = G0^3 + A * t * exp(-Q / R T).
  Q and A are FITTED to the geometric mean of the textured/untextured 2 h grain sizes
  of Sanjuan et al. 2024 (1200/1300/1400 C: 0.17/0.65/1.36 um) -> Q ~ 638 kJ/mol.
* Relative density: sigmoid in T (centre 1190 C), saturating in hold time (tau = 1 h, an
  ASSUMPTION: no hold-time series exists in the literature), anchored to ~60 % at 1000 C
  and ~90-98 % at 1300-1400 C (Sanjuan 2024, Lakshya 2023). Small pore-entrapment penalty.
* Objective (maximise): density penalised for grain size above a limit (2 um, an
  assumption), mimicking "high density but controlled grain growth".
"""
from __future__ import annotations
import numpy as np

R = 8.314  # J/(mol K)


class SinteringSimulator:
    # search space: (temperature [C], hold time [h])
    bounds = np.array([[1200.0, 1600.0], [1.0, 3.0]])
    names = ["temperature_C", "hold_time_h"]

    def __init__(self, noise_sd: float = 0.3, seed: int | None = None,
                 g0_um: float = 0.05, Q: float = 6.384e5, A: float = 1.3547e20,
                 grain_limit_um: float = 2.0, grain_penalty: float = 1.5):
        self.noise_sd, self.g0, self.Q, self.A = noise_sd, g0_um, Q, A
        self.grain_limit, self.grain_penalty = grain_limit_um, grain_penalty
        self.rng = np.random.default_rng(seed)

    # ---- noise-free physics -------------------------------------------------
    def grain_size(self, T, t):
        T_K = np.asarray(T, float) + 273.15
        g3 = self.g0 ** 3 + self.A * np.asarray(t, float) * np.exp(-self.Q / (R * T_K))
        return g3 ** (1.0 / 3.0)

    def density(self, T, t):
        T, t = np.asarray(T, float), np.asarray(t, float)
        g = self.grain_size(T, t)
        sig = 1.0 / (1.0 + np.exp(-(T - 1190.0) / 60.0))
        d = 100.0 * (0.58 + 0.42 * sig * (1.0 - np.exp(-t / 1.0)))
        d -= 0.8 * np.maximum(0.0, g - 2.5)  # pore entrapment at coarse grains
        return np.minimum(d, 99.5)

    def true_objective(self, T, t):
        g = self.grain_size(T, t)
        return self.density(T, t) - self.grain_penalty * np.maximum(0.0, g - self.grain_limit)

    # ---- noisy "experiment" -------------------------------------------------
    def run(self, x):
        """Run one synthetic experiment. x = [T, t]. Returns dict of properties."""
        T, t = float(x[0]), float(x[1])
        d = float(self.density(T, t)) + self.rng.normal(0, self.noise_sd)
        g = float(self.grain_size(T, t)) * float(np.exp(self.rng.normal(0, 0.05)))
        score = d - self.grain_penalty * max(0.0, g - self.grain_limit)
        return {"temperature_C": T, "hold_time_h": t, "relative_density": d,
                "grain_size_um": g, "objective": score}

    def __call__(self, x):
        return self.run(x)["objective"]
