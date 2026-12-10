"""What can the published LC50 data tell us? Plots grain size / texture vs sintering T,
fits a cubic grain-growth law and compares it to the synthetic simulator's assumptions."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sintering_bo.literature import load_literature
from sintering_bo.simulator import SinteringSimulator, R

OUT = pathlib.Path(__file__).resolve().parents[1] / "results"; OUT.mkdir(exist_ok=True)
df = load_literature()
conv = df[(df.consolidation == "conventional") & (df.hold_time_h == 2)]
T_ser = conv[conv["sample"] == "TLC50"].dropna(subset=["grain_size_um"])
U_ser = conv[conv["sample"] == "ULC50"].dropna(subset=["grain_size_um"])
sim = SinteringSimulator()

print(f"{len(df)} literature rows from {df.source.nunique()} papers; "
      f"{df.hold_time_h.dropna().nunique()} distinct hold times; "
      f"heating rates: {sorted(df.heating_rate_C_min.dropna().unique())}")
print("Hold times present (h):", sorted(df.hold_time_h.dropna().unique()))

def fit(series, name):
    """ln(G^3/t) = ln A - Q/(R T)   (cubic law, G0 neglected)."""
    T = series.temperature_C.values + 273.15
    y = np.log(series.grain_size_um.values ** 3 / 2.0)
    slope, icpt = np.polyfit(1 / T, y, 1)
    pred = slope / T + icpt
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    print(f"{name}: apparent Q = {-slope * R / 1000:.0f} kJ/mol (3 points, R^2={r2:.2f})")
    return slope, icpt

fit(T_ser, "Textured (TLC50)"); fit(U_ser, "Untextured (ULC50)")
print("\nSimulator vs literature grain size (um) at 2 h:")
for _, r in pd.concat([T_ser, U_ser]).iterrows():
    print(f"  {r['sample']} {r.temperature_C:.0f} C: literature {r.grain_size_um:.2f}  "
          f"simulator {float(sim.grain_size(r.temperature_C, 2.0)):.2f}")

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
Tg = np.linspace(1150, 1450, 100)
for s, c, lab in [(T_ser, "tab:red", "TLC50 (lab powder)"), (U_ser, "tab:blue", "ULC50 (commercial)")]:
    ax[0].errorbar(s.temperature_C, s.grain_size_um, yerr=s.grain_size_sd_um, fmt="o-", c=c, capsize=3, label=lab)
ax[0].plot(Tg, sim.grain_size(Tg, 2.0), "k--", label="synthetic simulator (2 h)")
ax[0].set_yscale("log"); ax[0].set_xlabel("Sintering temperature (°C), 2 h hold")
ax[0].set_ylabel("Grain size (µm)"); ax[0].set_title("Grain size vs T (Sanjuán 2024)"); ax[0].legend(fontsize=8)
lf = conv.dropna(subset=["lotgering_111"])
for s, c in [("TLC50", "tab:red"), ("ULC50", "tab:blue")]:
    d = lf[lf["sample"] == s]; ax[1].plot(d.temperature_C, d.lotgering_111, "o-", c=c, label=s)
ax[1].set_xlabel("Sintering temperature (°C), 2 h hold"); ax[1].set_ylabel("Lotgering factor (111)")
ax[1].set_title("Texture vs T"); ax[1].legend()
h = df[df.temperature_C == 1400].dropna(subset=["lotgering_111"])
lab = h.apply(lambda r: r["sample"], axis=1)
ax[2].bar(range(len(h)), h.lotgering_111, color=["tab:green" if c == "conventional" else "tab:orange" for c in h.consolidation])
ax[2].set_xticks(range(len(h))); ax[2].set_xticklabels(lab, rotation=45, ha="right", fontsize=8)
ax[2].set_ylabel("Lotgering factor (111)"); ax[2].set_title("Everything at 1400 °C: process route matters\n(green = conventional, orange = hot-press)")
fig.tight_layout(); fig.savefig(OUT / "5_literature_overview.png", dpi=200)
print("saved", OUT / "5_literature_overview.png")
