# Bayesian Optimization of Sintering Parameters for La₂Ce₂O₇ (LC50) Ceramics

Gaussian-Process-based Bayesian Optimization (BO) that recommends the **next sintering experiment**
(temperature, holding time) so that a target property is reached in as few experiments as possible.
Developed alongside my BTP on La₂Ce₂O₇ (nano vs. micron powder, permittivity/loss, texturing).

> **Data disclaimer.** Everything in `results/` was generated with a **synthetic, physically-motivated
> simulator** (`src/sintering_bo/simulator.py`) to prototype and benchmark the algorithm (Stage 1).
> These are **not** experimental LC50 results; all synthetic figures are watermarked.
> Real data enters via `scripts/suggest_next.py` (Stage 2/3).

## Why BO?
Each sintering run costs hours of furnace time plus characterization. BO builds a probabilistic surrogate of
property vs. process parameters and picks the next run by balancing **exploitation** (predicted good) and
**exploration** (high uncertainty).

## Method
| Step | Implementation |
|---|---|
| Initial design | Scrambled Sobol (space-filling) |
| Surrogate | GP regression, Matérn-5/2 ARD kernel + white noise (`scikit-learn`) |
| Acquisition | Expected Improvement (EI) or Upper Confidence Bound (UCB) |
| Batch suggestions | Constant-liar heuristic |
| Search space | T ∈ [1200, 1600] °C, hold ∈ [1, 3] h (furnace limit: max 3 h; editable) |
| Objective (synthetic) | Relative density (%) penalised when grain size > 2 µm (limit is an assumption) |

## Results on the synthetic benchmark (10 seeds, 25-experiment budget)
Synthetic optimum: **97.05 at 1420 °C, 3 h** (hold time sits at its upper limit; temperature is the interior trade-off between densification and grain growth).

| Strategy | Final best objective | Experiments to reach within 0.5 of optimum (median) |
|---|---|---|
| BO (EI) | 97.02 ± 0.04 | 8 |
| BO (UCB) | 97.01 ± 0.06 | 8 |
| Random search | 96.07 ± 0.65 | 20 (reached in only 3/10 runs) |

The simulator is calibrated to published grain-size data and anchored to published densities, but its **hold-time
dependence is an assumption** (no hold-time series exists in the literature), so only the algorithm's behaviour, not the optimum, carries over to real LC50.

Reproduce with `python scripts/run_demo.py` (about 40 s). Figures: `results/1_convergence.png`,
`2_uncertainty.png`, `3_response_surface.png`, `4_validation.png`.

![convergence](results/1_convergence.png)
![response surface](results/3_response_surface.png)

## Quick start
```bash
git clone https://github.com/<your-username>/lc50-bayesopt-sintering.git
cd lc50-bayesopt-sintering
pip install -r requirements.txt
python scripts/run_demo.py        # synthetic benchmark + figures
python -m pytest                  # tests
```


## Literature data (what is actually known about LC50 sintering)
`data/literature_lc50.csv` holds 18 hand-transcribed rows from 5 papers on La₂Ce₂O₇ (see `data/README.md` for
provenance and caveats). `python scripts/analyze_literature.py` regenerates `results/5_literature_overview.png`.

Key observations (they shape how the BO should be used):
1. **The literature is effectively 1-D.** Almost every pressureless series is at a fixed 2 h hold and 2.5–4 °C/min;
   only temperature was varied. Hold-time and heating-rate effects are **not** in these papers, so a (T, t) model cannot
   be trained from them. Those runs have to come from your furnace (hold time 1–3 h).
2. **Texture rises with T** for lab-synthesised powder (LF 0.54 → 0.74 → 0.95 at 1200/1300/1400 °C, 2 h) and stays 0 for commercial powder (Sanjuán 2024).
3. **Powder/route dominates**: lab co-precipitated powder reaches >98 % at 1400–1450 °C, commercial powder needed 1550 °C (Lakshya 2023), and a hydrothermal nanopowder only 66 % at 1500 °C/5 h (Wang 2012). Treat powder route as a context variable; do not pool it into one GP.
4. **Non-temperature factors move texture more than temperature**: at 1400 °C, alkali addition mode and crushing changed LF from 0.85 to 0.40 (Lakshya 2022), and hot-pressing at 1200–1400 °C gave LF 0.33–0.49 with cracking (Jha 2023).
5. **Simulator calibration**: a cubic grain-growth law fitted to Sanjuán's 2 h grain sizes gives Q ≈ 638 kJ/mol; the simulator now uses it and reproduces 1200/1300/1400 °C grain size to within ~25 % (0.19/0.56/1.47 µm vs 0.15–0.20/0.62–0.67/1.19–1.55 µm). Only three points per series back this fit.
6. **Data quality flags**: Sanjuán 2024 quotes ~90 % density for 1300/1400 °C pellets in one section and "fully dense" in another; Lakshya papers give only ">98 %". Densities are therefore stored with a `density_flag`.

## Using it with real LC50 experiments (lab-in-the-loop)
1. Fill `data/experiments_template.csv` (copy to `data/lc50_experiments.csv`) with ≥3 completed runs
   (`temperature_C, hold_time_h, relative_density, grain_size_um`). Start with a Sobol/LHS design.
2. Get the next recommended runs:
   ```bash
   python scripts/suggest_next.py --csv data/lc50_experiments.csv --target relative_density --batch 3 --plots
   ```
   Use `--minimize` for quantities like porosity; `--T-range`/`--t-range` to set your furnace limits.
3. Run those sinterings, append results to the CSV, repeat.
4. Compare predicted vs. observed (XRD phase purity, SEM/ImageJ grain size, Archimedes density).

## Roadmap
- [x] Stage 1: GP + BO prototype, benchmark vs. random search, tests
- [x] Stage 2a: literature dataset + analysis (hold time/heating rate not covered by papers)
- [ ] Stage 2b: run a first space-filling set of your own (T × hold time) and feed `suggest_next.py`
- [x] Simulator recalibrated to literature grain growth; hold time capped at 3 h
- [ ] Multi-objective BO (density vs. grain size, thermal conductivity) with BoTorch / Ax (qNEHVI)
- [ ] Stage 3: Experimental validation: does BO reduce the number of sintering runs needed?

## Limitations
- The simulator encodes assumptions (cubic grain growth, sigmoidal densification), so benchmark
  numbers show the algorithm works, not that these are LC50's true response.
- Two input dimensions only; a GP is a good fit for small data, but revisit kernel choice as inputs grow.
- Batch suggestions with very few data points may cluster near the bounds; collect a space-filling start first.

## Repository layout
```
src/sintering_bo/   literature.py · simulator.py · surrogate.py · optimizer.py · benchmark.py · plots.py
scripts/            run_demo.py · suggest_next.py · analyze_literature.py
data/               experiments_template.csv · literature_lc50.csv · README.md (provenance)
results/            generated figures (synthetic)
tests/              pytest suite
```

## Author
Abhinay Maurya, IIT. MIT licensed.
