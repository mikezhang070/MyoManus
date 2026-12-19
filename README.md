# MyoManus: Grey-Box Hybrid Hand Digital Twin

A grey-box hybrid hand digital twin for post-stroke hand surface EMG. It evaluates clinical-to-identity feature selectivity, pairs a 7-parameter bounded convex ODE core with a causal TCN decoder (separate from a 4D physiological surrogate profile), and audits a fatigue–slacking-aware assist-as-needed controller (50 Hz control on a 100 Hz in-silico soft pneumatic exoglove plant).

Developed for submission to *Biomedical Signal Processing and Control* (Elsevier).

## Why MyoManus?

1. **Clinical-to-identity screening before control**: On PhysioMio ($N = 48$, 238 sessions), spatial co-activation is identity-dominated ($C_{\rm B}$: 72.1% between-patient variance, $\text{ICC} = 0.732$), whereas mean sEMG amplitude intensity ($\mathrm{RMS}_{\mathrm{mean}}$) yields a 9.06-fold higher clinical-to-identity utility ratio ($\mathrm{CIUR} = 4.01$ vs. $0.44$). On Figshare Lucchetti 2025 ($N = 10$ vs. $10$, subject level), the extensor-to-flexor ratio separates healthy controls from stroke paretic limbs (AUC $= 0.940$, Holm $p = 0.00806$ across eight features).
2. **Causal 25 Hz kinematic decoding**: The fixed temporal hold-out fits on repetitions 1–2 (selecting learning rate on repetition 2), calibrates the empirical 90% prediction interval on repetition 3, and tests on repetitions 4–5 (239 trials; one missing trial in HS06 Task 3 Rep 5). Held-out RMSE is 4.78° overall and 4.78° in stroke versus 4.71° / 4.68° for direct causal TCN (two-sided Holm $p = 0.898$), with pooled velocity gain ($r = 0.614$ vs. $0.598$, Holm $p = 0.0240$) driven by healthy controls rather than paretic limbs ($p = 0.846$). End-to-end single-frame CPU step time is 3.62 ms (0.03 ms ODE component microbenchmark).
3. **Audited assistance with separated controls**: MyoManus FS-AAN and the duration-matched comparator with fixed feedforward pressure and brake threshold (`FS-AAN (fixed Pff, vctrl)`) share each profile's extension duration and reach near-parity in composite score (68.29 vs. 68.35; both 0.056 N·m peak reflex torque and 0.350 / 0.349 peak fatigue). Cycle-boundary micro-rests cut peak fatigue by 54.5% (0.350 vs. 0.769 at 14 active cycles, lengthening sessions from 91.0 to 167.7 s), sub-62 kPa personalized feedforward pressure improves opening smoothness (SPARC −2.42 vs. −2.65 across 10/10 profiles), and strict single-factor load-share adaptation eliminates steady-state slacking (0.0% vs. 27.6% from a 115 kPa floor). Across the five plant regimes, MyoManus FS-AAN crosses a safety ceiling in 10, 16, 24, 21, and 16 of 50 runs.

## Quickstart

```bash
pip install -e .
```

```python
import numpy as np
import stroke_hand_twin as sht

activation = sht.buchanan_activation(np.linspace(0.0, 1.0, 25))
print(float(activation[-1]))
```

Public sEMG trials are downloaded on demand by `stroke_hand_twin.dataset_loader.download_figshare_lucchetti2025`. PhysioMio enters as the four aggregate tables in `data/physiomio/`.

## Repository Structure

| Path | Contents |
| --- | --- |
| `stroke_hand_twin/` | Installable package: Figshare loader, trait–state screening, 4D neuromechanical model, causal decoders, and the FS-AAN exoglove simulator. |
| `stroke_hand_twin/layers/` | Benchmark layers with the same stage outputs: `data`, `screening` (stage 1), `decoding` (stages 2a–2d), `control` (stage 3). |
| `notebooks/` | `Stroke_Hand_Digital_Twin_Colab.ipynb` — staged Google Colab runner for the Tesla T4 benchmark. |
| `results/` | Verified CSV/JSON outputs for Modules 1–3 and `BENCHMARK_RESULTS_REPORT.md`. |
| `scripts/` | `run_benchmark_pipeline.py` dispatches the layers. `generate_fig1.py` draws Fig. 1. `generate_figures.py` draws Figs. 2–10 and Figs. S1–S6. |
| `figures/` | Publication figures (600 dpi PNG, vector PDF, LZW TIFF). All figures (Fig. 1–10 and Figs. S1–S6) are reproducible from `scripts/` and `results/`. |
| `tests/` | `test_stroke_hand_twin.py` — causality, train-only scaling, and closed-loop invariants. |
| `data/physiomio/` | Public PhysioMio aggregate tables used as Module 1 input. |

## Reproducibility & Verification

```bash
pip install -e ".[dev]"
pytest tests/test_stroke_hand_twin.py -v
python scripts/run_benchmark_pipeline.py --stage stage3
python scripts/generate_figures.py
```

GPU stages `stage2a` through `stage2d` are intended for a Colab Tesla T4 runtime. Run the full sequence from `notebooks/Stroke_Hand_Digital_Twin_Colab.ipynb`, or with `scripts/run_benchmark_pipeline.py --stage`.

Figshare Lucchetti 2025 (collection `7720187`, CC BY 4.0) is downloaded and MD5-checked by the loader. No synthetic patient recordings and no private hospital records are used.
