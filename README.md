# MyoManus: Physics-Informed Post-Stroke Hand Digital Twin

A trait–state-decoupled, strictly causal digital twin for post-stroke hand surface EMG. It separates stationary inter-subject traits from transient motor state, decodes finger kinematics without lookahead, and audits a fatigue–slacking-aware assist-as-needed controller on an in-silico soft pneumatic exoglove.

Developed for submission to *Biomedical Signal Processing and Control* (Elsevier).

## Why MyoManus?

1. **Separates trait from state before control**: On PhysioMio ($N = 48$, 238 sessions), spatial co-activation is identity-dominated ($C_{\rm B}$: 72.1% between-patient variance, $\text{ICC} = 0.732$). Its session-level correlation p-values treat repeated sessions as independent. On Figshare Lucchetti 2025 the extensor-to-flexor balance is higher in healthy subjects at subject level ($N = 10$ vs. $10$, discrimination AUC $= 0.940$, Holm $p = 0.00806$ across eight features).
2. **Decodes kinematics with a causal front-end**: The T4 rerun fits on repetitions 1–2, selects the learning rate on repetition 2, and calibrates the 90% interval on repetition 3. Held-out RMSE is 4.79° overall and 4.80° in stroke. Stroke velocity correlation is not higher than Causal TCN (difference +0.005, p = 0.492). On the Colab virtual machine the end-to-end step is 5.33 ms.
3. **Audits assistance with separated controls**: FS-AAN and the speed-matched uncalibrated controller share each profile's extension duration and achieve near-parity in therapeutic index (68.26 vs. 68.31; both 0.056 N·m peak reflex torque and 0.349 peak fatigue, 8/10 profiles ≤ 0.36). Cycle-boundary micro-rests cut peak fatigue by 54.5% (0.349 vs. 0.768), sub-62 kPa personalized feedforward pressure improves extension smoothness (SPARC −2.42 vs. −2.65 across 10/10 profiles), and strict single-factor slacking adaptation eliminates elevated-floor slacking (0.0% vs. 27.4% from 115 kPa). Across the five plant regimes, FS-AAN crosses a safety ceiling in 10, 16, 24, 19, and 16 of 50 runs.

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
| `scripts/` | `run_benchmark_pipeline.py` dispatches the layers. `generate_figures.py` draws Fig. 2–10 and Fig. S1–S5. |
| `figures/` | Publication figures (600 dpi PNG, vector PDF, LZW TIFF). Fig. 2–10 and Fig. S1–S5 are redrawn from `results/`. The stored Fig. 1 files are kept; this repository does not contain the Fig. 1 drawing code. |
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
