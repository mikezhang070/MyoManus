# Verified Benchmark Results Report (Historical Archive — Pre-Major-Revision Snapshot)

> **ARCHIVED SNAPSHOT NOTICE**: This report reflects an earlier 13 Dec 2026 run snapshot (e.g., older RMSE 4.79° / TI 68.26 / legacy `L-CA` and `v_th` notation, and an obsolete reference to `protocols_simulator.py`, now `exoglove_control_sim.py`). For the authoritative current benchmark metrics, exact statistical tests, and revised figures, refer to the current CSV/JSON files in `results/`, `README.md`, and the submitted manuscript package.

> **Repository**: this local layered package. The earlier private GitHub tree `bspc-stroke-hand-digital-twin` was not updated by this run.  
> **Target Journal**: *Biomedical Signal Processing and Control* (Elsevier, 190 mm / 90 mm artwork standard)  
> **Data Provenance**: Public Datasets — **PhysioMio** ($N=48$ stroke, 238 sessions) + **Figshare Lucchetti 2025** (Collection `7720187`, $N=10$ bilateral stroke + $N=10$ healthy, 599 trials, MD5-verified 22/22).  
> **Methodological Guarantees**:
> 1. **Zero Pseudo-Replication in Module 1**: Figshare Healthy-vs-Stroke cohort discrimination and clinical correlations evaluated strictly at the **subject level ($N=10$ vs. $N=10$)** rather than pooling 599 repeated trials;
> 2. **100% Online Strictly Causal `sosfilt` Mainline (`Stage 2A–2C`)**: Unidirectional 4th-order IIR Butterworth (`sosfilt`, 20–450 / 6 Hz -> 25 Hz) is the primary pipeline across LORO, Ablation, and LOTO OOD (`Stage 2D` adds offline zero-phase `filtfilt` and pure-sEMG blind `w/o theta_0` sensitivities);
> 3. **Disjoint tuning and calibration**: The decoder selects the learning rate on repetition 2, fits the tested model on repetitions 1–2, and computes the 90% interval only on repetition 3. Section 3 is the 13 Dec 2026 Tesla T4 run of that split, with causal filtering of the finger angle;
> 4. **Within-Group Biomarker Validation**: Split-half `ICC(1,1)` reported **separately within Healthy ($N=10$) and Stroke ($N=10$)** alongside pooled $N=20$; discrete post-hoc `dominant_bottleneck` argmax labeling removed;
> 5. **Complete End-to-End CPU `batch=1` Latency**: `emg_sosfilt_ms + ode_step_ms + neural_b1_step_ms` measured on the Colab virtual machine (`x86_64`, 2 logical cores) against the 25 Hz (`40.0 ms`) budget;
> 6. **Closed-loop comparators**: `P3_SafeSpeed_AAN` keeps a fixed 3.2 s extension. `Abl2_MatchedSpeed` uses the same per-profile extension duration as FS-AAN. `Abl4` shares the velocity brake and removes only the slacking-triggered gain and floor updates. Section 4 is the 13 Dec 2026 run of that controller. Module 3 reports descriptive paired differences, not simulator p-values.

---

## 1. Module 1 — Dual-Cohort Trait–State sEMG Observability

- **PhysioMio ($N=48$ stroke, 238 sessions)**: `C_B` exhibits strong inter-subject trait dominance (`ICC = 0.732`, `72.1%` between-subject variance, $\rho = 0.121, p = 0.062$ ns), whereas dynamic amplitude state `rms_mean` tracks clinical motor status ($\rho = 0.532, \text{ICC} = 0.879, \text{CIUR} = 4.01$).
- **Figshare Cross-Cohort Replication ($N=10$ Healthy vs. $N=10$ Stroke, Subject-Level Test)**:

| Feature (`module1_figshare_cross_cohort.csv`) | Discrimination AUC | Favored group | Uncorrected $p$ | Holm $p$ (8 features) | Descriptive Trial AUC ($n=599$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ext_flex_ratio`** | **0.940** | healthy | **0.00101** | **0.00806** | 0.854 |
| **`top3_muscle_frac`** | **0.870** | healthy | **0.00580** | **0.0406** | 0.748 |
| `spatial_entropy` | 0.850 | stroke | 0.00911 | 0.0547 (ns) | 0.734 |
| `hand_peak_vel_dps` | 0.650 | healthy | 0.2730 | 1.000 | 0.571 |
| `wrist_rom_deg` | 0.560 | healthy | 0.6776 | 1.000 | 0.528 |
| `ext_rms_norm` | 0.550 | healthy | 0.7337 | 1.000 | 0.520 |
| `distal_prox_ratio` | 0.520 | stroke | 0.9097 | 1.000 | 0.502 |
| `hand_rom_deg` | 0.520 | healthy | 0.9097 | 1.000 | 0.508 |

> **Result**: At the strict independent subject level ($N=10$ vs. $10$), discrimination AUC is the larger of the two class orientations, and the favored group is stored separately. `ext_flex_ratio` is higher in healthy subjects (`AUC = 0.940`, uncorrected $p = 0.00101$, Holm $p = 0.00806$ across the eight features). `top3_muscle_frac` is also higher in healthy subjects (`AUC = 0.870`, Holm $p = 0.0406$). `spatial_entropy` is higher in stroke (`AUC = 0.850`, uncorrected $p = 0.00911$, Holm $p = 0.0547$) and is not significant after the eight-feature correction. `hand_peak_vel_dps` is not significant (`p = 0.273`). The displayed subject markers use subject means, the same aggregation as the test. PhysioMio correlation p-values treat 238 sessions as independent; they are not patient-clustered tests. The archived bootstrap interval for `dF` crosses zero. 12-channel spatial EMG LOTO subject-ID accuracy is `37.4%` against `5.0%` chance.

---

## 2. Hardening Audit A — 4D Surrogate Biomarker Within-Group Reliability & Validity ($N=20$)

Extracted strictly on training trials (`Reps 1–3`) in surrogate biomechanical units (`a.u.` derived from degrees and normalized torque inertia `I_eff = 0.035`). Split-half test–retest (`Reps 1–2` vs. `Reps 3–4`) evaluated both pooled and **strictly within each cohort (`N=10`)** (`module2_4d_construct_validity.csv`):

| 4D Surrogate Biomarker | Healthy `ICC(1,1)` ($N=10$) | Stroke `ICC(1,1)` ($N=10$) | Pooled `ICC(1,1)` ($N=20$) | Cliff's $\delta$ (H vs. S) | Mann–Whitney $p$ | Pooled L-CA $\rho_{20}$ ($p$) | Stroke-Only L-CA $\rho_{\rm S}$ ($p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`alpha_ext`** (Extensor Drive) | **0.916** | **0.887** | 0.962 | **-0.90** | **0.00077** | +0.627 (`0.0031`) | **-0.662** (`0.0372`) |
| **`beta_coact`** (Co-contraction) | **0.919** | **0.922** | 0.974 | **+0.94** | **0.00044** | -0.684 (`0.0009`) | +0.506 (`0.1356`) |
| **`gamma_spast`** (Velocity Catch) | **0.892** | **0.852** | 0.961 | **+1.00** | **0.00018** | -0.762 (`0.00009`) | +0.389 (`0.2662`) |
| **`K_pass`** (Passive Stiffness) | **0.973** | **0.941** | 0.960 | +0.44 | 0.1041 (ns) | -0.449 (`0.0470`) | -0.506 (`0.1356`) |

> **Honest Clinical Interpretation**: These ICCs and correlations were recomputed on the causal cache used for the 13 Dec 2026 decoder run. Within-group ICCs remain high (`0.852–0.973`). Between-cohort separation is very large for `alpha_ext`, `beta_coact`, and `gamma_spast` (`|delta| = 0.90–1.00`, $p \le 0.00077$). Pooled $N=20$ correlations with `L_CA` are anchored by the Healthy (`L_CA = 6`) versus Stroke (`L_CA = 3–5`) contrast. Within stroke alone ($N=10$, with tied L-CA grades), the asymptotic `alpha_ext` correlation is $\rho_{\rm S} = -0.662$ ($p = 0.037$). The exact permutation p-value is $0.0502$, and Holm correction across the four biomarkers gives $p = 0.201$. None of the four within-stroke correlations survives that correction, so they are exploratory. `L_CA` is a Chedoke–McMaster proximal arm scale, not MAS. Healthy `L_CA = 6` is a nominal code in this loader, not CMSA stage 7. Post-hoc discrete `dominant_bottleneck` argmax labels have been eliminated in favor of continuous z-score profiles (`Fig 6`).

---

## 3. Module 2 — Strictly Online Causal (`sosfilt`) Zero-Leakage Benchmarks (Tesla T4 GPU)

The T4 run on 13 Dec 2026 uses the corrected split: the tested model is fit on repetitions 1-2, the learning rate is chosen on repetition 2 from a model that did not see that repetition, and the 90% interval is calibrated only on repetition 3. Test repetitions 4-5 are scaled from repetitions 1-2. Causal runs filter the finger angle with a causal filter. Pooled Holm tests below are computed on subject means (N = 20), not on seeds.

### 3A. Online causal 7-model x 3-seed LORO (N = 20)

| Model | Overall RMSE (deg) | Stroke RMSE | Healthy RMSE | Velocity r | Q90 (deg) | 90% coverage | Holm p RMSE | Holm p velocity r |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure physics ODE | 10.83 +/- 2.40 | 10.94 | 10.71 | 0.268 | 16.84 | — | 1.1e-5 | 1.1e-5 |
| Causal ridge | 7.87 +/- 2.09 | 7.82 | 7.93 | 0.302 | 13.05 | 86.4% | 1.1e-5 | 1.1e-5 |
| Causal LSTM | 7.34 +/- 2.05 | 7.92 | 6.76 | 0.470 | 12.11 | 92.1% | 1.5e-5 | 1.1e-5 |
| Causal Transformer | 6.26 +/- 1.76 | 6.53 | 6.00 | 0.464 | 10.50 | 91.3% | 0.00050 | 1.1e-5 |
| Causal GRU | 5.61 +/- 1.91 | 6.02 | 5.21 | 0.550 | 9.52 | 92.2% | 0.00542 | 5.3e-5 |
| Causal TCN | 4.72 +/- 1.61 | 4.71 | 4.73 | 0.606 | 7.97 | 90.8% | 0.841 | 0.00639 |
| MyoManus | 4.79 +/- 1.59 | 4.80 | 4.77 | 0.628 | 8.17 | 88.3% | — | — |

Healthy subjects drive the velocity difference: MyoManus r = 0.674 versus Causal TCN r = 0.636 (difference +0.038, uncorrected p = 0.00391). Stroke subjects: r = 0.581 versus 0.576 (difference +0.005, p = 0.492). Stroke 90% coverage is lower for MyoManus (88.3% versus 92.0%, p = 0.00195). Stroke RMSE is not different (difference +0.089 deg, p = 0.922).

### 3B. Ablation (same split, N = 20)

| Variant | RMSE (deg) | Velocity r | Q90 (deg) | 90% coverage | Holm p velocity r | Stroke only Vel r (drop, p / Holm p) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full MyoManus | 4.79 +/- 1.59 | 0.628 | 8.17 | 88.3% | — | 0.5815 (ref) |
| Without physics ODE (Causal TCN) | 4.72 +/- 1.61 | 0.606 | 7.97 | 90.8% | 0.0192 | 0.5764 (6/10, 0.492 / 0.984) |
| Without velocity loss | 4.90 +/- 1.55 | 0.559 | 8.34 | 89.0% | 7.6e-6 | **0.5156** (**10/10**, **0.00195 / 0.00781**) |
| Without Buchanan activation | 4.79 +/- 1.62 | 0.624 | 8.14 | 88.2% | 0.405 | 0.5790 (7/10, 0.322 / 0.967) |
| Without physics features | 4.75 +/- 1.63 | 0.628 | 8.07 | 88.9% | 0.701 | 0.5807 (5/10, 1.000 / 1.000) |

Exploratory stroke-only ablation confirms that removing velocity supervision consistently degrades stroke velocity tracking (`0.5815 -> 0.5156`, `10/10` stroke participants, two-sided Wilcoxon `p = 0.00195`, 4-ablation Holm `p = 0.00781`), whereas removing the physics ODE residual alone (`0.5764`, `6/10`, `p = 0.492`) does not significantly alter stroke velocity correlation.

### 3C. Stroke leave-one-task-out (N = 10)

| Model | RMSE (deg) | Velocity r | Q90 (deg) | 90% coverage | Holm p RMSE | Holm p velocity r |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure physics ODE | 11.73 +/- 1.94 | 0.196 | 17.90 | — | 0.0117 | 0.0156 |
| Causal ridge | 12.03 +/- 3.69 | 0.199 | 20.14 | — | 0.0117 | 0.0117 |
| Causal LSTM | 10.43 +/- 1.95 | 0.323 | 16.80 | 83.8% | 0.0156 | 0.0410 |
| Causal Transformer | 9.75 +/- 2.00 | 0.291 | 15.84 | 81.0% | 0.0586 | 0.0117 |
| Causal GRU | 9.16 +/- 2.49 | 0.418 | 15.18 | 81.4% | 0.750 | 0.645 |
| Causal TCN | 8.93 +/- 2.40 | 0.423 | 14.93 | 77.4% | 0.750 | 0.645 |
| MyoManus | 8.80 +/- 2.16 | 0.434 | 14.64 | 69.9% | — | — |

On unseen tasks, MyoManus has the lowest mean RMSE. The RMSE difference versus Causal TCN is not significant (Holm p = 0.750), and neither is the velocity difference (Holm p = 0.645). Under task distribution shift, split-conformal 90% PI coverage drops from 88.3% (LORO) to 69.9% (LOTO) for MyoManus versus 77.4% for Causal TCN, and falls to 37.9% (MyoManus) vs. 45.0% (Causal TCN) on held-out Task 5.

### 3D. Sensitivities and CPU latency

Offline zero-phase and blind runs now include all seven models, with per-seed files and Holm tests. Offline overall RMSE is 4.76 deg for MyoManus and 4.74 deg for Causal TCN (Holm p = 0.985); velocity r is 0.636 versus 0.615 (Holm p = 0.00558). Withholding the test initial angle gives 4.61 deg versus 4.50 deg (Holm p = 0.812) and velocity r 0.632 versus 0.619 (Holm p = 0.083).

Latency below was measured on the Colab virtual machine (reported as x86_64, 2 logical cores, torch 2.14.1+cu130), not on the Ryzen laptop. Every model stays inside the 40 ms budget.

| Model | EMG sosfilt (ms) | ODE step (ms) | Neural step (ms) | Total (ms) | Margin vs 40 ms |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Causal LSTM | 1.939 | 0.000 | 1.345 | 3.285 | 12.2x |
| Causal Transformer | 1.939 | 0.000 | 1.971 | 3.911 | 10.2x |
| Causal TCN | 1.939 | 0.000 | 2.956 | 4.896 | 8.2x |
| MyoManus | 1.939 | 0.046 | 3.347 | 5.333 | 7.5x |
| Causal GRU | 1.939 | 0.000 | 5.653 | 7.592 | 5.3x |

## 4. Module 3 — *In-Silico* Proof-of-Concept Feasibility, Safety Zone & Effort–Fatigue Trade-Off

> **Important Statistical Policy**: Module 3 simulates deterministic ordinary differential equation (ODE) closed-loop dynamics on $N=10$ virtual patient profiles (zero seed variance in 45 of 90 protocol–subject cells). Therefore, **all simulator inferential $p$-values have been removed** in V4; all comparisons report **descriptive across-profile ($N=10$) means, unclipped `TI_unclipped`, paired differences (`median` & `IQR`), Cliff's $\delta$, and profile win counts (`n/10`)**.

The local CPU Module 3 rerun (13 Dec 2026) fixes an inelastic `[0°, 85°]` joint hard stop (clamping outward velocity to zero at contact) and makes `Abl4_wo_SlackingAdapt` a strict single-factor ablation (disabling only slacking-triggered gain and floor updates while preserving fatigue gain boost, gain recovery, and shared below-floor velocity braking). `Abl2_MatchedSpeed` uses the same per-profile extension duration as FS-AAN (maximum absolute difference 0 s on 50 subject–seed pairs). `P3_SafeSpeed_AAN` stays on a fixed 3.20 s schedule. Stage 3 finished in 583.1 s. The tables below replace the pre-fix archive.

### 4A. Matched 9-protocol run (450 runs)

| Protocol / Ablation | `TI` (0–100) | `TI_unclipped` | ROM (%) | Work (J) | Peak $\tau_{\rm spast}$ (N·m) | Peak $M_{\rm F}$ | Slack (%) | `SPARC` | Zero-Var Profiles | `P4` vs. Row `Median [IQR]` (`n/10`, Cliff's $\delta$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P1_CPM` | 0.00 | -61.29 | 100.0 | 0.31 | 0.840 | 0.038 | 96.6 | -1.99 | 10/10 | +68.9 [+67.3, +70.0] (`10/10`, $\delta=+1.00$) |
| `P2_Fixed_EMG` | 0.00 | -40.57 | 100.0 | 3.13 | 0.869 | 0.218 | 89.2 | -2.14 | 10/10 | +68.9 [+67.3, +70.0] (`10/10`, $\delta=+1.00$) |
| `P3_Standard_AAN` | 28.71 | 28.71 | 94.6 | 4.74 | 0.255 | 0.534 | 0.0 | -2.06 | 10/10 | +40.7 [+39.9, +41.3] (`10/10`, $\delta=+1.00$) |
| `P3_SafeSpeed_AAN` | 3.15 | 3.08 | 88.3 | 2.92 | 0.255 | 0.716 | 0.0 | -2.45 | 10/10 | +66.3 [+65.4, +67.0] (`10/10`, $\delta=+1.00$) |
| `Abl3_wo_MicroRest` | 31.57 | 31.57 | 100.0 | 2.74 | 0.056 | 0.768 | 0.0 | -1.84 | 5/10 | +37.4 [+35.6, +39.6] (`10/10`, $\delta=+1.00$) |
| `Abl1_wo_TraitDecouple` | 45.97 | 45.97 | 99.6 | 5.35 | 0.199 | 0.469 | 0.0 | -2.02 | 0/10 | +23.7 [+21.4, +24.2] (`10/10`, $\delta=+1.00$) |
| `Abl2_wo_4D_TwinCalib` | 55.74 | 55.74 | 100.0 | 5.78 | 0.200 | 0.352 | 0.0 | -1.96 | 1/10 | +12.3 [+9.2, +18.2] (`10/10`, $\delta=+0.98$) |
| `Abl2_MatchedSpeed` | **68.31** | **68.31** | 100.0 | 4.05 | 0.056 | 0.349 | 0.0 | -2.65 | 0/10 | -0.05 [-0.07, -0.03] (`1/10`, $\delta=-0.08$) |
| **`P4_FS_AAN_Twin`** | 68.26 | 68.26 | **100.0** | 4.04 | 0.056 | 0.349 | **0.0** | **-2.42** | 0/10 | **ref. (cohort mean)** |

### 4A-2. Single-factor calibration decomposition (`module3_single_factor_decomp_summary.csv`)

Personalized base feedforward pressure spans `43.42–60.36 kPa` (mean `49.93 kPa`, `0/10 > 62 kPa`), and personalized reflex thresholds span `27.50–33.39 deg/s` (mean `31.07 deg/s`).

| Variant | $P_{\rm ff}$ (kPa) | $v_{\rm th}$ (deg/s) | `TI` | Work (J) | Peak $\tau_{\rm spast}$ | Peak $M_{\rm F}$ | `SPARC` | `P4` smoother (`n/10`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Abl2_wo_4D_TwinCalib` | 62.00 | 38.00 | 55.74 | 5.78 | 0.200 | 0.352 | -1.965 | 0/10 |
| `Abl2_MatchedSpeed` | 62.00 | 28.00 | 68.31 | 4.05 | 0.056 | 0.349 | -2.650 | **10/10** (+0.187) |
| `Abl2_OnlyPopPff` | 62.00 | 31.07 | 68.31 | 4.05 | 0.056 | 0.349 | -2.694 | **10/10** (+0.290) |
| `Abl2_OnlyPopVth` | 49.93 | 28.00 | 68.26 | 4.04 | 0.056 | 0.349 | -2.421 | 3/10 (-0.001) |
| **`P4_FS_AAN_Twin`** | 49.93 | 31.07 | 68.26 | 4.04 | 0.056 | 0.349 | **-2.422** | ref |

After fixing hard-stop velocity clamping, `P4_FS_AAN_Twin` (`TI = 68.26`) and `Abl2_MatchedSpeed` (`TI = 68.31`) show near-parity in TI (-0.05 paired median diff), active work (4.04 J vs. 4.05 J), peak reflex torque (0.056 N·m, 0/50 breaches), and peak fatigue (0.349; 8/10 profiles `<= 0.36`, 10/50 runs `> 0.36` on ST04/ST07), while personalized `P_ff < 62 kPa` consistently improves movement smoothness (`SPARC = -2.422` vs. `-2.650` and `-2.694`, smoother on `10/10` profiles).

### 4B. Parametric and structural plant–model mismatch (1,750 runs)

| Mismatch Regime | `P4` `TI` | `Abl2s` `TI` | `Abl2` `TI` | `P3` `TI` | `P3s` `TI` | `P4` Peak Spast (N·m) | `P4` Peak `MF` | `P4` runs over a line |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nominal (`0%`) | 68.26 | 68.31 | 55.74 | 28.71 | 3.15 | 0.056 | 0.349 | 10/50 |
| Parametric `±15%` | 66.83 | 66.91 | 54.29 | 27.42 | 3.30 | 0.069 | 0.349 | 16/50 |
| Parametric `±25%` | 67.11 | 67.36 | 54.72 | 29.10 | 5.94 | 0.056 | 0.342 | 24/50 |
| Parametric `±35%` | 65.97 | 66.06 | 52.95 | 28.24 | 6.27 | 0.058 | 0.336 | 19/50 |
| Structural NL (`±20%` + cubic + Hill + 40 ms delay + 5 Hz tremor) | 67.28 | 68.02 | 48.17 | 23.69 | 3.60 | 0.038 | 0.343 | 16/50 |

FS-AAN crosses at least one safety line (fatigue above 0.36 or reflex torque at/above 0.14 N·m) in 10, 16, 24, 19, and 16 of 50 runs (`10/10, 10/10, 10/10, 9/10, 10/10` profiles higher TI than `Abl2_wo_4D_TwinCalib`). Speed-matched uncalibrated AAN crosses in 10, 16, 24, 20, and 16 of 50 runs. `P3_SafeSpeed_AAN` remains the separate fixed 3.20 s schedule.

### 4C. Active `+20% F_rate` observer (`Fig 8`) and `115 kPa` slacking recovery (`Fig 10`)

- **Observer (`module3_dual_state_observer.json`)**: On `ST01`, with `+20.0% F_rate` mismatch and an initial `100 kPa` floor, first-cycle pressure peaks at `93.9 kPa` and later assisted peaks settle at `73.9 kPa`. The direct load-share slacking observer peaks at `0.658` while true slacking peaks at `0.033` (`slk_rmse = 0.081`). Fatigue observer RMSE is `0.041`, true fatigue peaks at `0.402`, and peak reflex torque is `0.077 N·m`.
- **115 kPa strict single-factor recovery**: `P4_FS_AAN_Twin` eliminates steady-state slacking (`0.0%` vs. `27.4%` for strict single-factor `Abl4_wo_SlackingAdapt`; lower slacking on `8/10` profiles, median diff `-30.9%`), raises steady-state TI from `55.79` to `66.56` (median gain `+12.86`), and reduces steady pressure from `34.8 kPa` to `23.4 kPa` under shared below-floor velocity braking.
- **TI weight and threshold draws** (`n = 200`, ±30% weights, ±20% thresholds): FS-AAN is ranked first in `0 of 200` draws behind `Abl2_MatchedSpeed`, with near-parity mean margin `-0.049 TI` (min `-0.064`).

---

## 5. Publication Figures (`figures/`, Elsevier 190 mm / 90 mm, 600-DPI PNG + LZW TIFF + Vector PDF)

Figs 3–10 and S1–S3 were redrawn from the 13 Dec 2026 tables (`scripts/generate_figures.py`). Fig 2 uses the subject-level Holm table and was not changed by the GPU rerun. The stored Fig 1 files remain; this repository does not contain the Fig 1 drawing code.
- `Fig1_Architecture_Digital_Twin` — 190 mm serif schematic with V4 verified metrics & *in-silico* PoC scope
- `Fig2_Trait_State_Observability` — Subject-level Figshare ROC-AUC (`N=10` vs. `10`, `AUC=0.940, p=0.0010`) + PhysioMio trait-state map & top-3 TIS
- `Fig3_Decoder_Benchmark` — Online causal `sosfilt` 3×2 rainclouds (LORO / LOTO / Ablation, two-sided Holm $p$-values)
- `Fig4_Stroke_Tracking_Trajectory` — Held-out stroke trial closest to the cohort median RMSE (`ST02`, task 1, rep 4, `4.176°` vs. stroke median `4.223°`) + split conformal 90% interval
- `Fig5_4D_Biomarker_Validity` — Within-group `ICC(1,1)` (`H` & `S`) + both pooled ($\rho_{20}$) & stroke-only ($\rho_{\rm S}$) L-CA scatter
- `Fig6_Phenotype_Profiles` — Normalised 4D radar & continuous z-score heatmap (no discrete post-hoc labels)
- `Fig7_Closed_Loop_Trial_Outcomes` — Descriptive 9-protocol comparison (`P3s`, `Abl2s` included, zero simulator stars) with `0.14 N·m` and `0.36 M_F` safety lines
- `Fig8_Closed_Loop_Telemetry` — Active `+20% F_rate` mismatch + `100 kPa` initial floor telemetry (`ST01`)
- `Fig9_Speed_Pressure_Parameter_Maps` — 2×3 speed–pressure contours (`ST01`, `ST10`)
- `Fig10_Robustness` — current mismatch and 115 kPa recovery. Steady-state slacking is 0% for both FS-AAN and the slacking ablation.
- Supplementary (90 mm): `FigS1_Accuracy_Velocity_Tradeoff`, `FigS2_Spasticity_Fatigue_Safety_Plane` (cohort means; individual runs can cross a line), `FigS3_TI_Weight_Sensitivity` (FS-AAN rank-1 rate 0/200)

---

## 6. Methodological Scope & Honest Limitations (Zero-Overclaim Statement)

1. **Within-Session Decoder Personalization**: The current LORO fit uses repetitions 1–2, calibrates on repetition 3, and tests repetitions 4–5. The archived tables used repetitions 1–3 for the fit. Cross-subject zero-shot decoding remains unvalidated.
2. **Encoder-Initialized vs. Pure-sEMG Blind Mode**: Mainline decoding provides $\theta_0$ at $t=0$. Removing the test initial angle (`Stage 2D`) gives MyoManus 4.61° versus Causal TCN 4.50° (Holm $p = 0.812$) and velocity $r$ 0.632 versus 0.619 (Holm $p = 0.083$).
3. **MyoManus vs. Causal TCN**: Pooled RMSE is 4.79° versus 4.72° (Holm $p = 0.841$). Pooled velocity $r$ is 0.628 versus 0.606 (Holm $p = 0.00639$). That velocity difference is carried by the healthy subjects (0.674 versus 0.636, $p = 0.00391$). In the ten stroke subjects the velocity difference is +0.005 ($p = 0.492$), and stroke 90% coverage is lower for MyoManus (88.3% versus 92.0%, $p = 0.00195$). Within-stroke L-CA correlations do not survive exact permutation and Holm correction.
4. **Proximal L-CA**: Figshare provides a proximal arm L-CA rather than hand-specific MAS. The within-stroke alpha_ext correlation (rho = -0.662) is exploratory after the exact permutation test.
5. **In-Silico Closed-Loop Scope & Circularity Boundary**: Module 3 controller evaluation, composite `TI`, and plant dynamics live in the same simulation suite (`protocols_simulator.py`), with `Abl1` perturbations stylized from PhysioMio traits. All Module 3 outcomes are strictly **in-silico proof-of-concept feasibility benchmarks** with descriptive statistics; physical soft-exoglove hardware and clinical trials are future work.
