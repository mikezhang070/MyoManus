"""Convex 4D Pathological Neuromechanical Core & Surrogate Biomarker Construct Validity Suite.

Methodological design:
  1. Documents Module 2 ODE units explicitly: angles are in degrees with normalized effective inertia
     I_eff = 0.035, so `tau_act` and `tau_spast` represent scaled angular-acceleration surrogate drives
     (a.u.), not measured physical torques in N*m.
  2. Computes separate within-session split-half ICC(1,1) for Healthy (N=10) and Stroke Paretic (N=10)
     cohorts alongside pooled N=20 ICC(1,1) to prevent between-group pooling inflation.
  3. Reports both pooled (N=20) and within-stroke-only (N=10, L-CA 3-5) Spearman correlations with L-CA.
  4. Retains continuous healthy-referenced z-score phenotype vectors without post-hoc discrete bottleneck labels.
  5. Supports pure-sEMG blind rollout via `init_theta_override` without peeking at test theta[0].
"""
from __future__ import annotations

from itertools import permutations
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from scipy.stats import mannwhitneyu, pearsonr, rankdata, spearmanr

from .dataset_loader import FS_SIM, fit_apply_train_only_scaling


def fit_physics_core_convex(train_trials: List[Dict], use_buchanan: bool = True, dt: float = 1.0 / FS_SIM) -> np.ndarray:
    """Convex bounded least-squares identification of the 4D surrogate viscoelastic-spasticity ODE.

    Units: `theta` is in degrees and `I_eff = 0.035` is a normalized angular-inertia constant, so
    all identified force/torque-like terms are scaled angular-acceleration surrogate drives (a.u.).
    """
    I_eff, v_th = 0.035, 18.0
    ek, fk = ("a_ext", "a_flx") if use_buchanan else ("u_ext_raw", "u_flx_raw")
    X_list, y_list = [], []
    for tr in train_trials:
        th = np.asarray(tr["theta"], dtype=np.float64)
        dth = np.gradient(th, dt)
        ddth = np.gradient(dth, dt)
        ae = np.asarray(tr[ek], dtype=np.float64)
        af = np.asarray(tr[fk], dtype=np.float64)
        Phi = np.column_stack([af, -ae, ae * af, np.maximum(0.0, -dth - v_th), -(th - th[0]), -dth, np.ones_like(th)])
        X_list.append(Phi)
        y_list.append(I_eff * ddth)

    A_aug = np.vstack([np.vstack(X_list), np.diag([0.05, 0.05, 0.15, 0.25, 0.10, 0.10, 0.05])])
    b_aug = np.concatenate([np.concatenate(y_list), np.zeros(7)])
    lb = np.array([1.0, 0.5, 0.0, 0.0, 0.25, 0.12, -15.0])
    ub = np.array([80.0, 80.0, 40.0, 1.5, 5.0, 3.0, 15.0])
    return lsq_linear(A_aug, b_aug, bounds=(lb, ub)).x


def simulate_physics_batch(
    trials: List[Dict],
    params: np.ndarray,
    use_buchanan: bool = True,
    dt: float = 1.0 / FS_SIM,
    init_theta_override: float | None = None,
) -> List[Dict[str, np.ndarray]]:
    """Vectorized strictly causal forward ODE rollout.

    When `init_theta_override` is None (encoder-initialized at t=0), starts at `tr['theta'][0]`.
    When provided (pure-sEMG blind mode), starts from that training-set resting angle.
    """
    g_flx, g_ext, beta_coact, gamma_spast, k_pass, b_damp, c_bias = params
    ek, fk = ("a_ext", "a_flx") if use_buchanan else ("u_ext_raw", "u_flx_raw")
    B = len(trials)
    lens = [len(t[ek]) for t in trials]
    Tmax = max(lens)
    ae = np.zeros((B, Tmax), dtype=np.float64)
    af = np.zeros((B, Tmax), dtype=np.float64)
    th0 = np.zeros(B, dtype=np.float64)
    for i, t in enumerate(trials):
        L = lens[i]
        ae[i, :L] = t[ek]
        af[i, :L] = t[fk]
        th0[i] = float(t["theta"][0]) if init_theta_override is None else float(init_theta_override)

    th = np.zeros((B, Tmax), dtype=np.float64)
    vel = np.zeros((B, Tmax), dtype=np.float64)
    tau_act_arr = np.zeros((B, Tmax), dtype=np.float64)
    tau_spast_arr = np.zeros((B, Tmax), dtype=np.float64)
    th[:, 0] = th0
    v_th, I_eff = 18.0, 0.035

    for k in range(1, Tmax):
        t_act = g_flx * af[:, k - 1] - g_ext * ae[:, k - 1] + beta_coact * (ae[:, k - 1] * af[:, k - 1]) + c_bias
        t_sp = gamma_spast * np.maximum(0.0, -vel[:, k - 1] - v_th)
        t_pa = -k_pass * (th[:, k - 1] - th0) - b_damp * vel[:, k - 1]
        vel[:, k] = np.clip(vel[:, k - 1] + dt * (t_act + t_sp + t_pa) / I_eff, -250.0, 250.0)
        th[:, k] = np.clip(th[:, k - 1] + dt * vel[:, k], -40.0, 140.0)
        tau_act_arr[:, k] = t_act
        tau_spast_arr[:, k] = t_sp

    return [
        {
            "theta": th[i, :L].astype(np.float32),
            "vel": vel[i, :L].astype(np.float32),
            "tau_act": tau_act_arr[i, :L].astype(np.float32),
            "tau_spast": tau_spast_arr[i, :L].astype(np.float32),
        }
        for i, L in enumerate(lens)
    ]


def extract_raw_limb_physiology(
    trials: List[Dict],
    phys_params: np.ndarray,
    meta: Dict,
    fs: float = FS_SIM,
) -> Dict[str, object]:
    """Extract unbiased raw EMG-kinematics surrogate physiological indicators from specified trial subset."""
    g_flx, g_ext, _, _, k_pass_ode, b_damp, _ = phys_params
    ef_r, co_l, sp_l, rf_l, rom_l, pv_l = [], [], [], [], [], []
    for tr in trials:
        th = np.asarray(tr["theta"], dtype=float)
        ur = np.asarray(tr["u12_raw"], dtype=float)
        te, tf = 0.5 * (ur[:, 7] + ur[:, 8]), 0.5 * (ur[:, 5] + ur[:, 6])
        v = np.gradient(th, 1.0 / fs)
        acc = np.gradient(v, 1.0 / fs)

        er, fr = float(np.sqrt(np.mean(te ** 2))), float(np.sqrt(np.mean(tf ** 2)))
        ef_r.append(er / (er + fr + 1e-9))
        em = v < -3.0
        if em.sum() >= 3:
            co_l.append(float(np.mean(tf[em]) / (np.mean(tf[em]) + np.mean(te[em]) + 1e-9)))
        es, fs_v = np.maximum(0.0, -v), np.maximum(0.0, v)
        pke, pkf = float(np.percentile(es, 95)) + 1e-3, float(np.percentile(fs_v, 95)) + 1e-3
        pv_l.append(pke)
        fe, sm = es >= np.percentile(es, 75), es <= np.percentile(es, 25)
        if fe.sum() >= 2 and sm.sum() >= 2:
            frf = float(np.mean(tf[fe]) / (np.mean(tf[fe]) + np.mean(te[fe]) + 1e-9))
            sa = float(np.clip(pkf / (pke + 5.0), 0.3, 3.0))
            jk = float(np.mean(np.abs(np.gradient(acc, 1.0 / fs))) / (pke + 10.0))
            sp_l.append(frf * (0.6 + 0.4 * sa) + 0.015 * min(jk, 30.0))
        rf_l.append(float(np.percentile(th, 10)))
        rom_l.append(float(np.ptp(th)))

    return {
        "subject": meta["subject"], "group": meta["group"], "L_CA": int(meta["L_CA"]),
        "raw_ext_share": float(np.mean(ef_r)) if ef_r else 0.5,
        "raw_coact_ext": float(np.mean(co_l)) if co_l else 0.25,
        "raw_spast_catch": float(np.mean(sp_l)) if sp_l else 0.45,
        "raw_min_flex_deg": float(np.mean(rf_l)) if rf_l else 5.0,
        "raw_rom_deg": float(np.mean(rom_l)) if rom_l else 35.0,
        "raw_peak_ext_vel": float(np.mean(pv_l)) if pv_l else 30.0,
        "ode_k_pass": float(k_pass_ode), "ode_b_damp": float(b_damp),
        "ode_g_flx": float(g_flx), "ode_g_ext": float(g_ext),
    }


def anchor_4d_biomarkers(raw_rows: List[Dict], healthy_ref: Dict[str, float] | None = None) -> pd.DataFrame:
    """Anchor 4D surrogate physiological biomarkers to Healthy cohort norms (continuous z-scores only)."""
    m_df = pd.DataFrame(raw_rows)
    if healthy_ref is None:
        H = m_df[m_df["group"] == "Healthy"]
        healthy_ref = {
            "ext_med": float(H["raw_ext_share"].median()),
            "min_med": float(H["raw_min_flex_deg"].median()),
            "rom_med": float(H["raw_rom_deg"].median()),
        }
    m_df["alpha_ext"] = np.clip(m_df["raw_ext_share"] / (healthy_ref["ext_med"] + 1e-9), 0.20, 1.35)
    m_df["beta_coact"] = np.clip(m_df["raw_coact_ext"], 0.05, 0.92)
    m_df["gamma_spast"] = np.clip(0.85 * m_df["raw_spast_catch"] - 0.12, 0.08, 1.15)
    contracture = np.maximum(0.0, (m_df["raw_min_flex_deg"] - healthy_ref["min_med"]) / 35.0)
    rom_res = np.clip(healthy_ref["rom_med"] / (m_df["raw_rom_deg"] + 5.0), 0.5, 2.2)
    m_df["K_pass"] = np.clip(0.55 + 0.35 * rom_res + 0.45 * contracture + 0.18 * m_df["ode_k_pass"], 0.45, 2.60)

    H = m_df[m_df["group"] == "Healthy"]
    if len(H) >= 2:
        m_df["z_weakness"] = (H["alpha_ext"].mean() - m_df["alpha_ext"]) / (H["alpha_ext"].std() + 1e-6)
        m_df["z_spasticity"] = (m_df["gamma_spast"] - H["gamma_spast"].mean()) / (H["gamma_spast"].std() + 1e-6)
        m_df["z_coactivation"] = (m_df["beta_coact"] - H["beta_coact"].mean()) / (H["beta_coact"].std() + 1e-6)
        m_df["z_stiffness"] = (m_df["K_pass"] - H["K_pass"].mean()) / (H["K_pass"].std() + 1e-6)
    return m_df


def _icc_two_halves(x1: np.ndarray, x2: np.ndarray) -> float:
    """One-way random-effects ICC(1,1) across 2 within-session split-half measurements per subject."""
    mat = np.column_stack([x1, x2])
    n, k = mat.shape
    grand = mat.mean()
    row_m = mat.mean(axis=1, keepdims=True)
    ss_b = float(k * np.sum((row_m - grand) ** 2))
    ss_w = float(np.sum((mat - row_m) ** 2))
    ms_b = ss_b / max(n - 1, 1)
    ms_w = ss_w / max(n * (k - 1), 1)
    return float((ms_b - ms_w) / (ms_b + (k - 1) * ms_w + 1e-12))


def _exact_spearman_p(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sided Spearman p from the distinct permutations of y, preserving ties."""
    rx = rankdata(np.asarray(x, float))
    ry = rankdata(np.asarray(y, float))
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom_x = float(np.sqrt(np.sum(rx ** 2))) + 1e-12
    observed = abs(float(np.dot(rx, ry)) / (denom_x * (float(np.sqrt(np.sum(ry ** 2))) + 1e-12)))
    count = total = 0
    for perm in set(permutations(np.round(ry, 10).tolist())):
        pr = np.asarray(perm, float)
        pr = pr - pr.mean()
        stat = abs(float(np.dot(rx, pr)) / (denom_x * (float(np.sqrt(np.sum(pr ** 2))) + 1e-12)))
        count += int(stat >= observed - 1e-10)
        total += 1
    return float(count / max(total, 1))


def _holm_values(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        corrected = min(1.0, float(p_values[idx]) * (len(p_values) - rank))
        running = max(running, corrected)
        adjusted[idx] = running
    return adjusted.tolist()


def validate_4d_biomarker_construct_validity(
    all_raw_data: Dict[str, List[Dict]],
    all_meta: Dict[str, Dict],
    bio_df: pd.DataFrame,
    seed: int = 2026,
) -> pd.DataFrame:
    """Validate 4D surrogate biomarkers without group-pooling ICC inflation:
      1. Within-session split-half consistency (Reps 1-2 vs Reps 3-4): SEPARATE ICC(1,1) for
         Healthy (N=10) and Stroke Paretic (N=10), plus pooled N=20 ICC for reference.
      2. Healthy vs. Stroke Paretic separation (Mann-Whitney U, Cohen's d, Cliff's delta, 95% CI).
      3. Clinical association with L-CA: BOTH pooled (N=20) AND within-stroke-only (N=10).
    """
    half1_rows, half2_rows = [], []
    for sid in sorted(all_raw_data.keys()):
        if all_meta[sid]["group"] not in ("Healthy", "Stroke_Paretic"):
            continue
        trs = all_raw_data[sid]
        h1 = [t for t in trs if t["rep_idx"] in (1, 2)]
        h2 = [t for t in trs if t["rep_idx"] in (3, 4)]
        if not h1 or not h2:
            continue
        h1_s, _, _ = fit_apply_train_only_scaling(h1, h1)
        h2_s, _, _ = fit_apply_train_only_scaling(h2, h2)
        p1 = fit_physics_core_convex(h1_s)
        p2 = fit_physics_core_convex(h2_s)
        half1_rows.append(extract_raw_limb_physiology(h1_s, p1, all_meta[sid]))
        half2_rows.append(extract_raw_limb_physiology(h2_s, p2, all_meta[sid]))

    df1 = anchor_4d_biomarkers(half1_rows).sort_values("subject").reset_index(drop=True)
    df2 = anchor_4d_biomarkers(half2_rows).sort_values("subject").reset_index(drop=True)

    m_h = (df1["group"] == "Healthy").to_numpy()
    m_s = (df1["group"] == "Stroke_Paretic").to_numpy()

    H = bio_df[bio_df["group"] == "Healthy"]
    S = bio_df[bio_df["group"] == "Stroke_Paretic"]
    HS = bio_df[bio_df["group"].isin(["Healthy", "Stroke_Paretic"])]
    rng = np.random.default_rng(seed)

    out_rows = []
    for col in ["alpha_ext", "beta_coact", "gamma_spast", "K_pass"]:
        x1, x2 = df1[col].to_numpy(), df2[col].to_numpy()
        icc_pool = _icc_two_halves(x1, x2)
        icc_h = _icc_two_halves(x1[m_h], x2[m_h])
        icc_s = _icc_two_halves(x1[m_s], x2[m_s])
        r_sh, p_sh = pearsonr(x1, x2)

        hv = H[col].to_numpy(); sv = S[col].to_numpy()
        _, p_mw = mannwhitneyu(hv, sv, alternative="two-sided")
        diff_mat = sv[:, None] - hv[None, :]
        cliffs_d = float((np.sum(diff_mat > 0) - np.sum(diff_mat < 0)) / (len(sv) * len(hv)))
        pooled_sd = float(np.sqrt(0.5 * (np.var(hv, ddof=1) + np.var(sv, ddof=1)))) + 1e-12
        cohens_d = float((sv.mean() - hv.mean()) / pooled_sd)
        b_diffs = [float(rng.choice(sv, len(sv), replace=True).mean() - rng.choice(hv, len(hv), replace=True).mean()) for _ in range(2000)]
        ci_lo, ci_hi = float(np.percentile(b_diffs, 2.5)), float(np.percentile(b_diffs, 97.5))
        rho_pool, p_pool = spearmanr(HS[col], HS["L_CA"])
        rho_st, p_st = spearmanr(S[col], S["L_CA"])
        p_st_exact = _exact_spearman_p(S[col].to_numpy(), S["L_CA"].to_numpy())
        out_rows.append({
            "biomarker": col,
            "split_half_ICC1_healthy": icc_h,
            "split_half_ICC1_stroke": icc_s,
            "split_half_ICC1": icc_pool,
            "split_half_r": float(r_sh),
            "split_half_p": float(p_sh),
            "healthy_mean": float(hv.mean()), "stroke_mean": float(sv.mean()),
            "diff_stroke_minus_healthy": float(sv.mean() - hv.mean()),
            "diff_ci95_lo": ci_lo, "diff_ci95_hi": ci_hi,
            "cohens_d": cohens_d, "cliffs_delta": cliffs_d,
            "mannwhitney_p": float(p_mw),
            "spearman_rho_L_CA": float(rho_pool), "spearman_p_L_CA": float(p_pool),
            "spearman_rho_L_CA_stroke": float(rho_st), "spearman_p_L_CA_stroke": float(p_st),
            "spearman_p_L_CA_stroke_exact": p_st_exact,
        })
    out = pd.DataFrame(out_rows)
    out["spearman_p_L_CA_stroke_holm"] = _holm_values(out["spearman_p_L_CA_stroke_exact"].tolist())
    return out
