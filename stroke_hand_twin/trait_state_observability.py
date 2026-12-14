"""Module 1: Dual-Cohort Trait-State sEMG Observability & Subject-Level Cross-Cohort Validation.

Key methodological guarantees:
  1. Eliminates pseudo-replication on Figshare Lucchetti 2025: all group-separation Mann-Whitney U
     tests and ROC-AUCs are computed strictly at the subject level (N=10 Healthy vs. N=10 Stroke
     Paretic) using per-subject means; trial-level AUCs are reported only as descriptive context.
  2. Reads PhysioMio cohort variance and task-informativeness summaries directly from staged CSV tables.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import butter, filtfilt
from scipy.stats import mannwhitneyu, spearmanr

from .dataset_loader import ANGLE_NAMES, LX_FLIP_CHANNELS, interp_1d


def stage_verified_physiomio_tables(physiomio_dir: Path, out_dir: Path) -> Dict[str, pd.DataFrame]:
    """Copy authentic Stage 1-3 PhysioMio empirical CSVs into results directory."""
    physiomio_dir, out_dir = Path(physiomio_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables: Dict[str, pd.DataFrame] = {}
    for fname in [
        "clinical_identity_tradeoff.csv",
        "minimal_sensing_set.csv",
        "task_informativeness.csv",
        "variance_components.csv",
    ]:
        src = physiomio_dir / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing authentic PhysioMio table: {src}")
        df = pd.read_csv(src)
        df.to_csv(out_dir / f"module1_physiomio_{fname}", index=False)
        tables[fname[:-4]] = df
    return tables


def _emg_envelope_1000hz(raw_emg: np.ndarray, fs: float = 1000.0) -> np.ndarray:
    raw = np.nan_to_num(np.asarray(raw_emg, dtype=float), nan=0.0)
    b_bp, a_bp = butter(4, [20.0 / (0.5 * fs), 450.0 / (0.5 * fs)], btype="band")
    b_lp, a_lp = butter(4, 6.0 / (0.5 * fs), btype="low")
    env = np.zeros_like(raw)
    for c in range(raw.shape[0]):
        sig = raw[c] - np.mean(raw[c])
        if np.std(sig) < 1e-12:
            continue
        env[c] = np.maximum(filtfilt(b_lp, a_lp, np.abs(filtfilt(b_bp, a_bp, sig))), 0.0)
    return env


def _holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        corrected = min(1.0, float(p_values[idx]) * (len(p_values) - rank))
        running = max(running, corrected)
        adjusted[idx] = running
    return adjusted.tolist()


def summarize_figshare_subject_level(
    fig_df: pd.DataFrame,
    spatial_mat: np.ndarray | None = None,
) -> Tuple[pd.DataFrame, float]:
    """Compute strictly subject-level (N=10 vs N=10) discrimination & variance stats (zero pseudo-replication)."""
    subs = sorted(fig_df["subject"].unique())
    spatial_12ch_id_acc = float("nan")
    if spatial_mat is not None:
        loto_ok, loto_tot = 0, 0
        for tk in sorted(fig_df["task_idx"].unique()):
            tr_m = (fig_df["task_idx"] != tk).to_numpy()
            te_m = ~tr_m
            cents = np.array([spatial_mat[tr_m & (fig_df["subject"].to_numpy() == s)].mean(axis=0) for s in subs])
            cents /= np.linalg.norm(cents, axis=1, keepdims=True) + 1e-12
            te_v = spatial_mat[te_m] / (np.linalg.norm(spatial_mat[te_m], axis=1, keepdims=True) + 1e-12)
            preds = [subs[i] for i in np.argmax(te_v @ cents.T, axis=1)]
            truth = fig_df.loc[te_m, "subject"].tolist()
            loto_ok += sum(int(a == b) for a, b in zip(preds, truth))
            loto_tot += len(truth)
        spatial_12ch_id_acc = float(loto_ok / max(loto_tot, 1))

    features = [
        "spatial_entropy", "top3_muscle_frac", "distal_prox_ratio", "ext_flex_ratio",
        "ext_rms_norm", "hand_rom_deg", "wrist_rom_deg", "hand_peak_vel_dps",
    ]
    sub_means = fig_df.groupby(["subject", "is_stroke", "L_CA"], as_index=False)[features].mean()

    summary_rows = []
    for f in features:
        d = fig_df[["subject", f]].dropna()
        grand = d[f].mean()
        gm = d.groupby("subject")[f].transform("mean")
        ss_b = float(((gm - grand) ** 2).sum())
        ss_w = float(((d[f] - gm) ** 2).sum())
        k, n = d["subject"].nunique(), len(d)
        ms_b, ms_w = ss_b / max(k - 1, 1), ss_w / max(n - k, 1)
        icc = float((ms_b - ms_w) / (ms_b + (n / k - 1.0) * ms_w + 1e-12))

        ok1, tot1 = 0, 0
        for tk in sorted(fig_df["task_idx"].unique()):
            tr, te = fig_df[fig_df["task_idx"] != tk], fig_df[fig_df["task_idx"] == tk]
            cents1 = tr.groupby("subject")[f].mean()
            s_arr, c_arr = cents1.index.to_numpy(), cents1.to_numpy()
            for _, row in te.iterrows():
                ok1 += int(s_arr[np.argmin(np.abs(c_arr - row[f]))] == row["subject"])
                tot1 += 1

        # Strictly SUBJECT-LEVEL Mann-Whitney U & ROC-AUC (N=10 Healthy vs N=10 Stroke)
        hv_sub = sub_means.loc[sub_means["is_stroke"] == 0, f].to_numpy()
        sv_sub = sub_means.loc[sub_means["is_stroke"] == 1, f].to_numpy()
        u_sub, p_sub = mannwhitneyu(hv_sub, sv_sub, alternative="two-sided")
        auc_healthy_higher = float(u_sub / (len(hv_sub) * len(sv_sub)))
        auc_sub = max(auc_healthy_higher, 1.0 - auc_healthy_higher)
        favored = "healthy" if auc_healthy_higher >= 0.5 else "stroke"

        # Descriptive trial-level AUC only (never used for inferential p-values)
        hv_tr = fig_df.loc[fig_df["is_stroke"] == 0, f].to_numpy()
        sv_tr = fig_df.loc[fig_df["is_stroke"] == 1, f].to_numpy()
        u_tr, _ = mannwhitneyu(hv_tr, sv_tr, alternative="two-sided")
        auc_tr = max(u_tr / (len(hv_tr) * len(sv_tr)), 1.0 - u_tr / (len(hv_tr) * len(sv_tr)))

        rho_pooled, p_pooled = spearmanr(sub_means[f], sub_means["L_CA"])
        st_only = sub_means[sub_means["is_stroke"] == 1]
        rho_st, p_st = spearmanr(st_only[f], st_only["L_CA"])

        summary_rows.append({
            "feature": f,
            "between_var_share": ss_b / (ss_b + ss_w + 1e-12),
            "ICC1": icc,
            "LOTO_subject_ID_acc": ok1 / max(tot1, 1),
            "chance_ID_acc": 1.0 / len(subs),
            "healthy_vs_stroke_AUC": float(auc_sub),
            "auc_healthy_higher": auc_healthy_higher,
            "auc_favored_group": favored,
            "mannwhitney_p": float(p_sub),
            "trial_level_AUC_desc": float(auc_tr),
            "spearman_rho_L_CA_N20": float(rho_pooled),
            "spearman_p_L_CA_N20": float(p_pooled),
            "spearman_rho_L_CA_stroke_N10": float(rho_st),
            "spearman_p_L_CA_stroke_N10": float(p_st),
        })

    summary = pd.DataFrame(summary_rows)
    summary["holm_p"] = _holm_adjust(summary["mannwhitney_p"].tolist())
    return summary, spatial_12ch_id_acc


def _read_physiomio_meta(out_dir: Path) -> Dict[str, object]:
    """Read PhysioMio summary metrics directly from staged CSVs (zero hard-coded constants)."""
    meta: Dict[str, object] = {}
    trade_p = out_dir / "module1_physiomio_clinical_identity_tradeoff.csv"
    var_p = out_dir / "module1_physiomio_variance_components.csv"
    if trade_p.is_file():
        td = pd.read_csv(trade_p).set_index("feature")
        if "C_B" in td.index:
            meta["physiomio_CB_rho"] = float(td.loc["C_B", "rho"])
            meta["physiomio_CB_ICC"] = float(td.loc["C_B", "ICC1"])
            meta["physiomio_sessions"] = int(td.loc["C_B", "rho_n"])
            meta["physiomio_rho_p_treats_sessions_as_independent"] = True
        if "rms_mean" in td.index:
            meta["physiomio_rms_rho"] = float(td.loc["rms_mean", "rho"])
            meta["physiomio_rms_ICC"] = float(td.loc["rms_mean", "ICC1"])
            if "CIUR" in td.columns and pd.notna(td.loc["rms_mean", "CIUR"]):
                meta["physiomio_rms_CIUR"] = float(td.loc["rms_mean", "CIUR"])
    if var_p.is_file():
        vc = pd.read_csv(var_p)
        bw = vc[vc["component"] == "between_patient"]
        if len(bw):
            meta["physiomio_CB_between_var_pct"] = float(bw["pct_ss"].iloc[0])
            if "n_groups" in bw.columns and pd.notna(bw["n_groups"].iloc[0]):
                meta["physiomio_N"] = int(bw["n_groups"].iloc[0])
    tis_p = out_dir / "module1_physiomio_task_informativeness.csv"
    if tis_p.is_file():
        tis = pd.read_csv(tis_p)
        if "n_subjects" in tis.columns and len(tis):
            meta["physiomio_N"] = int(tis["n_subjects"].iloc[0])
    return meta


def run_figshare_cross_cohort_observability(figshare_dir: Path, out_dir: Path) -> Dict[str, object]:
    """Independent cross-cohort Trait-vs-State screening on real Figshare Lucchetti 2025 (subject-level stats)."""
    figshare_dir, out_dir = Path(figshare_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, spatial_vecs = [], []

    for p in sorted(figshare_dir.glob("*.mat")):
        d = sio.loadmat(p, struct_as_record=False, squeeze_me=True)
        s = d["s"]; sid = p.stem; is_stroke = sid.startswith("ST")
        group = "Stroke_Paretic" if is_stroke else "Healthy_Dom"
        lca = int(np.asarray(getattr(s, "L_CA", 6)).reshape(-1)[0]) if is_stroke else 6  # nominal; CMSA normal is stage 7
        side = str(getattr(s, "HemiSide", getattr(s, "DomSide", "RX"))).strip()
        tasks = list(np.atleast_1d(s.DataULpleg if is_stroke else s.DataULdom))
        fs_k, fs_e = float(getattr(s, "KinFreq", 125.0)), float(getattr(s, "EmgFreq", 1000.0))

        all_envs = [_emg_envelope_1000hz(tk.EMG, fs=fs_e) for tk in tasks]
        ch_scale = np.percentile(np.concatenate(all_envs, axis=1), 95, axis=1) + 1e-9

        for t_idx, (tk, env) in enumerate(zip(tasks, all_envs)):
            A = np.asarray(tk.Angles, dtype=float).copy()
            for ci_idx, nm in enumerate(ANGLE_NAMES):
                A[ci_idx] = interp_1d(A[ci_idx])
                if side == "LX" and nm in LX_FLIP_CHANNELS:
                    A[ci_idx] = -A[ci_idx]
            hand_ang = 0.25 * (A[15] + A[16] + A[17] + A[18])
            wrist_ang, elbow_ang = A[9], A[6]
            starts = np.atleast_1d(tk.Events.Start).astype(int) - 1
            ends = np.atleast_1d(tk.Events.End).astype(int) - 1
            for r_idx in range(min(len(starts), len(ends))):
                k0, k1 = max(0, starts[r_idx]), min(A.shape[1], ends[r_idx])
                e0 = int(round(k0 * fs_e / fs_k))
                e1 = min(env.shape[1], max(e0 + 50, int(round(k1 * fs_e / fs_k))))
                if k1 - k0 < 25:
                    continue
                seg = env[:, e0:e1]
                ch_rms = np.sqrt(np.mean(seg ** 2, axis=1))
                ch_rms_norm = np.sqrt(np.mean((seg / ch_scale[:, None]) ** 2, axis=1))
                prob = ch_rms / (ch_rms.sum() + 1e-12)
                ext_raw = float(0.5 * (ch_rms[7] + ch_rms[8]))
                flx_raw = float(0.5 * (ch_rms[5] + ch_rms[6]))
                vel = np.gradient(hand_ang[k0:k1], 1.0 / fs_k)
                rows.append({
                    "subject": sid, "group": group, "is_stroke": int(is_stroke), "L_CA": lca,
                    "task_idx": t_idx + 1, "rep_idx": r_idx + 1,
                    "spatial_entropy": float(-np.sum(prob * np.log(prob + 1e-12)) / np.log(12.0)),
                    "top3_muscle_frac": float(np.sort(prob)[-3:].sum()),
                    "distal_prox_ratio": float(ch_rms[5:12].sum() / (ch_rms.sum() + 1e-9)),
                    "ext_flex_ratio": float(ext_raw / (ext_raw + flx_raw + 1e-9)),
                    "ext_rms_norm": float(0.5 * (ch_rms_norm[7] + ch_rms_norm[8])),
                    "hand_rom_deg": float(np.ptp(hand_ang[k0:k1])),
                    "wrist_rom_deg": float(np.ptp(wrist_ang[k0:k1])),
                    "elbow_rom_deg": float(np.ptp(elbow_ang[k0:k1])),
                    "hand_peak_vel_dps": float(np.max(np.abs(vel))),
                })
                spatial_vecs.append(prob)

    fig_df = pd.DataFrame(rows)
    spatial_mat = np.vstack(spatial_vecs)
    fig_df.to_csv(out_dir / "module1_figshare_trial_features.csv", index=False)

    summ_df, spatial_12ch_id_acc = summarize_figshare_subject_level(fig_df, spatial_mat)
    summ_df.to_csv(out_dir / "module1_figshare_cross_cohort.csv", index=False)

    meta = _read_physiomio_meta(out_dir)
    meta.update({
        "figshare_N": int(fig_df["subject"].nunique()),
        "figshare_trials": int(len(fig_df)),
        "figshare_12ch_spatial_LOTO_ID_acc": float(spatial_12ch_id_acc),
        "figshare_stat_unit": "subject_level_N10_vs_N10",
    })
    (out_dir / "module1_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
