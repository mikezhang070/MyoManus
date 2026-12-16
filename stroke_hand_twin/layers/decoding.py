"""Decoding layer: causal fixed temporal hold-out, ablation, LOTO, and the sensitivity suite."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from stroke_hand_twin.causal_kinematic_decoder import (
    ABLATION_SPECS,
    MODEL_SPECS,
    benchmark_cpu_b1_streaming_latency,
    run_blind_no_theta0_sensitivity,
    run_causal_to_zerophase_target_eval,
    run_loro_7model_benchmark,
    run_loto_ood_subset,
    run_module2_ablation,
    run_offline_filtfilt_sensitivity,
    summarize_loto_ood,
)
from stroke_hand_twin.dataset_loader import compute_causal_filter_group_delay
from stroke_hand_twin.layers.data import load_or_build_cache, read_cache


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _bundle(cache_path: Path):
    return read_cache(cache_path, causal_emg=True)


def stratified_hybrid_contrasts(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Paired MyoManus versus Causal TCN tests inside each cohort."""
    from scipy.stats import wilcoxon

    rows = []
    subject = per_seed.groupby(["group", "subject", "model"], as_index=False)[["rmse_deg", "vel_r", "cov90_pct"]].mean()
    for group, grouped in subject.groupby("group"):
        for metric in ("rmse_deg", "vel_r", "cov90_pct"):
            wide = grouped.pivot(index="subject", columns="model", values=metric)
            if "Hybrid_PINN_NMS" not in wide.columns or "Causal_TCN" not in wide.columns:
                continue
            delta = wide["Hybrid_PINN_NMS"] - wide["Causal_TCN"]
            p_value = float(wilcoxon(delta.to_numpy(), alternative="two-sided").pvalue) if np.any(np.abs(delta) > 1e-12) else 1.0
            rows.append({
                "group": group,
                "metric": metric,
                "n_subjects": int(len(delta)),
                "myomanus_mean": float(wide["Hybrid_PINN_NMS"].mean()),
                "tcn_mean": float(wide["Causal_TCN"].mean()),
                "mean_difference": float(delta.mean()),
                "n_myomanus_higher": int((delta > 0).sum()),
                "wilcoxon_p": p_value,
            })
    return pd.DataFrame(rows)


def run_stage2a(causal_cache_path: Path, res_dir: Path) -> None:
    t0 = time.perf_counter()
    bundle = _bundle(causal_cache_path)
    dev = _device()
    df, summ, ex = run_loro_7model_benchmark(bundle["raw_data"], bundle["meta"], seeds=(42, 123, 2026), device=dev)
    df["run_fingerprint"] = _fingerprint(causal_cache_path, dev)
    _write_csv(df, res_dir / "module2_loro_per_seed.csv")
    summ.to_csv(res_dir / "module2_loro_summary.csv", index=False)
    stratified_hybrid_contrasts(df).to_csv(res_dir / "module2_loro_stratified.csv", index=False)
    (res_dir / "module2_example_stroke_trace.json").write_text(json.dumps(ex), encoding="utf-8")
    print("\nOnline Causal (sosfilt) 7-Model Fixed temporal hold-out Summary (Two-Sided Holm + Split Conformal 90% PI):")
    print(summ[["model", "overall_rmse_deg", "stroke_rmse_deg", "healthy_rmse_deg", "vel_r", "cov90_pct", "holm_p_rmse_2s", "holm_p_vel_r_2s"]].to_string(index=False))
    print(f"Stage 2A completed in {time.perf_counter() - t0:.1f}s")


def run_stage2b(causal_cache_path: Path, res_dir: Path) -> None:
    t0 = time.perf_counter()
    bundle = _bundle(causal_cache_path)
    dev = _device()
    df, summ = run_module2_ablation(bundle["raw_data"], bundle["meta"], seeds=(42, 123, 2026), device=dev)
    if set(summ["variant"]) != set(ABLATION_SPECS) or len(summ) != 6:
        raise ValueError("Incomplete ablation")
    df["run_fingerprint"] = _fingerprint(causal_cache_path, dev)
    _write_csv(df, res_dir / "module2_ablation_per_seed.csv")
    summ.to_csv(res_dir / "module2_ablation_summary.csv", index=False)
    print("\nOnline Causal (sosfilt) Module 2 Ablation Summary:")
    print(summ.to_string(index=False))
    print(f"Stage 2B completed in {time.perf_counter() - t0:.1f}s")


def _write_csv(frame, path):
    tmp = path.with_suffix(".csv.tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def _fingerprint(cache_path, dev):
    digest = hashlib.sha256(f"{dev}:{torch.__version__}".encode())
    package = Path(__file__).resolve().parents[1]
    for path in (cache_path, Path(__file__), package / "causal_kinematic_decoder.py",
                 package / "neuromechanical_model.py", package / "dataset_loader.py"):
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _loto_part(cache_path, res_dir, part, models):
    bundle = _bundle(cache_path)
    dev = _device()
    token = _fingerprint(cache_path, dev)
    folder = res_dir / ".loto" / token
    folder.mkdir(parents=True, exist_ok=True)
    seeds = (42, 123, 2026)
    chunks = []
    for sid, trials in sorted(bundle["raw_data"].items()):
        if bundle["meta"][sid]["group"] != "Stroke_Paretic":
            continue
        checkpoint = folder / f"part{part}_{sid}.csv"
        if checkpoint.is_file():
            print(f"Resuming LOTO part {part}, loading {sid}", flush=True)
            frame = pd.read_csv(checkpoint)
        else:
            frame = run_loto_ood_subset({sid: trials}, bundle["meta"], model_names=models,
                                        seeds=seeds, device=dev)
            frame["run_fingerprint"] = token
        expected = {(sid, t["task_idx"], sd, m) for t in trials for sd in seeds for m in models}
        keys = ["subject", "held_task", "seed", "model"]
        if (len(frame) != len(expected) or set(frame[keys].itertuples(index=False, name=None)) != expected
                or set(frame["run_fingerprint"]) != {token}):
            raise ValueError(f"Incomplete LOTO checkpoint {checkpoint}")
        if not checkpoint.is_file():
            _write_csv(frame, checkpoint)
        chunks.append(frame)
    if not chunks:
        raise ValueError("No stroke subjects for LOTO")
    current = pd.concat(chunks, ignore_index=True)
    _write_csv(current, res_dir / f"module2_loto_part{part}.csv")
    other_path = res_dir / f"module2_loto_part{3 - part}.csv"
    other = pd.read_csv(other_path) if other_path.exists() else None
    if other is None or "run_fingerprint" not in other or set(other["run_fingerprint"]) != {token}:
        print(f"LOTO part {part} saved. Run stage2c_p{3 - part} with the same data/code to merge.", flush=True)
        return
    full = pd.concat([current, other], ignore_index=True).sort_values(keys)
    counts = full.groupby(keys[:-1])["model"].agg(set)
    if (full.duplicated(keys).any() or len(counts) != len(current) // len(models)
            or any(group != set(MODEL_SPECS) for group in counts)):
        raise ValueError("LOTO parts do not contain the same folds and all seven models")
    summ = summarize_loto_ood(full)
    _write_csv(full, res_dir / "module2_loto_ood_per_seed.csv")
    _write_csv(summ, res_dir / "module2_loto_ood_summary.csv")
    print(summ.to_string(index=False), flush=True)


def run_stage2c_part1(causal_cache_path: Path, res_dir: Path) -> None:
    _loto_part(causal_cache_path, res_dir, 1, ["Pure_Physics_ODE", "Ridge_EMG", "Causal_LSTM", "Causal_GRU"])


def run_stage2c_part2(causal_cache_path: Path, res_dir: Path) -> None:
    _loto_part(causal_cache_path, res_dir, 2, ["Causal_Transformer", "Causal_TCN", "Hybrid_PINN_NMS"])


def run_stage2d_sensitivity(figshare_dir: Path, res_dir: Path, causal_cache_path: Path, offline_cache_path: Path) -> None:
    t0 = time.perf_counter()
    dev = _device()
    b_off = load_or_build_cache(figshare_dir, offline_cache_path, causal_emg=False)
    df_off, s_off = run_offline_filtfilt_sensitivity(b_off["raw_data"], b_off["meta"], seeds=(42, 123, 2026), device=dev)
    df_off.to_csv(res_dir / "module2_offline_filtfilt_per_seed.csv", index=False)
    s_off.to_csv(res_dir / "module2_offline_filtfilt_summary.csv", index=False)
    print("\nSensitivity A — Offline SENIAM filtfilt vs Causal Mainline:")
    print(s_off.to_string(index=False))

    del b_off
    b_cau = load_or_build_cache(figshare_dir, causal_cache_path, causal_emg=True)
    df_bl, s_bl = run_blind_no_theta0_sensitivity(b_cau["raw_data"], b_cau["meta"], seeds=(42, 123, 2026), device=dev)
    df_bl.to_csv(res_dir / "module2_blind_no_theta0_per_seed.csv", index=False)
    s_bl.to_csv(res_dir / "module2_blind_no_theta0_summary.csv", index=False)
    print("\nSensitivity B — Pure-sEMG Blind Prediction (ZERO test theta_0):")
    print(s_bl.to_string(index=False))

    b_off = read_cache(offline_cache_path, causal_emg=False)
    df_c2z, s_c2z = run_causal_to_zerophase_target_eval(b_cau["raw_data"], b_off["raw_data"], b_cau["meta"], seeds=(42, 123, 2026), device=dev)
    df_c2z.to_csv(res_dir / "module2_causal_to_zerophase_per_seed.csv", index=False)
    s_c2z.to_csv(res_dir / "module2_causal_to_zerophase_summary.csv", index=False)
    print("\nSensitivity C — Causal-EMG to Unshifted Zero-Phase Target & Target Lag:")
    print(s_c2z.to_string(index=False))

    gd_df = compute_causal_filter_group_delay()
    gd_df.to_csv(res_dir / "module2_filter_group_delay.csv", index=False)
    print("\nCausal 4th-Order 6 Hz Butterworth Group Delay (ms):")
    print(gd_df.to_string(index=False))

    del b_cau, b_off
    lat_df = benchmark_cpu_b1_streaming_latency()
    lat_df.to_csv(res_dir / "module2_cpu_b1_latency.csv", index=False)
    print("\nEstimated CPU cost (batch=1, rolling window and proxy ODE step):")
    print(lat_df.to_string(index=False))
    print(f"Stage 2D completed in {time.perf_counter() - t0:.1f}s")
