"""Decoding layer: causal LORO, ablation, LOTO, and the sensitivity suite."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from stroke_hand_twin.causal_kinematic_decoder import (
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
from stroke_hand_twin.layers.data import load_or_build_cache


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _bundle(cache_path: Path):
    return torch.load(cache_path, weights_only=False)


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
    df.to_csv(res_dir / "module2_loro_per_seed.csv", index=False)
    summ.to_csv(res_dir / "module2_loro_summary.csv", index=False)
    stratified_hybrid_contrasts(df).to_csv(res_dir / "module2_loro_stratified.csv", index=False)
    (res_dir / "module2_example_stroke_trace.json").write_text(json.dumps(ex), encoding="utf-8")
    print("\nOnline Causal (sosfilt) 7-Model LORO Summary (Two-Sided Holm + Split Conformal 90% PI):")
    print(summ[["model", "overall_rmse_deg", "stroke_rmse_deg", "healthy_rmse_deg", "vel_r", "cov90_pct", "holm_p_rmse_2s", "holm_p_vel_r_2s"]].to_string(index=False))
    print(f"Stage 2A completed in {time.perf_counter() - t0:.1f}s")


def run_stage2b(causal_cache_path: Path, res_dir: Path) -> None:
    t0 = time.perf_counter()
    bundle = _bundle(causal_cache_path)
    dev = _device()
    df, summ = run_module2_ablation(bundle["raw_data"], bundle["meta"], seeds=(42, 123, 2026), device=dev)
    df.to_csv(res_dir / "module2_ablation_per_seed.csv", index=False)
    summ.to_csv(res_dir / "module2_ablation_summary.csv", index=False)
    print("\nOnline Causal (sosfilt) Module 2 Ablation Summary:")
    print(summ.to_string(index=False))
    print(f"Stage 2B completed in {time.perf_counter() - t0:.1f}s")


def run_stage2c_part1(causal_cache_path: Path, res_dir: Path) -> None:
    t0 = time.perf_counter()
    bundle = _bundle(causal_cache_path)
    dev = _device()
    df1 = run_loto_ood_subset(
        bundle["raw_data"], bundle["meta"],
        model_names=["Pure_Physics_ODE", "Ridge_EMG", "Causal_LSTM", "Causal_GRU"],
        seeds=(42, 123, 2026), device=dev,
    )
    df1.to_csv(res_dir / "module2_loto_part1.csv", index=False)
    print(f"Stage 2C Part 1 completed in {time.perf_counter() - t0:.1f}s ({len(df1)} rows)")


def run_stage2c_part2(causal_cache_path: Path, res_dir: Path) -> None:
    t0 = time.perf_counter()
    bundle = _bundle(causal_cache_path)
    dev = _device()
    df2 = run_loto_ood_subset(
        bundle["raw_data"], bundle["meta"],
        model_names=["Causal_Transformer", "Causal_TCN", "Hybrid_PINN_NMS"],
        seeds=(42, 123, 2026), device=dev,
    )
    df2.to_csv(res_dir / "module2_loto_part2.csv", index=False)
    df1 = pd.read_csv(res_dir / "module2_loto_part1.csv")
    full = pd.concat([df1, df2], ignore_index=True)
    full.to_csv(res_dir / "module2_loto_ood_per_seed.csv", index=False)
    summ = summarize_loto_ood(full)
    summ.to_csv(res_dir / "module2_loto_ood_summary.csv", index=False)
    print("\nOnline Causal (sosfilt) Stroke LOTO OOD Summary:")
    print(summ.to_string(index=False))
    print(f"Stage 2C Part 2 completed in {time.perf_counter() - t0:.1f}s")


def run_stage2d_sensitivity(figshare_dir: Path, res_dir: Path, causal_cache_path: Path, offline_cache_path: Path) -> None:
    t0 = time.perf_counter()
    dev = _device()
    b_off = load_or_build_cache(figshare_dir, offline_cache_path, causal_emg=False)
    df_off, s_off = run_offline_filtfilt_sensitivity(b_off["raw_data"], b_off["meta"], seeds=(42, 123, 2026), device=dev)
    df_off.to_csv(res_dir / "module2_offline_filtfilt_per_seed.csv", index=False)
    s_off.to_csv(res_dir / "module2_offline_filtfilt_summary.csv", index=False)
    print("\nSensitivity A — Offline SENIAM filtfilt vs Causal Mainline:")
    print(s_off.to_string(index=False))

    b_cau = load_or_build_cache(figshare_dir, causal_cache_path, causal_emg=True)
    df_bl, s_bl = run_blind_no_theta0_sensitivity(b_cau["raw_data"], b_cau["meta"], seeds=(42, 123, 2026), device=dev)
    df_bl.to_csv(res_dir / "module2_blind_no_theta0_per_seed.csv", index=False)
    s_bl.to_csv(res_dir / "module2_blind_no_theta0_summary.csv", index=False)
    print("\nSensitivity B — Pure-sEMG Blind Prediction (ZERO test theta_0):")
    print(s_bl.to_string(index=False))

    df_c2z, s_c2z = run_causal_to_zerophase_target_eval(b_cau["raw_data"], b_off["raw_data"], b_cau["meta"], seeds=(42, 123, 2026), device=dev)
    df_c2z.to_csv(res_dir / "module2_causal_to_zerophase_per_seed.csv", index=False)
    s_c2z.to_csv(res_dir / "module2_causal_to_zerophase_summary.csv", index=False)
    print("\nSensitivity C — Causal-EMG to Unshifted Zero-Phase Target & Target Lag:")
    print(s_c2z.to_string(index=False))

    gd_df = compute_causal_filter_group_delay()
    gd_df.to_csv(res_dir / "module2_filter_group_delay.csv", index=False)
    print("\nCausal 4th-Order 6 Hz Butterworth Group Delay (ms):")
    print(gd_df.to_string(index=False))

    lat_df = benchmark_cpu_b1_streaming_latency()
    lat_df.to_csv(res_dir / "module2_cpu_b1_latency.csv", index=False)
    print("\nEnd-to-End Single-Frame (batch=1) CPU Streaming Latency:")
    print(lat_df.to_string(index=False))
    print(f"Stage 2D completed in {time.perf_counter() - t0:.1f}s")
