"""Control layer: matched closed-loop protocols, mismatch, and slacking recovery."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from stroke_hand_twin.exoglove_control_sim import (
    build_stroke_profiles,
    run_decoder_in_loop_benchmark,
    run_dose_matched_microrest_benchmark,
    run_dual_state_and_sweet_spots,
    run_matched_protocol_benchmark,
    run_plant_mismatch_stress_suite,
    run_single_factor_calibration_decomp,
    run_slacking_recovery_stress,
    run_ti_weight_sensitivity,
)


def run_stage3(res_dir: Path) -> None:
    t0 = time.perf_counter()
    bio_df = pd.read_csv(res_dir / "module2_4d_biomarkers.csv")
    profiles = build_stroke_profiles(bio_df)

    fixed = pd.read_csv(res_dir / "module2_loro_per_seed.csv")
    ood = pd.read_csv(res_dir / "module2_loto_ood_per_seed.csv")
    for table in (fixed, ood):
        if ("run_fingerprint" not in table or table["run_fingerprint"].isna().any()
                or table["run_fingerprint"].nunique() != 1):
            raise ValueError("Stage3 requires fresh stage2a and both stage2c parts")
    token = fixed["run_fingerprint"].iloc[0]
    if ood["run_fingerprint"].iloc[0] != token:
        raise ValueError("Mismatched fixed temporal hold-out and LOTO runs")
    for part in (1, 2):
        path = res_dir / f"module2_loto_part{part}.csv"
        if path.exists() and set(pd.read_csv(path, usecols=["run_fingerprint"])["run_fingerprint"]) != {token}:
            raise ValueError("LOTO merge is stale. Complete both stage2c parts.")
    dil_df, dil_sum = run_decoder_in_loop_benchmark(profiles, fixed, ood)
    dil_df["run_fingerprint"] = token
    dil_df.to_csv(res_dir / "module3_decoder_in_loop_runs.csv", index=False)
    dil_sum.to_csv(res_dir / "module3_decoder_in_loop_summary.csv", index=False)
    print("\nModule 2 to Module 3, empirical decoder error replay", flush=True)
    print(dil_sum.to_string(index=False), flush=True)

    m3_df, m3_sum = run_matched_protocol_benchmark(profiles, seeds=(0, 1, 2, 3, 4))
    m3_df.to_csv(res_dir / "module3_matched_7variant_runs.csv", index=False)
    m3_sum.to_csv(res_dir / "module3_matched_7variant_summary.csv", index=False)
    print("\nModule 3 Matched 9-Protocol In-Silico Evaluation (Fair Speed-Matched Comparators):")
    print(m3_sum[["protocol", "TI_mean", "TI_unclipped_mean", "rom_pct", "active_effort", "peak_spast_Nm", "peak_fatigue", "slacking_pct", "n_zero_var_subjects", "median_diff_vs_P4", "n_profiles_P4_better"]].to_string(index=False))

    dec_df, dec_sum = run_single_factor_calibration_decomp(profiles, seeds=(0, 1, 2, 3, 4))
    dec_df.to_csv(res_dir / "module3_single_factor_decomp_runs.csv", index=False)
    dec_sum.to_csv(res_dir / "module3_single_factor_decomp_summary.csv", index=False)
    print("\nModule 3 Single-Factor Calibration Decomposition:")
    print(dec_sum[["protocol", "P_ff_mean_kPa", "v_ctrl_th_mean_dps", "TI_mean", "active_effort", "peak_spast_Nm", "peak_fatigue", "sparc", "n_profiles_P4_smoother"]].to_string(index=False))

    obs, ss_df = run_dual_state_and_sweet_spots(profiles)
    (res_dir / "module3_dual_state_observer.json").write_text(json.dumps(obs), encoding="utf-8")
    ss_df.to_csv(res_dir / "module3_sweet_spots.csv", index=False)
    print(f"\nObserver Demo (Fig 8): F_err={obs['F_rate_mismatch_pct']:+.1f}%, peak_slk={obs['peak_slacking']:.3f}, peak_spast={obs['peak_spast_Nm']:.4f} N*m")

    mis_df, mis_sum = run_plant_mismatch_stress_suite(profiles, seeds=(0, 1, 2, 3, 4))
    mis_df.to_csv(res_dir / "module3_plant_mismatch_runs.csv", index=False)
    mis_sum.to_csv(res_dir / "module3_plant_mismatch_summary.csv", index=False)
    print("\nPlant-Model Mismatch Stress Summary (incl. Fair Speed-Matched Comparators):")
    print(mis_sum[["regime", "protocol", "TI_mean", "peak_spast_Nm", "peak_fatigue", "median_diff_vs_P4", "n_profiles_P4_better"]].to_string(index=False))

    sens_df, sens_meta = run_ti_weight_sensitivity(m3_df, n_draws=200, perturb_pct=0.30, thresh_perturb_pct=0.20)
    sens_df.to_csv(res_dir / "module3_ti_weight_sensitivity.csv", index=False)
    (res_dir / "module3_ti_weight_sensitivity_summary.json").write_text(json.dumps(sens_meta, indent=2), encoding="utf-8")
    print("\n200-Draw Joint Weight + Threshold TI Sensitivity:", json.dumps(sens_meta, indent=2))

    slk_df, slk_sum, slk_cyc = run_slacking_recovery_stress(profiles, seeds=(0, 1, 2, 3, 4), init_p_floor=115.0)
    slk_df.to_csv(res_dir / "module3_slacking_recovery_runs.csv", index=False)
    slk_sum.to_csv(res_dir / "module3_slacking_recovery_summary.csv", index=False)
    slk_cyc.to_csv(res_dir / "module3_slacking_recovery_cycles.csv", index=False)
    print("\nSteady-State Slacking Recovery (115 kPa Floor):")
    print(slk_sum.to_string(index=False))

    dose_df, dose_sum = run_dose_matched_microrest_benchmark(profiles, target_active_cycles=14, seeds=(0, 1, 2, 3, 4))
    dose_df["run_fingerprint"] = token
    dose_df.to_csv(res_dir / "module3_dose_matched_runs.csv", index=False)
    dose_sum.to_csv(res_dir / "module3_dose_matched_summary.csv", index=False)
    print("\nModule 3 Dose-Matched 14-Active-Cycle Micro-Rest Summary:")
    print(dose_sum[["condition", "n_active_cycles", "n_rest_cycles", "session_duration_s", "TI_mean", "active_effort", "work_per_active_cycle_j", "peak_fatigue"]].to_string(index=False))

    print(f"Stage 3 completed in {time.perf_counter() - t0:.1f}s")
