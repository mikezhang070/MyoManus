"""Control layer: matched closed-loop protocols, mismatch, and slacking recovery."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from stroke_hand_twin.dataset_loader import compute_causal_filter_group_delay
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

    loro_p = res_dir / "module2_loro_per_seed.csv"
    loto_p = res_dir / "module2_loto_ood_per_seed.csv"
    if loro_p.is_file() and loto_p.is_file():
        dil_df, dil_sum = run_decoder_in_loop_benchmark(profiles, pd.read_csv(loro_p), pd.read_csv(loto_p), seeds=(0, 1, 2, 3, 4))
        dil_df.to_csv(res_dir / "module3_decoder_in_loop_runs.csv", index=False)
        dil_sum.to_csv(res_dir / "module3_decoder_in_loop_summary.csv", index=False)
        print("\nModule 2 -> Module 3 Decoder-in-the-Loop Summary:")
        print(dil_sum[["condition", "injected_rmse_mean_deg", "TI_mean", "peak_spast_Nm", "peak_fatigue", "n_either_breach", "sparc"]].to_string(index=False))

    dose_df, dose_sum = run_dose_matched_microrest_benchmark(profiles, target_active_cycles=14, seeds=(0, 1, 2, 3, 4))
    dose_df.to_csv(res_dir / "module3_dose_matched_runs.csv", index=False)
    dose_sum.to_csv(res_dir / "module3_dose_matched_summary.csv", index=False)
    print("\nModule 3 Dose-Matched 14-Active-Cycle Micro-Rest Summary:")
    print(dose_sum[["condition", "n_active_cycles", "n_rest_cycles", "session_duration_s", "TI_mean", "active_effort", "work_per_active_cycle_j", "peak_fatigue"]].to_string(index=False))

    gd_df = compute_causal_filter_group_delay()
    gd_df.to_csv(res_dir / "module2_filter_group_delay.csv", index=False)
    print("\nCausal 4th-Order 6 Hz Butterworth Group Delay (ms):")
    print(gd_df.to_string(index=False))

    print(f"Stage 3 completed in {time.perf_counter() - t0:.1f}s")
