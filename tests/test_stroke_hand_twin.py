"""Lightweight CPU-Only Verification & Regression Suite for the Stroke Hand Digital Twin.

Verifies:
  1. Strictly causal online `sosfilt` EMG front-end (`atol=1e-12`)
  2. Strictly train-only EMG normalization invariance (`atol=1e-12`)
  3. Subject-level Module 1 statistical aggregation (zero trial-level pseudo-replication)
  4. Strict mathematical causality across all 4 neural backbones (`atol=1e-5`) + pure-sEMG blind forward path
  5. Within-group & pooled 4D surrogate construct validity + complete E2E CPU `batch=1` streaming latency (<40 ms)
  6. Regression invariants of the in-silico simulator (design sanity check, NOT empirical clinical proof)
"""
from __future__ import annotations

import json
import sys
import pytest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stroke_hand_twin.dataset_loader import compute_causal_filter_group_delay, emg_envelope_25hz, fit_apply_train_only_scaling
from stroke_hand_twin.trait_state_observability import summarize_figshare_subject_level
from stroke_hand_twin.causal_kinematic_decoder import (
    ABLATION_SPECS,
    MODEL_SPECS,
    _replay_trace,
    _velocity_lag_ms,
    run_causal_to_zerophase_target_eval,
    assert_model_strictly_causal,
    benchmark_cpu_b1_streaming_latency,
    build_backbone,
    make_batch_tensors,
    prepare_train_calib,
)
from stroke_hand_twin.neuromechanical_model import (
    anchor_4d_biomarkers,
    extract_raw_limb_physiology,
    fit_physics_core_convex,
    simulate_physics_batch,
    validate_4d_biomarker_construct_validity,
)
from stroke_hand_twin.exoglove_control_sim import (
    run_decoder_in_loop_benchmark,
    run_dose_matched_microrest_benchmark,
    run_matched_protocol_benchmark,
    run_plant_mismatch_stress_suite,
    run_single_factor_calibration_decomp,
    run_slacking_recovery_stress,
    run_ti_weight_sensitivity,
    simulate_clinical_session,
)


def _synth_trial(seed: int, rep_idx: int, scale: float = 1.0, is_stroke: bool = False):
    rng = np.random.default_rng(seed)
    L = 60
    t = np.linspace(0, 2.4, L)
    u12 = np.abs(rng.normal(0.3, 0.15, size=(L, 12))).astype(np.float32) * scale
    if is_stroke:
        u12[:, 7:9] *= 0.45
        u12[:, 5:7] *= 1.45
    theta = (15.0 + (20.0 if is_stroke else 40.0) * np.sin(np.pi * t / 2.4) ** 2).astype(np.float32)
    return {
        "subject": "ST_SYN" if is_stroke else "HS_SYN",
        "group": "Stroke_Paretic" if is_stroke else "Healthy",
        "is_stroke": is_stroke, "L_CA": 3 if is_stroke else 6,
        "task_idx": 1, "rep_idx": rep_idx,
        "u12_raw": u12, "theta": theta,
    }


def test_causal_sosfilt_emg_frontend():
    """Mutating raw 1000 Hz sEMG at t >= t_split MUST produce ZERO change (atol=1e-12) in causal 25 Hz envelope for t < t_split."""
    rng = np.random.default_rng(7)
    raw1 = rng.normal(0.0, 1.0, size=(12, 4000))
    raw2 = raw1.copy()
    raw2[:, 2000:] += 50.0 * rng.normal(0.0, 1.0, size=(12, 2000))

    env1 = emg_envelope_25hz(raw1, fs_e=1000.0, fs_out=25.0, causal=True)
    env2 = emg_envelope_25hz(raw2, fs_e=1000.0, fs_out=25.0, causal=True)
    max_diff = float(np.max(np.abs(env1[:, :50] - env2[:, :50])))
    assert max_diff <= 1e-12, f"Causal sosfilt front-end leaked future EMG: max_diff={max_diff}"


def test_zero_test_leakage_normalization():
    """Mutating held-out test trials by 1000x MUST NOT alter train scaling or train features by even 1e-12."""
    tr = [_synth_trial(10 + r, r) for r in (1, 2, 3)]
    te_a = [_synth_trial(20 + r, r, scale=1.0) for r in (4, 5)]
    te_b = [_synth_trial(20 + r, r, scale=1000.0) for r in (4, 5)]

    tr_sa, _, p95_a = fit_apply_train_only_scaling(tr, te_a)
    tr_sb, _, p95_b = fit_apply_train_only_scaling(tr, te_b)

    assert np.allclose(p95_a, p95_b, atol=1e-12), "Test data leaked into ch_p95!"
    for a, b in zip(tr_sa, tr_sb):
        assert np.allclose(a["u12"], b["u12"], atol=1e-12)
        assert np.allclose(a["a_ext"], b["a_ext"], atol=1e-12)


def test_calibration_split_keeps_repetitions_disjoint():
    """Learning-rate selection, conformal calibration, and the final fit must use different repetitions."""
    raw = [_synth_trial(10 + rep, rep, is_stroke=True) for rep in (1, 2, 3, 4, 5)]
    train = [t for t in raw if t["rep_idx"] <= 3]
    test = [t for t in raw if t["rep_idx"] >= 4]
    final_s, _, cal_s, _, test_s, _, sel_pack = prepare_train_calib(train, test)
    assert {int(t["rep_idx"]) for t in final_s} == {1, 2}
    assert {int(t["rep_idx"]) for t in cal_s} == {3}
    assert {int(t["rep_idx"]) for t in test_s} == {4, 5}
    core_s, sel_s, _, _ = sel_pack
    assert {int(t["rep_idx"]) for t in core_s} == {1}
    assert {int(t["rep_idx"]) for t in sel_s} == {2}


def test_module1_subject_level_stats():
    """Module 1 discrimination must operate strictly at N=10 vs N=10 subject means (not inflated by repeated trials)."""
    rows = []
    for s_idx in range(10):
        for r in range(10):
            noise = 0.001 * ((r % 3) - 1)
            sv = 0.002 * s_idx
            rows.append({
                "subject": f"HS{s_idx:02d}", "is_stroke": 0, "L_CA": 6, "task_idx": 1 + (r % 2),
                "spatial_entropy": 0.9 + sv + noise, "top3_muscle_frac": 0.4 + sv + noise, "distal_prox_ratio": 0.5 + sv + noise,
                "ext_flex_ratio": 0.8 + 0.01 * s_idx + noise, "ext_rms_norm": 0.5 + sv + noise, "hand_rom_deg": 40.0 + sv + noise,
                "wrist_rom_deg": 20.0 + sv + noise, "hand_peak_vel_dps": 50.0 + sv + noise,
            })
            rows.append({
                "subject": f"ST{s_idx:02d}", "is_stroke": 1, "L_CA": 3 + (s_idx % 3), "task_idx": 1 + (r % 2),
                "spatial_entropy": 0.8 + sv + noise, "top3_muscle_frac": 0.5 + sv + noise, "distal_prox_ratio": 0.5 + sv + noise,
                "ext_flex_ratio": 0.5 + 0.01 * s_idx + noise, "ext_rms_norm": 0.5 + sv + noise, "hand_rom_deg": 35.0 + sv + noise,
                "wrist_rom_deg": 20.0 + sv + noise, "hand_peak_vel_dps": 45.0 + sv + noise,
            })
    df_s, _ = summarize_figshare_subject_level(pd.DataFrame(rows))
    p_ef = float(df_s.loc[df_s["feature"] == "ext_flex_ratio", "mannwhitney_p"].iloc[0])
    # Exact two-sided Mann-Whitney p for completely separated N=10 vs N=10 is 2/C(20,10)=1.08e-5 (never 1e-50!)
    assert p_ef > 1e-5, f"Subject-level test unexpectedly hyper-significant (pseudo-replication?): p={p_ef}"


def test_all_neural_backbones_strictly_causal_and_blind_mode():
    """All 4 neural architectures are strictly causal (atol=1e-5) and support blind zero-theta0 rollout."""
    for arch in ("lstm", "gru", "transformer", "tcn"):
        m = build_backbone(arch, in_dim=19)
        diff = assert_model_strictly_causal(m, in_dim=19, seq_len=48, t_split=24, atol=1e-5)
        assert diff <= 1e-5, f"{arch} violated strict causality: {diff}"

    # Verify use_init_theta=False never reads test theta[0]
    tr = _synth_trial(1, 4, is_stroke=True)
    tr_b = {**tr, "theta": tr["theta"].copy()}
    tr_b["theta"][0] = 999.0
    trs_a, _, _ = fit_apply_train_only_scaling([tr], [tr])
    trs_b, _, _ = fit_apply_train_only_scaling([tr_b], [tr_b])
    p = fit_physics_core_convex(trs_a)
    ph_a = simulate_physics_batch(trs_a, p, init_theta_override=12.0)
    ph_b = simulate_physics_batch(trs_b, p, init_theta_override=12.0)
    Xa, *_ = make_batch_tensors(trs_a, ph_a, use_init_theta=False, train_theta_mean=12.0)
    Xb, *_ = make_batch_tensors(trs_b, ph_b, use_init_theta=False, train_theta_mean=12.0)
    assert torch.allclose(Xa, Xb, atol=1e-12), "Test theta[0] leaked into blind mode!"


def test_convex_physics_construct_validity_and_e2e_latency():
    """Within-group ICCs, stroke-only L-CA, and complete E2E CPU latency (<40 ms budget) execute cleanly."""
    raw_data, meta, rows = {}, {}, []
    for i in range(6):
        is_st = i >= 3
        sid = f"ST0{i - 2}" if is_st else f"HS0{i + 1}"
        trs = [_synth_trial(100 * i + r, r, is_stroke=is_st) for r in (1, 2, 3, 4, 5)]
        raw_data[sid] = trs
        meta[sid] = {"subject": sid, "group": "Stroke_Paretic" if is_st else "Healthy", "L_CA": (3 + (i - 3)) if is_st else 6}
        tr_s, _, _ = fit_apply_train_only_scaling(trs[:3], trs[3:])
        p = fit_physics_core_convex(tr_s)
        roll = simulate_physics_batch(tr_s, p)
        assert len(roll) == 3 and np.all(np.isfinite(roll[0]["theta"]))
        rows.append(extract_raw_limb_physiology(tr_s, p, meta[sid]))

    bio_df = anchor_4d_biomarkers(rows)
    assert "dominant_bottleneck" not in bio_df.columns
    val_df = validate_4d_biomarker_construct_validity(raw_data, meta, bio_df)
    assert len(val_df) == 4
    for col in ("split_half_ICC1_healthy", "split_half_ICC1_stroke", "spearman_rho_L_CA_stroke"):
        assert col in val_df.columns and np.all(np.isfinite(val_df[col]))

    lat = benchmark_cpu_b1_streaming_latency(n_runs=5)
    assert bool(lat["meets_realtime_budget"].all()), f"Exceeded 25 Hz budget:\n{lat}"


def test_mismatch_sensitivity_and_slacking_invariants():
    """Software regression test of in-silico simulator design invariants (NOT empirical clinical proof)."""
    profiles = [
        {"subject": f"ST0{i+1}", "L_CA": 3 + (i % 3), "alpha_ext": 0.45 + 0.08 * i, "beta_coact": 0.55 - 0.04 * i,
         "gamma_spast": 0.85 - 0.08 * i, "K_pass": 1.35 - 0.08 * i}
        for i in range(5)
    ]
    m3_df, m3_sum = run_matched_protocol_benchmark(profiles, seeds=(0, 1))
    assert "P3_SafeSpeed_AAN" in set(m3_sum["protocol"])
    assert "Abl2_MatchedSpeed" in set(m3_sum["protocol"])
    assert "TI_unclipped_mean" in m3_sum.columns
    assert "wilcoxon_p_vs_P4" not in m3_sum.columns

    _, mis_sum = run_plant_mismatch_stress_suite(profiles[:3], seeds=(0,))
    assert "Abl2_MatchedSpeed" in set(mis_sum["protocol"])

    _, sens_meta = run_ti_weight_sensitivity(m3_df, n_draws=20)
    assert np.isfinite(sens_meta["P4_rank1_win_rate_pct"])

    p4_t = m3_df.loc[m3_df["protocol"] == "P4_FS_AAN_Twin", ["subject", "T_ext_s"]]
    matched_t = m3_df.loc[m3_df["protocol"] == "Abl2_MatchedSpeed", ["subject", "T_ext_s"]]
    joined = p4_t.merge(matched_t, on="subject", suffixes=("_p4", "_matched"))
    assert np.allclose(joined["T_ext_s_p4"], joined["T_ext_s_matched"])

    _, slk_sum, _ = run_slacking_recovery_stress(
        [{"subject": f"SLK0{i+1}", "L_CA": 4, "alpha_ext": 0.55 + 0.05 * i, "beta_coact": 0.45,
          "gamma_spast": 0.50 + 0.05 * i, "K_pass": 0.78 - 0.04 * i} for i in range(3)],
        seeds=(0,), init_p_floor=115.0,
    )
    p4_slk = float(slk_sum.loc[slk_sum["protocol"] == "P4_FS_AAN_Twin", "ss_slacking_pct"].iloc[0])
    a4_slk = float(slk_sum.loc[slk_sum["protocol"] == "Abl4_wo_SlackingAdapt", "ss_slacking_pct"].iloc[0])
    assert 0.0 <= p4_slk < a4_slk and a4_slk > 10.0, f"Expected strict Abl4 slacking > 10% and > P4, got P4={p4_slk}, Abl4={a4_slk}"

    # Hard-stop velocity clamping guard: pinned 0 deg contact must not inflate active mechanical work
    hi_p = simulate_clinical_session(profiles[0], "P4_FS_AAN_Twin", seed=0, n_cycles=4, custom_speed_dps=45.0, custom_pressure_kpa=125.0, return_trace=True)
    th_tr = np.asarray(hi_p["trace"]["theta"], float)
    assert np.all((th_tr >= 0.0) & (th_tr <= 85.0)) and np.any(th_tr <= 1e-6)
    p4_work = float(m3_sum.loc[m3_sum["protocol"] == "P4_FS_AAN_Twin", "active_effort"].iloc[0])
    ms_work = float(m3_sum.loc[m3_sum["protocol"] == "Abl2_MatchedSpeed", "active_effort"].iloc[0])
    assert abs(ms_work - p4_work) < 0.25, f"Unexpected hard-stop phantom work gap: ms={ms_work}, p4={p4_work}"

    # Single-factor calibration decomposition invariants
    dec_df, dec_sum = run_single_factor_calibration_decomp(profiles[:3], seeds=(0,))
    expected_dec = {"Abl2_wo_4D_TwinCalib", "Abl2_MatchedSpeed", "Abl2_OnlyPopPff", "Abl2_OnlyPopVth", "P4_FS_AAN_Twin"}
    assert set(dec_sum["protocol"]) == expected_dec
    p4_tex = dec_df.loc[dec_df["protocol"] == "P4_FS_AAN_Twin", ["subject", "T_ext_s"]]
    for cmp_p in ("Abl2_MatchedSpeed", "Abl2_OnlyPopPff", "Abl2_OnlyPopVth"):
        mrg = p4_tex.merge(dec_df.loc[dec_df["protocol"] == cmp_p, ["subject", "T_ext_s"]], on="subject", suffixes=("_p4", "_cmp"))
        assert np.allclose(mrg["T_ext_s_p4"], mrg["T_ext_s_cmp"])


def test_decoder_in_loop_dose_matched_and_filter_group_delay(tmp_path, monkeypatch):
    """Verify Module 2->3 decoder-in-the-loop feedback, dose-matched 14-active-cycle micro-rests, and filter group delay."""
    gd_df = compute_causal_filter_group_delay()
    sub_gd = gd_df[gd_df["freq_hz"] <= 3.0]["emg_6hz_lp_group_delay_ms"]
    assert float(sub_gd.min()) > 65.0 and float(sub_gd.max()) < 85.0

    profiles = [
        {"subject": f"ST0{i+1}", "L_CA": 4, "alpha_ext": 0.85, "beta_coact": 0.30, "gamma_spast": 0.50, "K_pass": 0.98}
        for i in range(2)
    ]
    loro_syn = pd.DataFrame([
        {"subject": p["subject"], "group": "Stroke_Paretic", "seed": 42, "model": "Hybrid_PINN_NMS", "rmse_deg": 4.8, "q90_err_deg": 8.0,
         "replay_25hz_json": json.dumps([[[4.8, 9.0], [-4.8, 9.0]]])}
        for p in profiles
    ])
    loto_syn = pd.DataFrame([
        {"subject": p["subject"], "held_task": 1, "seed": 42, "model": "Hybrid_PINN_NMS", "rmse_deg": 8.8, "q90_err_deg": 14.5,
         "replay_25hz_json": json.dumps([[[8.8, 16.0], [-8.8, 16.0]]])}
        for p in profiles
    ])
    dil_df, dil_sum = run_decoder_in_loop_benchmark(profiles, loro_syn, loto_syn, seeds=(0,))
    assert len(dil_sum) == 5 and np.all(np.isfinite(dil_sum["TI_mean"]))
    assert dil_df.decoder_updates.eq(2275).all()
    assert dil_df.loc[dil_df.condition == "Ideal_Feedback", "injected_rmse_deg"].eq(0).all()
    assert np.all(dil_df["injected_rmse_deg"] >= 0.0)

    for name, rmse, hw in (("Decoder_InLoop_LORO", 4.8, 9.0), ("Decoder_InLoop_LOTO_OOD", 8.8, 16.0)):
        pair = dil_df[dil_df.condition.isin([name, name + "_PIGuard"])]
        assert len(pair) == 2 * len(profiles)
        assert set(pair.pi_guard) == {0, 1}
        assert np.allclose(pair.injected_rmse_deg, rmse)
        assert np.allclose(pair.pi_halfwidth_deg, hw)
        assert pair.decoder_updates.eq(14 * 6.5 * 25).all()
    for invalid in (loto_syn.iloc[:1], pd.concat([loto_syn, loto_syn]),
                    loto_syn.drop(columns="replay_25hz_json"), loto_syn.assign(rmse_deg=np.nan)):
        with pytest.raises(ValueError):
            run_decoder_in_loop_benchmark(profiles, loro_syn, invalid, seeds=(0,))

    dose_df, dose_sum = run_dose_matched_microrest_benchmark(profiles, target_active_cycles=14, seeds=(0,))
    assert len(dose_sum) == 4
    dm_p4 = dose_df[dose_df["condition"] == "P4_FS_AAN_DoseMatched_14Act"]
    wo_r = dose_df[dose_df["condition"] == "Abl3_wo_MicroRest_14Act"]
    assert np.all(dm_p4["n_active_cycles"] == 14)
    assert len(dm_p4) == len(wo_r) == len(profiles)
    assert wo_r.n_active_cycles.eq(14).all() and wo_r.n_rest_cycles.eq(0).all()
    assert (dose_df.n_active_cycles + dose_df.n_rest_cycles).equals(dose_df.total_cycles)
    assert np.allclose(dose_df.session_duration_s, dose_df.total_cycles * 6.5)
    assert np.allclose(dose_df.work_per_active_cycle_j * dose_df.n_active_cycles, dose_df.active_effort)
    with pytest.raises(RuntimeError, match="active cycles"):
        simulate_clinical_session(profiles[0], "P4_FS_AAN_Twin", target_active_cycles=14, max_cycles=1)
    assert float(dm_p4["peak_fatigue"].mean()) < float(wo_r["peak_fatigue"].mean())
    assert float(dm_p4["active_effort"].mean()) > float(wo_r["active_effort"].mean())

    # Verify the real run schema reaches every S6 panel without producing print files.
    from scripts import generate_figures as figures
    import matplotlib.pyplot as plt

    dil_df.assign(run_fingerprint="test").to_csv(tmp_path / "module3_decoder_in_loop_runs.csv", index=False)
    dose_df.assign(run_fingerprint="test").to_csv(tmp_path / "module3_dose_matched_runs.csv", index=False)
    rendered = []

    def inspect_figure(fig, *args, **kwargs):
        rendered.append([len(ax.patches) for ax in fig.axes])
        plt.close(fig)

    monkeypatch.setattr(figures, "_save", inspect_figure)
    figures.plot_figS6_decoder_and_dose(tmp_path, tmp_path)
    assert rendered == [[5, 10, 4, 4]]


def test_loto_resume_part2_first(tmp_path, monkeypatch):
    from stroke_hand_twin.layers import decoding
    from stroke_hand_twin.layers.data import CACHE_VERSION

    cache = tmp_path / "causal.pt"
    torch.save({"version": CACHE_VERSION, "causal_emg": True,
                "raw_data": {"ST01": [{"task_idx": 1}, {"task_idx": 2}]},
                "meta": {"ST01": {"group": "Stroke_Paretic"}}}, cache)
    calls = []

    def fake_subset(raw, meta, model_names, seeds, device):
        calls.append(tuple(model_names))
        return pd.DataFrame([{"subject": sid, "held_task": trial["task_idx"], "seed": seed, "model": model,
                              "rmse_deg": 1., "vel_r": 0.5, "q90_err_deg": 1., "cov90_pct": 90.}
                             for sid, trials in raw.items() for trial in trials for seed in seeds for model in model_names])

    monkeypatch.setattr(decoding, "run_loto_ood_subset", fake_subset)
    decoding.run_stage2c_part2(cache, tmp_path)
    merged = tmp_path / "module2_loto_ood_per_seed.csv"
    assert not merged.exists()
    decoding.run_stage2c_part2(cache, tmp_path)
    assert len(calls) == 1
    decoding.run_stage2c_part1(cache, tmp_path)
    assert len(calls) == 2
    result = pd.read_csv(merged)
    assert len(result) == 2 * 3 * 7
    assert set(result.model) == set(MODEL_SPECS)
    assert result.run_fingerprint.nunique() == 1


def test_ablation_factor_isolation_and_replay_sign():
    assert len(ABLATION_SPECS) == 6
    full = ABLATION_SPECS["Full_Hybrid_PINN_NMS"]
    keep = ABLATION_SPECS["Abl_wo_PhysicsResidual_KeepFeats"]
    assert keep == dict(full, hybrid=False)
    direct = ABLATION_SPECS["Abl_wo_PhysicsCore_TCN"]
    assert direct == dict(keep, phys_feats=False)
    assert dict(direct, kind="neural") == MODEL_SPECS["Causal_TCN"]
    trace = _replay_trace([{"theta": np.array([4., 7.])}], [np.array([5., 4.])], [np.array([2., 3.])])
    assert np.allclose(json.loads(trace)[0], [[1, 3.29], [-3, 4.935]])


def test_delay_and_blind_zero_phase_pairing(monkeypatch):
    x = np.random.default_rng(18).standard_normal(60)
    delayed = np.r_[0., 0., x[:-2]]
    assert _velocity_lag_ms(delayed, x) == 80
    assert _velocity_lag_ms(x, delayed) == -80
    assert np.isnan(_velocity_lag_ms(x, np.zeros_like(x)))
    delays = compute_causal_filter_group_delay((6.0,))
    for channel in ("emg", "kin"):
        assert np.isclose(delays[f"{channel}_6hz_lp_phase_delay_ms"].iloc[0], 1000 / 12)
        # Fourth-order Butterworth has -pi phase at cutoff.
        assert delays[f"{channel}_6hz_lp_group_delay_ms"].iloc[0] > 1000 / 12
    with pytest.raises(ValueError):
        compute_causal_filter_group_delay((0.,))

    raw = [_synth_trial(r, r) for r in range(1, 5)]
    off = [{**tr, "u12_raw": tr["u12_raw"] * 200, "theta": x} for tr in raw]
    raw[-1]["theta"] = delayed
    meta = {"HS_SYN": {"group": "Healthy"}}

    def capture(data, metadata, eval_models, seeds, device, use_init_theta):
        assert not use_init_theta
        assert np.array_equal(data["HS_SYN"][-1]["u12_raw"], raw[-1]["u12_raw"])
        assert np.array_equal(data["HS_SYN"][-1]["theta"], x)
        return (pd.DataFrame({"subject": ["HS_SYN"] * 2, "model": eval_models, "empirical_lag_ms": [40, 0]}),
                pd.DataFrame({"model": eval_models}))

    monkeypatch.setattr("stroke_hand_twin.causal_kinematic_decoder._run_subset_loro", capture)
    _, summary = run_causal_to_zerophase_target_eval({"HS_SYN": raw}, {"HS_SYN": off[::-1]}, meta)
    assert summary.empirical_lag_ms.tolist() == [40, 0, 80]
    assert np.isclose(summary.overall_rmse_deg.iloc[-1], np.sqrt(np.mean((delayed - x) ** 2)))
    for bad in (off[:-1], off + off[:1], off[:-1] + [{**off[-1], "theta": x[:, None]}]):
        with pytest.raises(ValueError):
            run_causal_to_zerophase_target_eval({"HS_SYN": raw}, {"HS_SYN": bad}, meta)
