"""Closed-Loop Soft Exoglove In-Silico Proof-of-Concept & Robustness Simulator.

Methodological scope:
  1. Assumed Surrogate Units: positioned strictly as an in-silico feasibility and safety-boundary
     simulation driven by N=10 surrogate stroke profiles. All torque values (`N*m`, including the
     0.14 N*m spasticity ceiling) and `patient_reflex_threshold_dps` are simulator-assumed surrogate
     mappings, not direct clinical measurements.
  2. Comparators: `P3_SafeSpeed_AAN` keeps a fixed 3.2 s extension. `Abl2_MatchedSpeed` uses the
     same per-profile extension duration as `P4_FS_AAN_Twin` and differs by its population feedforward
     pressure and reflex threshold. `Abl4_wo_SlackingAdapt` shares the velocity brake and withholds
     only the slacking-triggered gain and floor updates.
  3. Descriptive Effect Sizes Only: replaces inferential p-values across deterministic simulations
     with descriptive effect sizes on N=10 profiles (paired median diff, IQR diff, Cliff's delta,
     win count out of N=10) plus zero-variance cell count disclosure (`n_zero_var_subjects`).
  4. Unclipped Composite Score (`TI_unclipped`) alongside clipped `TI` and raw physical metrics.
  5. Expanded 200-Draw Sensitivity: jointly perturbs all 5 TI weights (+/-30%) and penalty thresholds
     (0.36 fatigue ceiling and 0.35 spasticity scale by +/-20%).
  6. Informative Active 4-Track Observer Demo (`Fig 8`): +20.0% `F_rate` plant mismatch with
     initial over-assistance floor (100 kPa) and -15% reflex threshold mismatch.
"""
from __future__ import annotations

import json
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

MATCHED_PROTOCOLS = [
    "P1_CPM",
    "P2_Fixed_EMG",
    "P3_Standard_AAN",
    "P3_SafeSpeed_AAN",
    "Abl3_wo_MicroRest",
    "Abl1_wo_TraitDecouple",
    "Abl2_wo_4D_TwinCalib",
    "Abl2_MatchedSpeed",
    "P4_FS_AAN_Twin",
]


def compute_sparc(vel: np.ndarray, fs: float = 50.0, padlevel: int = 4, fc: float = 10.0, amp_th: float = 0.05) -> float:
    """Spectral Arc Length (SPARC; Balasubramanian et al., JNER 2015). Less negative = smoother."""
    v = np.asarray(vel, dtype=float)
    if len(v) < 16 or np.max(np.abs(v)) < 1e-6:
        return -15.0
    nfft = int(2 ** (np.ceil(np.log2(len(v))) + padlevel))
    f = np.fft.rfftfreq(nfft, d=1.0 / fs)
    Mf = np.abs(np.fft.rfft(v, n=nfft))
    Mf = Mf / (np.max(Mf) + 1e-12)
    idx_fc = np.where(f <= fc)[0]
    f_sel, M_sel = f[idx_fc], Mf[idx_fc]
    above = np.where(M_sel >= amp_th)[0]
    if len(above) < 2:
        return -12.0
    end_i = above[-1] + 1
    f_c, M_c = f_sel[:end_i], M_sel[:end_i]
    df_n = np.diff(f_c) / (f_c[-1] - f_c[0] + 1e-12)
    dM = np.diff(M_c)
    return float(-np.sum(np.sqrt(df_n ** 2 + dM ** 2)))


def min_jerk_profile(s: float) -> float:
    sc = float(np.clip(s, 0.0, 1.0))
    return 10.0 * sc ** 3 - 15.0 * sc ** 4 + 6.0 * sc ** 5


def glove_torque_nm(pressure_kpa: float) -> float:
    """Soft pneumatic glove extension torque curve (Polygerinos 2015 / Yap 2017): 0-140 kPa -> 0-2.10 N*m."""
    p = float(np.clip(pressure_kpa, 0.0, 150.0))
    return 0.0122 * p + 2.0e-5 * (p ** 2)


def patient_reflex_threshold_dps(gamma_spast: float) -> float:
    """Simulator-assumed surrogate stretch-reflex velocity ceiling (deg/s) mapped linearly from gamma_spast."""
    return float(np.clip(64.0 - 66.0 * gamma_spast, 22.0, 42.0))


def compute_ti_components(
    rom_pct: float,
    active_work_j: float,
    peak_spast: float,
    peak_mf: float,
    slack_pct: float,
    weights: Tuple[float, float, float, float, float] = (0.52, 42.0, 48.0, 75.0, 0.40),
    spast_scale: float = 0.35,
    mf_thresh: float = 0.36,
) -> Tuple[float, float]:
    """Return both (clipped_TI [0..100], unclipped_TI)."""
    w_rom, w_work, w_sp, w_mf, w_sl = weights
    raw = (
        w_rom * rom_pct
        + w_work * np.tanh(active_work_j / 6.0)
        - w_sp * min(peak_spast / max(spast_scale, 0.05), 1.6)
        - w_mf * max(0.0, peak_mf - mf_thresh)
        - w_sl * slack_pct
    )
    return float(np.clip(raw, 0.0, 100.0)), float(raw)


def build_stroke_profiles(bio_df: pd.DataFrame) -> List[Dict]:
    """Convert real Figshare N=10 stroke 4D surrogate biomarkers into digital twin profiles."""
    S = bio_df[bio_df["group"] == "Stroke_Paretic"].sort_values("subject")
    profiles = []
    for _, r in S.iterrows():
        alpha = float(r["alpha_ext"])
        gamma = float(r["gamma_spast"])
        profiles.append({
            "subject": str(r["subject"]),
            "L_CA": int(r["L_CA"]),
            "alpha_ext": alpha,
            "beta_coact": float(r["beta_coact"]),
            "gamma_spast": gamma,
            "K_pass": float(r["K_pass"]),
            "raw_min_flex_deg": float(r.get("raw_min_flex_deg", 8.0)),
            "F_rate": float(0.052 * (1.28 - 0.48 * alpha)),
            "v_reflex_th": patient_reflex_threshold_dps(gamma),
        })
    if not profiles or any(not np.isfinite(float(value)) for profile in profiles
                           for key, value in profile.items() if key != "subject"):
        raise ValueError("Missing or nonfinite stroke profiles")
    return profiles


def perturb_plant_profile(
    nominal: Dict,
    rel_err: float,
    rng: np.random.Generator,
    structural: bool = False,
) -> Dict:
    """Create a mismatched true patient plant profile unknown to the controller."""
    true_p = dict(nominal)
    if rel_err > 0.0:
        for k in ("alpha_ext", "beta_coact", "gamma_spast", "K_pass", "F_rate"):
            base_val = float(nominal.get(k, 0.052 * (1.28 - 0.48 * float(nominal["alpha_ext"])) if k == "F_rate" else 0.5))
            true_p[k] = float(max(0.05 if k != "F_rate" else 0.015, base_val * rng.uniform(1.0 - rel_err, 1.0 + rel_err)))
        base_vth = float(nominal.get("v_reflex_th", patient_reflex_threshold_dps(float(nominal["gamma_spast"]))))
        true_p["v_reflex_th"] = float(np.clip(base_vth * rng.uniform(0.80, 1.20), 18.0, 50.0))
    true_p["structural_mismatch"] = bool(structural)
    true_p["tremor_phase"] = float(rng.uniform(0.0, 2.0 * np.pi))
    return true_p


def _descriptive_vs_p4(p4_vals: np.ndarray, oth_vals: np.ndarray) -> Dict[str, float]:
    """Compute non-inferential paired effect sizes on N=10 patient profiles (zero simulator p-values!)."""
    diff = np.asarray(p4_vals, float) - np.asarray(oth_vals, float)
    mat = np.asarray(p4_vals, float)[:, None] - np.asarray(oth_vals, float)[None, :]
    cd = float((np.sum(mat > 0) - np.sum(mat < 0)) / (len(p4_vals) * len(oth_vals)))
    return {
        "median_diff_vs_P4": float(np.median(diff)),
        "iqr_diff_lo": float(np.percentile(diff, 25)),
        "iqr_diff_hi": float(np.percentile(diff, 75)),
        "cliffs_delta_vs_P4": cd,
        "n_profiles_P4_better": int(np.sum(diff > 1e-6)),
    }


def simulate_clinical_session(
    controller_profile: Dict,
    protocol: str,
    seed: int = 0,
    n_cycles: int = 14,
    dt: float = 0.02,
    true_plant_profile: Dict | None = None,
    init_p_floor: float | None = None,
    custom_speed_dps: float | None = None,
    custom_pressure_kpa: float | None = None,
    return_trace: bool = False,
    target_active_cycles: int | None = None,
    max_cycles: int = 32,
    decoder_feedback: Dict | None = None,
) -> Dict:
    """Sub-stepped coupled patient-soft-exoglove closed-loop in-silico simulator."""
    c_p = controller_profile
    t_p = true_plant_profile if true_plant_profile is not None else controller_profile

    alpha_p = float(t_p["alpha_ext"])
    gamma_p = float(t_p["gamma_spast"])
    beta_p = float(t_p["beta_coact"])
    K_pass_p = float(t_p["K_pass"])
    F_rate_p = float(t_p.get("F_rate", 0.052 * (1.28 - 0.48 * alpha_p)))
    v_reflex_p = float(t_p.get("v_reflex_th", patient_reflex_threshold_dps(gamma_p)))
    th_contract = float(np.clip(t_p.get("raw_min_flex_deg", 8.0), 2.0, 26.0))
    structural = bool(t_p.get("structural_mismatch", False))
    tremor_phase = float(t_p.get("tremor_phase", 0.0))

    alpha_c = float(c_p["alpha_ext"])
    gamma_c = float(c_p["gamma_spast"])
    beta_c = float(c_p["beta_coact"])
    K_pass_c = float(c_p["K_pass"])
    F_rate_c = float(c_p.get("F_rate", 0.052 * (1.28 - 0.48 * alpha_c)))
    v_reflex_c = float(c_p.get("v_reflex_th", patient_reflex_threshold_dps(gamma_c)))

    th_rest_deg = 56.0 + 0.50 * th_contract
    th_open_goal = 5.0
    rom_target = th_rest_deg - th_open_goal
    rom_rad = np.deg2rad(rom_target)

    I_hand, B_damp = 0.028, 0.46
    tau_ext_max_p = 1.05 * (alpha_p ** 1.45)
    tau_ext_max_c = 1.05 * (alpha_c ** 1.45)
    tau_p_valve = 0.14
    substeps = 2
    dt_phys = dt / substeps

    R_rate, R_rest_boost = 0.0095, 0.095
    T_cycle = 6.5

    sub_hash = sum((idx + 1) * ord(ch) for idx, ch in enumerate(str(c_p["subject"])))
    rng_trait = np.random.default_rng(77 + seed * 101 + sub_hash * 17)
    cb_t_bias = float(rng_trait.choice([-0.65, 0.35]))
    cb_trait_offset = float(rng_trait.choice([-0.36, 0.42]))

    # Fair speed planning including conservative speed-matched baselines (`P3_SafeSpeed_AAN`, `Abl2_MatchedSpeed`)
    if custom_speed_dps is not None:
        T_ext = float(np.clip(rom_target / max(custom_speed_dps, 8.0), 0.75, 4.4))
    elif protocol in ("P4_FS_AAN_Twin", "Abl3_wo_MicroRest", "Abl4_wo_SlackingAdapt", "Abl2_MatchedSpeed", "Abl2_OnlyPopPff", "Abl2_OnlyPopVth"):
        # Abl2_MatchedSpeed, Abl2_OnlyPopPff, and Abl2_OnlyPopVth share this per-profile extension duration.
        T_ext = float(np.clip(1.875 * rom_target / max(0.85 * v_reflex_c, 14.0), 2.5, 4.3))
    elif protocol == "P3_SafeSpeed_AAN":
        T_ext = 3.20  # Fixed slow schedule. This is not matched to the FS-AAN duration above.
    elif protocol == "Abl1_wo_TraitDecouple":
        T_ext = float(np.clip(1.70 + cb_t_bias, 1.05, 2.4))
    elif protocol == "Abl2_wo_4D_TwinCalib":
        T_ext = 1.45
    elif protocol == "P1_CPM":
        T_ext = 1.15
    elif protocol == "P2_Fixed_EMG":
        T_ext = 1.25
    else:  # P3_Standard_AAN
        T_ext = 1.45

    tau_pass_c = K_pass_c * rom_rad
    tau_coact_c = beta_c * 0.55 * tau_ext_max_c
    P_ff_pers = float(np.clip((0.62 * tau_pass_c + 0.65 * tau_coact_c) / 0.0138, 42.0, 82.0))
    if protocol == "Abl2_wo_4D_TwinCalib":
        P_ff_patient = 62.0
        v_ctrl_th = 38.0
    elif protocol == "Abl2_MatchedSpeed":
        P_ff_patient = 62.0
        v_ctrl_th = 28.0
    elif protocol == "Abl2_OnlyPopPff":
        P_ff_patient = 62.0
        v_ctrl_th = v_reflex_c
    elif protocol == "Abl2_OnlyPopVth":
        P_ff_patient = P_ff_pers
        v_ctrl_th = 28.0
    else:
        P_ff_patient = P_ff_pers
        v_ctrl_th = v_reflex_c

    p_floor_cur = float(init_p_floor) if init_p_floor is not None else 0.0
    tau_pass_full_p = K_pass_p * rom_rad
    tau_coact_nom_p = beta_p * 0.55 * tau_ext_max_p

    if not np.isfinite(dt) or dt <= 0 or not np.isclose(T_cycle / dt, round(T_cycle / dt), rtol=0):
        raise ValueError("dt must divide a cycle exactly")
    counts = (n_cycles,) if target_active_cycles is None else (target_active_cycles, max_cycles)
    if any(not isinstance(v, (int, np.integer)) or v <= 0 for v in counts):
        raise ValueError("Cycle counts must be positive integers")
    sim_cycles = counts[-1]
    steps = round(T_cycle / dt)
    if steps < 2:
        raise ValueError("Need at least two steps per cycle")
    N = sim_cycles * steps + 1  # initial state plus one state per integration interval
    t_arr = np.arange(N) * dt

    th_deg = np.zeros(N); th_deg[0] = th_rest_deg
    vel_dps = np.zeros(N); P_kpa = np.zeros(N); P_cmd_arr = np.zeros(N)
    dP_kpa = 0.0
    delay_buf = [0.0, 0.0]
    u_vol_arr = np.zeros(N); u_emg_obs_arr = np.zeros(N)
    MA = np.zeros(N); MF = np.zeros(N); MR = np.zeros(N); MR[0] = 1.0
    tau_spast_arr = np.zeros(N); work = np.zeros(N)
    slack_state_arr = np.zeros(N); obs_mf_arr = np.zeros(N); obs_slk_arr = np.zeros(N)

    slack_index, aan_gain, err_int = 0.0, 1.0, 0.0
    obs_MF, obs_slack = 0.0, 0.0
    rng = np.random.default_rng(2026 + seed * 31 + sub_hash)

    use_dec_fb = decoder_feedback is not None
    pi_gain_scale = pi_vel_scale = 1.0
    if use_dec_fb:
        stride = round(0.04 / dt)
        if stride < 1 or not np.isclose(stride * dt, 0.04, rtol=0):
            raise ValueError("25 Hz feedback requires dt dividing 40 ms")
        trace = np.asarray(decoder_feedback["trace"], float)
        if (trace.ndim != 2 or trace.shape[1] != 3 or not len(trace)
                or not np.isfinite(trace).all() or np.any(trace[:, 1] < 0)):
            raise ValueError("Expected finite error, PI half-width and trial-start flag")
        th_hat = th_rest_deg
        vel_hat = 0.0
        updates = 0

    is_rest_cycle = [False] * sim_cycles
    n_micro_rests = 0
    active_cycles_done = 0
    executed_cycles = 0
    k_end = N
    prev_cyc = -1

    for k in range(1, N):
        t = t_arr[k - 1]
        cyc, step = divmod(k - 1, steps)
        t_in = step * dt

        if cyc != prev_cyc:
            if prev_cyc >= 0:
                executed_cycles += 1
                if not is_rest_cycle[prev_cyc]:
                    active_cycles_done += 1
                    if target_active_cycles is not None and active_cycles_done >= int(target_active_cycles):
                        k_end = k
                        break
            prev_cyc = cyc
            err_int = 0.0
            if custom_pressure_kpa is None:
                if protocol in ("P4_FS_AAN_Twin", "Abl2_wo_4D_TwinCalib", "Abl2_MatchedSpeed", "Abl2_OnlyPopPff", "Abl2_OnlyPopVth", "Abl4_wo_SlackingAdapt") and obs_MF > 0.28:
                    is_rest_cycle[cyc] = True
                    n_micro_rests += 1
                elif protocol == "Abl1_wo_TraitDecouple" and obs_MF > 0.44:
                    is_rest_cycle[cyc] = True
                    n_micro_rests += 1

        in_micro_rest = is_rest_cycle[cyc]
        in_ext = (t_in < T_ext) and (not in_micro_rest)
        in_hold = (T_ext <= t_in < T_ext + 1.1) and (not in_micro_rest)
        in_return = (T_ext + 1.1 <= t_in < T_ext + 2.1) and (not in_micro_rest)
        in_rest = (t_in >= T_ext + 2.1) or in_micro_rest

        if in_ext:
            th_ref = th_rest_deg - rom_target * min_jerk_profile(t_in / T_ext)
        elif in_hold:
            th_ref = th_open_goal
        elif in_return:
            th_ref = th_open_goal + rom_target * min_jerk_profile((t_in - T_ext - 1.1) / 1.0)
        else:
            th_ref = th_rest_deg

        err_deg = th_deg[k - 1] - th_ref
        if use_dec_fb:
            if (k - 1) % stride == 0:
                error, hw, restart = trace[updates % len(trace)]
                prev = th_hat
                th_hat = th_deg[k - 1] + error
                # Do not differentiate jumps across unrelated recorded repetitions.
                if updates and not restart:
                    vel_hat = 0.5 * vel_hat + 0.5 * (th_hat - prev) / 0.04
                if decoder_feedback["pi_guard"]:
                    excess = max(0.0, hw - 6.0)
                    pi_gain_scale = max(0.75, 1.0 - 0.02 * excess)
                    pi_vel_scale = max(0.85, 1.0 - 0.015 * excess)
                updates += 1
            err_ctrl = th_hat - th_ref
            open_spd_ctrl = max(0.0, -vel_hat)
        else:
            err_ctrl = err_deg
            open_spd_ctrl = max(0.0, -vel_dps[k - 1])

        glove_share = glove_torque_nm(P_kpa[k - 1]) / (tau_pass_full_p + tau_coact_nom_p + 0.08)
        if (in_ext or in_hold) and glove_share > 0.78:
            slack_index = min(0.95, slack_index + 0.24 * (glove_share - 0.72) * dt)
        elif (in_ext or in_hold) and glove_share < 0.74:
            slack_index = max(0.0, slack_index - 0.26 * dt)
        else:
            slack_index = max(0.0, slack_index - 0.01 * dt)

        if in_ext or in_hold:
            if protocol == "P1_CPM":
                u_intent = 0.14 * (1.0 - slack_index)
            else:
                base_cmd = np.clip(0.74 + 0.015 * max(0.0, err_deg), 0.58, 0.98)
                u_intent = base_cmd * (1.0 - 0.88 * slack_index)
        else:
            u_intent = 0.02

        u_vol = float(np.clip(u_intent, 0.0, 1.0))
        u_vol_arr[k] = u_vol

        ma_p, mf_p, mr_p = MA[k - 1], MF[k - 1], MR[k - 1]
        c_drive = 8.0 * (u_vol - ma_p) if u_vol > ma_p else 12.0 * (u_vol - ma_p)
        transfer = min(c_drive, mr_p / dt) if c_drive >= 0 else max(c_drive, -ma_p / dt)
        r_eff = R_rest_boost if in_micro_rest else (0.024 if in_rest else R_rate)
        MA[k] = float(np.clip(ma_p + dt * (transfer - F_rate_p * ma_p), 0.0, 1.0))
        MF[k] = float(np.clip(mf_p + dt * (F_rate_p * ma_p - r_eff * mf_p), 0.0, 0.90))
        MR[k] = float(np.clip(1.0 - MA[k] - MF[k], 0.0, 1.0))

        u_eff_ext = MA[k] * (1.0 - 0.85 * MF[k])
        emg_clean = float(np.clip(u_vol * (1.0 + 0.20 * MF[k]) + rng.normal(0.0, 0.015), 0.0, 1.25))
        u_emg_obs_arr[k] = emg_clean

        emg_obs_ctrl = float(np.clip(emg_clean + cb_trait_offset, 0.02, 1.28)) if protocol == "Abl1_wo_TraitDecouple" else emg_clean
        if in_ext or in_hold:
            obs_MF = float(np.clip(obs_MF + dt * (F_rate_c * 0.96 * min(emg_obs_ctrl, 1.0) - R_rate * obs_MF), 0.0, 0.90))
            # Emken share from measured pressure and the controller's own demand. Do not also require
            # low EMG and low fatigue: under a high floor those two gates stay closed and hat{S} stays 0.
            demand_c = float(K_pass_c * rom_rad + beta_c * 0.55 * tau_ext_max_c + 0.08)
            share_obs = glove_torque_nm(P_kpa[k - 1]) / demand_c
            target_slk = float(np.clip((share_obs - 0.78) / 0.40, 0.0, 1.0))
            obs_slack = float(np.clip(0.85 * obs_slack + 0.15 * target_slk, 0.0, 1.0))
        else:
            r_obs = R_rest_boost if in_micro_rest else 0.024
            obs_MF = float(np.clip(obs_MF - dt * (r_obs * obs_MF), 0.0, 0.90))
            obs_slack = float(0.9985 * obs_slack)
        obs_mf_arr[k] = obs_MF
        obs_slk_arr[k] = obs_slack

        if custom_pressure_kpa is not None:
            P_cmd = custom_pressure_kpa * min_jerk_profile(t_in / T_ext) if in_ext else (custom_pressure_kpa if in_hold else 0.0)
        elif protocol == "P1_CPM":
            P_cmd = 128.0 if (in_ext or in_hold) else 0.0
        elif protocol == "P2_Fixed_EMG":
            P_cmd = 106.0 if ((in_ext or in_hold) and emg_clean > 0.18) else 0.0
        elif protocol in ("P3_Standard_AAN", "P3_SafeSpeed_AAN"):
            P_cmd = float(np.clip(32.0 + 3.2 * max(0.0, err_deg), 0.0, 134.0)) if (in_ext or in_hold) else 0.0
        else:
            if in_ext or in_hold:
                if protocol != "Abl4_wo_SlackingAdapt" and obs_slack > 0.35:
                    aan_gain = max(0.62, aan_gain - 0.18 * dt)
                    p_floor_cur = max(0.0, p_floor_cur - 32.0 * dt)
                elif protocol != "Abl4_wo_SlackingAdapt" and obs_slack > 0.15:
                    p_floor_cur = max(0.0, p_floor_cur - 45.0 * (obs_slack - 0.15) * dt)
                elif obs_MF > 0.22:
                    aan_gain = min(1.24, aan_gain + 0.15 * dt)
                else:
                    aan_gain = aan_gain + 0.08 * (1.0 - aan_gain) * dt
                err_int = float(np.clip(err_int + max(0.0, err_ctrl) * dt, 0.0, 35.0))
                s_ff = min_jerk_profile(min(t_in / T_ext, 1.0)) if in_ext else 1.0
                p_ff = P_ff_patient * s_ff * aan_gain
                p_fb = (1.85 * max(0.0, err_ctrl) + 1.15 * err_int) * aan_gain * pi_gain_scale
                vel_brake = 2.8 * max(0.0, open_spd_ctrl - 0.85 * pi_vel_scale * v_ctrl_th)
                cap_p = 132.0 if init_p_floor is not None else 96.0
                p_nom = float(np.clip(p_ff + p_fb - vel_brake, 0.0, cap_p))
                # The velocity brake is shared by every protocol, including Abl4.
                # Abl4 withholds only the slacking-triggered gain and floor updates above.
                if vel_brake > 0.0:
                    P_cmd = p_nom
                else:
                    P_cmd = float(max(p_floor_cur, p_nom))
                if protocol == "Abl1_wo_TraitDecouple":
                    P_cmd = float(np.clip(P_cmd + 72.0 * cb_trait_offset, 0.0, 138.0))
            else:
                P_cmd = 0.0

        if protocol in ("P4_FS_AAN_Twin", "Abl3_wo_MicroRest", "Abl4_wo_SlackingAdapt", "Abl2_MatchedSpeed", "Abl2_OnlyPopPff", "Abl2_OnlyPopVth"):
            max_dp = 85.0 * dt
            P_cmd = float(np.clip(P_cmd, P_cmd_arr[k - 1] - max_dp, P_cmd_arr[k - 1] + max_dp))
        P_cmd_arr[k] = P_cmd

        if structural:
            delay_buf.append(P_cmd)
            P_del = delay_buf.pop(0)
            wn, zeta = 14.0, 0.72
            ddP = wn ** 2 * (P_del - P_kpa[k - 1]) - 2.0 * zeta * wn * dP_kpa
            dP_kpa = float(np.clip(dP_kpa + dt * ddP, -800.0, 800.0))
            P_kpa[k] = float(np.clip(P_kpa[k - 1] + dt * dP_kpa, 0.0, 150.0))
        else:
            P_kpa[k] = P_kpa[k - 1] + (dt / tau_p_valve) * (P_cmd - P_kpa[k - 1])

        th_rad = np.deg2rad(th_deg[k - 1])
        vel_rad = np.deg2rad(vel_dps[k - 1])
        th_rest_rad = np.deg2rad(th_rest_deg)
        tau_coact = beta_p * 0.55 * tau_ext_max_p * u_vol * (1.0 - 0.45 * MF[k])
        tau_glove = glove_torque_nm(P_kpa[k])

        sp_step_max = 0.0
        for sub_i in range(substeps):
            v_dps_now = np.rad2deg(vel_rad)
            ext_excess = np.deg2rad(max(0.0, -v_dps_now - v_reflex_p))
            tau_sp = (2.10 * gamma_p) * (ext_excess ** 1.25) if ext_excess > 0.0 else 0.0
            sp_step_max = max(sp_step_max, tau_sp)

            dth_r = th_rad - th_rest_rad
            if structural:
                tau_pa = -K_pass_p * (dth_r + 0.35 * (dth_r ** 3)) - B_damp * vel_rad
                tau_ext_eff = tau_ext_max_p * u_eff_ext / (1.0 + 0.35 * abs(vel_rad))
                t_now = t + sub_i * dt_phys
                tau_trem = 0.06 * np.sin(2.0 * np.pi * 5.0 * t_now + tremor_phase) if (in_ext or in_hold) else 0.0
            else:
                tau_pa = -K_pass_p * dth_r - B_damp * vel_rad
                tau_ext_eff = tau_ext_max_p * u_eff_ext
                tau_trem = 0.0

            acc_rad = (tau_pa + tau_coact + tau_sp - tau_ext_eff - tau_glove + tau_trem) / I_hand
            vel_rad = float(np.clip(vel_rad + dt_phys * acc_rad, -np.deg2rad(160.0), np.deg2rad(160.0)))
            th_before = th_rad
            th_next = th_rad + dt_phys * vel_rad
            th_max_rad = np.deg2rad(85.0)
            if th_next <= 0.0:
                th_rad = 0.0
                if vel_rad < 0.0:
                    vel_rad = 0.0
            elif th_next >= th_max_rad:
                th_rad = th_max_rad
                if vel_rad > 0.0:
                    vel_rad = 0.0
            else:
                th_rad = float(th_next)
            work[k] += tau_ext_eff * max(0.0, th_before - th_rad)

        vel_dps[k] = np.rad2deg(vel_rad)
        th_deg[k] = np.rad2deg(th_rad)
        tau_spast_arr[k] = sp_step_max
        slack_state_arr[k] = slack_index

    if k_end == N and prev_cyc >= 0:
        executed_cycles += 1
        if not is_rest_cycle[prev_cyc]:
            active_cycles_done += 1
    used_cycles = executed_cycles
    if target_active_cycles is not None and active_cycles_done != target_active_cycles:
        raise RuntimeError(f"Only {active_cycles_done}/{target_active_cycles} active cycles within {max_cycles} cycles")
    k_end -= 1  # completed intervals, excluding the initial state
    if active_cycles_done + n_micro_rests != used_cycles or k_end != steps * used_cycles:
        raise RuntimeError("Inconsistent session duration or dose")

    t_arr = t_arr[1:k_end + 1]; th_deg = th_deg[1:k_end + 1]; vel_dps = vel_dps[1:k_end + 1]
    P_kpa = P_kpa[1:k_end + 1]; P_cmd_arr = P_cmd_arr[1:k_end + 1]
    u_vol_arr = u_vol_arr[1:k_end + 1]; u_emg_obs_arr = u_emg_obs_arr[1:k_end + 1]
    MA = MA[1:k_end + 1]; MF = MF[1:k_end + 1]; MR = MR[1:k_end + 1]
    tau_spast_arr = tau_spast_arr[1:k_end + 1]; work = work[1:k_end + 1]
    slack_state_arr = slack_state_arr[1:k_end + 1]; obs_mf_arr = obs_mf_arr[1:k_end + 1]; obs_slk_arr = obs_slk_arr[1:k_end + 1]

    cyc_roms, sparc_cycles = [], []
    cyc_slk_list, cyc_pres_list, cyc_eff_list, ss_roms = [], [], [], []
    for c in range(used_cycles):
        i0, i1 = c * steps, (c + 1) * steps
        if i1 <= i0:
            continue
        cyc_slk_list.append(float(100.0 * np.mean(slack_state_arr[i0:i1] > 0.35)))
        cyc_pres_list.append(float(np.mean(P_kpa[i0:i1])))
        cyc_eff_list.append(float(np.mean(u_vol_arr[i0:i1])))
        if is_rest_cycle[c]:
            continue
        achieved = th_rest_deg - np.min(th_deg[i0:i1])
        rom_c = float(100.0 * np.clip(achieved / rom_target, 0.0, 1.0))
        cyc_roms.append(rom_c)
        if c >= 3:
            ss_roms.append(rom_c)
        i_ext_end = min(k_end, int((c * T_cycle + T_ext + 0.9) / dt))
        if i_ext_end > i0 + 16 and np.max(np.abs(vel_dps[i0:i_ext_end])) > 4.0:
            sparc_cycles.append(compute_sparc(vel_dps[i0:i_ext_end], fs=1.0 / dt))

    rom_pct = float(np.mean(cyc_roms)) if cyc_roms else 0.0
    sparc_val = float(np.mean(sparc_cycles)) if sparc_cycles else -10.0
    active_mask = ~np.repeat(is_rest_cycle[:used_cycles], steps)
    active_work_j = float(work[active_mask].sum())
    peak_spast = float(np.max(tau_spast_arr))
    peak_mf = float(np.max(MF))
    slack_pct = float(100.0 * np.mean(slack_state_arr > 0.35))
    ti_score, ti_unclipped = compute_ti_components(rom_pct, active_work_j, peak_spast, peak_mf, slack_pct)

    i_ss = min(k_end, int(3 * T_cycle / dt))
    ss_rom = float(np.mean(ss_roms)) if ss_roms else rom_pct
    if i_ss < k_end:
        ss_work = float(work[i_ss:][active_mask[i_ss:]].sum()) * (used_cycles / max(used_cycles - 3, 1))
        ss_spast = float(np.max(tau_spast_arr[i_ss:]))
        ss_mf = float(np.max(MF[i_ss:]))
        ss_slk = float(100.0 * np.mean(slack_state_arr[i_ss:] > 0.35))
        ss_pres = float(np.mean(P_kpa[i_ss:]))
        ss_eff = float(np.mean(u_vol_arr[i_ss:]))
    else:
        ss_work, ss_spast, ss_mf, ss_slk, ss_pres, ss_eff = active_work_j, peak_spast, peak_mf, slack_pct, float(np.mean(P_kpa)), float(np.mean(u_vol_arr))
    ss_ti, ss_ti_unclipped = compute_ti_components(ss_rom, ss_work, ss_spast, ss_mf, ss_slk)

    out = {
        "subject": str(c_p["subject"]), "protocol": protocol, "seed": seed, "T_ext_s": float(T_ext),
        "P_ff_patient_kPa": float(P_ff_patient), "v_ctrl_th_dps": float(v_ctrl_th),
        "rom_pct": rom_pct, "active_effort": active_work_j,
        "work_per_active_cycle_j": float(active_work_j / max(active_cycles_done, 1)),
        "peak_spast_Nm": peak_spast,
        "peak_fatigue": peak_mf, "slacking_pct": slack_pct, "sparc": sparc_val,
        "n_rest_cycles": int(n_micro_rests),
        "n_active_cycles": int(active_cycles_done),
        "total_cycles": int(used_cycles),
        "session_duration_s": float(used_cycles * T_cycle),
        "TI": ti_score, "TI_unclipped": ti_unclipped,
        "ss_rom_pct": ss_rom, "ss_active_effort": ss_eff, "ss_slacking_pct": ss_slk,
        "ss_pressure_kPa": ss_pres, "ss_TI": ss_ti, "ss_TI_unclipped": ss_ti_unclipped,
        "cyc_slacking_pct": cyc_slk_list, "cyc_pressure_kPa": cyc_pres_list, "cyc_active_effort": cyc_eff_list,
    }
    if use_dec_fb:
        injected = trace[np.arange(updates) % len(trace)]
        out.update(injected_rmse_deg=float(np.sqrt(np.mean(injected[:, 0] ** 2))),
                   pi_halfwidth_deg=float(injected[:, 1].mean()), decoder_updates=updates)
    if return_trace:
        out["trace"] = {
            "rest_cycles": is_rest_cycle[:used_cycles], "cycle_duration_s": T_cycle,
            "t": t_arr[::5].tolist(), "theta": th_deg[::5].tolist(), "pressure": P_kpa[::5].tolist(),
            "mf": MF[::5].tolist(), "mf_hat": obs_mf_arr[::5].tolist(),
            "slk": slack_state_arr[::5].tolist(), "slk_hat": obs_slk_arr[::5].tolist(),
            "spast": tau_spast_arr[::5].tolist(),
        }
    return out


def run_matched_protocol_benchmark(
    profiles: List[Dict],
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Matched 9-protocol x 5-seed in-silico evaluation with descriptive effect sizes."""
    rows = []
    for p in profiles:
        print(f"Matched protocols {p['subject']}", flush=True)
        for proto in MATCHED_PROTOCOLS:
            for sd in seeds:
                res = simulate_clinical_session(p, proto, seed=sd)
                rows.append({k: v for k, v in res.items() if not k.startswith("cyc_")})
    df = pd.DataFrame(rows)
    sub_avg = df.groupby(["subject", "protocol"], as_index=False)[
        ["TI", "TI_unclipped", "rom_pct", "active_effort", "work_per_active_cycle_j", "peak_spast_Nm", "peak_fatigue", "slacking_pct", "sparc", "n_rest_cycles", "n_active_cycles"]
    ].mean()
    sub_sd = df.groupby(["subject", "protocol"], as_index=False)["TI"].std().fillna(0.0)
    zero_var_counts = sub_sd.assign(zv=sub_sd["TI"] < 1e-9).groupby("protocol")["zv"].sum().to_dict()

    p4 = sub_avg[sub_avg["protocol"] == "P4_FS_AAN_Twin"].sort_values("subject")
    sum_rows = []
    for proto in MATCHED_PROTOCOLS:
        dm = sub_avg[sub_avg["protocol"] == proto].sort_values("subject")
        desc = _descriptive_vs_p4(p4["TI"].to_numpy(), dm["TI"].to_numpy()) if proto != "P4_FS_AAN_Twin" else {
            "median_diff_vs_P4": 0.0, "iqr_diff_lo": 0.0, "iqr_diff_hi": 0.0,
            "cliffs_delta_vs_P4": 0.0, "n_profiles_P4_better": 0,
        }
        sum_rows.append({
            "protocol": proto,
            "TI_mean": float(dm["TI"].mean()), "TI_sd": float(dm["TI"].std()),
            "TI_unclipped_mean": float(dm["TI_unclipped"].mean()),
            "rom_pct": float(dm["rom_pct"].mean()), "active_effort": float(dm["active_effort"].mean()),
            "work_per_active_cycle_j": float(dm["work_per_active_cycle_j"].mean()),
            "n_active_cycles": float(dm["n_active_cycles"].mean()),
            "n_rest_cycles": float(dm["n_rest_cycles"].mean()),
            "peak_spast_Nm": float(dm["peak_spast_Nm"].mean()), "peak_fatigue": float(dm["peak_fatigue"].mean()),
            "slacking_pct": float(dm["slacking_pct"].mean()), "sparc": float(dm["sparc"].mean()),
            "n_zero_var_subjects": int(zero_var_counts.get(proto, 0)),
            **desc,
        })
    return df, pd.DataFrame(sum_rows)


def run_single_factor_calibration_decomp(
    profiles: List[Dict],
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Single-factor calibration decomposition isolating v_cap(T_ext), P_ff, and v_th across profiles x seeds."""
    decomp_protos = [
        "Abl2_wo_4D_TwinCalib",
        "Abl2_MatchedSpeed",
        "Abl2_OnlyPopPff",
        "Abl2_OnlyPopVth",
        "P4_FS_AAN_Twin",
    ]
    rows = []
    for p in profiles:
        for proto in decomp_protos:
            for sd in seeds:
                res = simulate_clinical_session(p, proto, seed=sd)
                rows.append({k: v for k, v in res.items() if not k.startswith("cyc_")})
    df = pd.DataFrame(rows)
    sub_avg = df.groupby(["subject", "protocol"], as_index=False)[
        ["T_ext_s", "P_ff_patient_kPa", "v_ctrl_th_dps", "TI", "TI_unclipped", "rom_pct",
         "active_effort", "peak_spast_Nm", "peak_fatigue", "slacking_pct", "sparc"]
    ].mean()
    p4 = sub_avg[sub_avg["protocol"] == "P4_FS_AAN_Twin"].sort_values("subject")

    sum_rows = []
    for proto in decomp_protos:
        dm = sub_avg[sub_avg["protocol"] == proto].sort_values("subject")
        if proto != "P4_FS_AAN_Twin":
            desc_ti = _descriptive_vs_p4(p4["TI"].to_numpy(), dm["TI"].to_numpy())
            sp_diff = p4["sparc"].to_numpy() - dm["sparc"].to_numpy()
            sp_med = float(np.median(sp_diff))
            sp_n_bet = int(np.sum(sp_diff > 1e-6))
        else:
            desc_ti = {"median_diff_vs_P4": 0.0, "iqr_diff_lo": 0.0, "iqr_diff_hi": 0.0, "cliffs_delta_vs_P4": 0.0, "n_profiles_P4_better": 0}
            sp_med = 0.0
            sp_n_bet = 0
        sum_rows.append({
            "protocol": proto,
            "P_ff_mean_kPa": float(dm["P_ff_patient_kPa"].mean()),
            "v_ctrl_th_mean_dps": float(dm["v_ctrl_th_dps"].mean()),
            "TI_mean": float(dm["TI"].mean()), "TI_sd": float(dm["TI"].std()),
            "rom_pct": float(dm["rom_pct"].mean()), "active_effort": float(dm["active_effort"].mean()),
            "peak_spast_Nm": float(dm["peak_spast_Nm"].mean()), "peak_fatigue": float(dm["peak_fatigue"].mean()),
            "slacking_pct": float(dm["slacking_pct"].mean()), "sparc": float(dm["sparc"].mean()),
            "median_diff_vs_P4": desc_ti["median_diff_vs_P4"],
            "n_profiles_P4_better": desc_ti["n_profiles_P4_better"],
            "sparc_median_diff_vs_P4": sp_med,
            "n_profiles_P4_smoother": sp_n_bet,
        })
    return df, pd.DataFrame(sum_rows)


def run_plant_mismatch_stress_suite(
    profiles: List[Dict],
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate P4 vs baselines (including fair speed-matched comparators) under Parametric + Structural Mismatch."""
    regimes = [
        ("Nominal_0pct", 0.00, False),
        ("Param_15pct", 0.15, False),
        ("Param_25pct", 0.25, False),
        ("Param_35pct", 0.35, False),
        ("Structural_20pct_NL", 0.20, True),
    ]
    eval_protos = [
        "P1_CPM", "P2_Fixed_EMG", "P3_Standard_AAN", "P3_SafeSpeed_AAN",
        "Abl2_wo_4D_TwinCalib", "Abl2_MatchedSpeed", "P4_FS_AAN_Twin",
    ]

    rows = []
    for reg_name, rel_err, is_struct in regimes:
        print(f"Plant mismatch {reg_name}", flush=True)
        for p_idx, p in enumerate(profiles):
            for sd in seeds:
                rng = np.random.default_rng(10000 + p_idx * 97 + sd * 13 + int(rel_err * 1000) + (777 if is_struct else 0))
                true_p = perturb_plant_profile(p, rel_err=rel_err, rng=rng, structural=is_struct)
                for proto in eval_protos:
                    res = simulate_clinical_session(p, proto, seed=sd, true_plant_profile=true_p)
                    rows.append({
                        "regime": reg_name, "rel_err": rel_err, "structural": int(is_struct),
                        "subject": p["subject"], "protocol": proto, "seed": sd,
                        "TI": res["TI"], "TI_unclipped": res["TI_unclipped"],
                        "rom_pct": res["rom_pct"], "active_effort": res["active_effort"],
                        "peak_spast_Nm": res["peak_spast_Nm"], "peak_fatigue": res["peak_fatigue"],
                        "slacking_pct": res["slacking_pct"], "sparc": res["sparc"],
                    })

    df = pd.DataFrame(rows)
    sub_avg = df.groupby(["regime", "subject", "protocol"], as_index=False)[
        ["TI", "TI_unclipped", "rom_pct", "active_effort", "peak_spast_Nm", "peak_fatigue", "slacking_pct", "sparc"]
    ].mean()

    sum_rows = []
    for reg_name, _, _ in regimes:
        dr = sub_avg[sub_avg["regime"] == reg_name]
        p4 = dr[dr["protocol"] == "P4_FS_AAN_Twin"].sort_values("subject")
        for proto in eval_protos:
            dm = dr[dr["protocol"] == proto].sort_values("subject")
            runs = df[(df["regime"] == reg_name) & (df["protocol"] == proto)]
            desc = _descriptive_vs_p4(p4["TI"].to_numpy(), dm["TI"].to_numpy()) if proto != "P4_FS_AAN_Twin" else {
                "median_diff_vs_P4": 0.0, "iqr_diff_lo": 0.0, "iqr_diff_hi": 0.0,
                "cliffs_delta_vs_P4": 0.0, "n_profiles_P4_better": 0,
            }
            sum_rows.append({
                "regime": reg_name, "protocol": proto,
                "TI_mean": float(dm["TI"].mean()), "TI_sd": float(dm["TI"].std()),
                "TI_unclipped_mean": float(dm["TI_unclipped"].mean()),
                "rom_pct": float(dm["rom_pct"].mean()), "active_effort": float(dm["active_effort"].mean()),
                "peak_spast_Nm": float(dm["peak_spast_Nm"].mean()), "peak_fatigue": float(dm["peak_fatigue"].mean()),
                "max_peak_spast_Nm": float(runs["peak_spast_Nm"].max()),
                "max_peak_fatigue": float(runs["peak_fatigue"].max()),
                "n_runs": int(len(runs)),
                "n_fatigue_above_0_36": int((runs["peak_fatigue"] > 0.36).sum()),
                "n_spast_above_0_14": int((runs["peak_spast_Nm"] >= 0.14).sum()),
                "n_either_safety_breach": int(((runs["peak_fatigue"] > 0.36) | (runs["peak_spast_Nm"] >= 0.14)).sum()),
                "slacking_pct": float(dm["slacking_pct"].mean()), "sparc": float(dm["sparc"].mean()),
                **desc,
            })
    return df, pd.DataFrame(sum_rows)


def run_ti_weight_sensitivity(
    matched_df: pd.DataFrame,
    n_draws: int = 200,
    perturb_pct: float = 0.30,
    thresh_perturb_pct: float = 0.20,
    seed: int = 2026,
) -> Tuple[pd.DataFrame, Dict]:
    """200-draw joint weight (+/-30%) AND penalty-threshold (+/-20%) sensitivity on unclipped & clipped TI."""
    base_w = np.array([0.52, 42.0, 48.0, 75.0, 0.40], dtype=float)
    rng = np.random.default_rng(seed)
    sub_avg = matched_df.groupby(["subject", "protocol"], as_index=False)[
        ["rom_pct", "active_effort", "peak_spast_Nm", "peak_fatigue", "slacking_pct"]
    ].mean()
    protos = sorted(sub_avg["protocol"].unique())

    draw_rows = []
    p4_wins = 0
    margins, unclipped_margins = [], []
    for d in range(n_draws):
        w_t = tuple(float(x) for x in base_w * rng.uniform(1.0 - perturb_pct, 1.0 + perturb_pct, size=5))
        sp_sc = float(0.35 * rng.uniform(1.0 - thresh_perturb_pct, 1.0 + thresh_perturb_pct))
        mf_th = float(0.36 * rng.uniform(1.0 - thresh_perturb_pct, 1.0 + thresh_perturb_pct))
        scores, scores_u, per_sub = {}, {}, {}
        for proto in protos:
            dm = sub_avg[sub_avg["protocol"] == proto].sort_values("subject")
            pairs = [
                compute_ti_components(r.rom_pct, r.active_effort, r.peak_spast_Nm, r.peak_fatigue, r.slacking_pct, w_t, sp_sc, mf_th)
                for r in dm.itertuples()
            ]
            vals = np.array([pr[0] for pr in pairs])
            vals_u = np.array([pr[1] for pr in pairs])
            scores[proto] = float(vals.mean())
            scores_u[proto] = float(vals_u.mean())
            per_sub[proto] = vals

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        winner, runner_up = ranked[0][0], ranked[1][0]
        if winner == "P4_FS_AAN_Twin":
            p4_wins += 1
        cmp = runner_up if winner == "P4_FS_AAN_Twin" else winner
        margin = scores["P4_FS_AAN_Twin"] - scores[cmp]
        margin_u = scores_u["P4_FS_AAN_Twin"] - scores_u[cmp]
        margins.append(margin)
        unclipped_margins.append(margin_u)
        n_win_sub = int(np.sum(per_sub["P4_FS_AAN_Twin"] > per_sub[cmp]))
        draw_rows.append({
            "draw": d, "winner": winner, "runner_up": runner_up,
            "P4_TI": scores["P4_FS_AAN_Twin"], "runner_up_TI": scores[runner_up],
            "margin_vs_runner_up": margin, "unclipped_margin_vs_runner_up": margin_u,
            "n_profiles_P4_ahead": n_win_sub,
            "spast_scale": sp_sc, "mf_thresh": mf_th,
            "w_rom": w_t[0], "w_work": w_t[1], "w_spast": w_t[2], "w_fat": w_t[3], "w_slack": w_t[4],
        })

    summary = {
        "n_draws": n_draws, "perturb_pct": perturb_pct, "thresh_perturb_pct": thresh_perturb_pct,
        "P4_rank1_win_rate_pct": 100.0 * p4_wins / n_draws,
        "mean_margin_over_runner_up": float(np.mean(margins)),
        "min_margin_over_runner_up": float(np.min(margins)),
        "min_unclipped_margin_over_runner_up": float(np.min(unclipped_margins)),
    }
    return pd.DataFrame(draw_rows), summary


def run_slacking_recovery_stress(
    profiles: List[Dict],
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    init_p_floor: float = 115.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Steady-state (Cycles 4-14) Over-Assistance Slacking Recovery (115 kPa floor, descriptive effect sizes)."""
    rows, cyc_rows = [], []
    for p in profiles:
        for proto in ("Abl4_wo_SlackingAdapt", "P4_FS_AAN_Twin"):
            for sd in seeds:
                res = simulate_clinical_session(p, proto, seed=sd, init_p_floor=init_p_floor)
                rows.append({
                    "subject": p["subject"], "protocol": proto, "seed": sd,
                    "ss_TI": res["ss_TI"], "ss_slacking_pct": res["ss_slacking_pct"],
                    "ss_active_effort": res["ss_active_effort"], "ss_pressure_kPa": res["ss_pressure_kPa"],
                    "ss_rom_pct": res["ss_rom_pct"], "full_TI": res["TI"],
                })
                for c_idx, (sl, pr, ef) in enumerate(zip(res["cyc_slacking_pct"], res["cyc_pressure_kPa"], res["cyc_active_effort"])):
                    cyc_rows.append({
                        "subject": p["subject"], "protocol": proto, "seed": sd,
                        "cycle": c_idx + 1, "slacking_pct": sl, "pressure_kPa": pr, "active_effort": ef,
                    })

    df = pd.DataFrame(rows)
    cyc_df = pd.DataFrame(cyc_rows)
    sub_avg = df.groupby(["subject", "protocol"], as_index=False)[
        ["ss_TI", "ss_slacking_pct", "ss_active_effort", "ss_pressure_kPa", "ss_rom_pct", "full_TI"]
    ].mean()

    p4 = sub_avg[sub_avg["protocol"] == "P4_FS_AAN_Twin"].sort_values("subject")
    a4 = sub_avg[sub_avg["protocol"] == "Abl4_wo_SlackingAdapt"].sort_values("subject")
    desc_ti = _descriptive_vs_p4(p4["ss_TI"].to_numpy(), a4["ss_TI"].to_numpy())
    sl_diff = p4["ss_slacking_pct"].to_numpy() - a4["ss_slacking_pct"].to_numpy()

    sum_df = pd.DataFrame([
        {
            "protocol": proto,
            "ss_TI_mean": float(dm["ss_TI"].mean()), "ss_TI_sd": float(dm["ss_TI"].std()),
            "ss_slacking_pct": float(dm["ss_slacking_pct"].mean()),
            "ss_active_effort": float(dm["ss_active_effort"].mean()),
            "ss_pressure_kPa": float(dm["ss_pressure_kPa"].mean()),
            "ss_rom_pct": float(dm["ss_rom_pct"].mean()),
            "median_ss_TI_diff_vs_P4": desc_ti["median_diff_vs_P4"] if proto != "P4_FS_AAN_Twin" else 0.0,
            "median_ss_slacking_diff": float(np.median(sl_diff)) if proto != "P4_FS_AAN_Twin" else 0.0,
            "n_profiles_P4_less_slacking": int(np.sum(sl_diff < -1e-6)) if proto != "P4_FS_AAN_Twin" else 0,
        }
        for proto, dm in [("Abl4_wo_SlackingAdapt", a4), ("P4_FS_AAN_Twin", p4)]
    ])
    return df, sum_df, cyc_df


def run_fig8_observer_trace(profiles: List[Dict]) -> Dict:
    """ST01 mismatch trace used by Fig. 8. Does not rebuild the Fig. 9 pressure grid."""
    p_spast = max(profiles, key=lambda x: x["gamma_spast"])
    true_spast = dict(p_spast)
    true_spast["F_rate"] = float(p_spast["F_rate"]) * 1.20
    true_spast["alpha_ext"] = float(p_spast["alpha_ext"]) * 0.85
    true_spast["K_pass"] = float(p_spast["K_pass"]) * 1.20
    true_spast["v_reflex_th"] = float(p_spast["v_reflex_th"]) * 0.85

    trace_run = simulate_clinical_session(
        p_spast, "P4_FS_AAN_Twin", seed=0, init_p_floor=100.0,
        true_plant_profile=true_spast, return_trace=True,
    )
    trace = trace_run["trace"]
    mf = np.array(trace["mf"])
    sl = np.array(trace["slk"])
    return {
        "subject": p_spast["subject"],
        "mismatch_regime": "Exact_20pct_F_rate",
        "F_rate_mismatch_pct": 20.0,
        "init_p_floor_kPa": 100.0,
        "mf_rmse": float(np.sqrt(np.mean((mf - np.array(trace["mf_hat"])) ** 2))),
        "slk_rmse": float(np.sqrt(np.mean((sl - np.array(trace["slk_hat"])) ** 2))),
        "peak_slacking": float(sl.max()),
        "peak_spast_Nm": float(max(trace["spast"])),
        **trace,
    }


def run_dual_state_and_sweet_spots(profiles: List[Dict]) -> Tuple[Dict, pd.DataFrame]:
    """Generate active 4-track +20.0% F_rate mismatched Observer trace (Fig 8) and 15x15 Sweet Spots (Fig 9)."""
    p_spast = max(profiles, key=lambda x: x["gamma_spast"])
    p_stiff = max(profiles, key=lambda x: x["K_pass"])
    obs_bundle = run_fig8_observer_trace(profiles)

    speeds = np.linspace(14.0, 56.0, 15)
    pressures = np.linspace(25.0, 135.0, 15)
    ss_rows = []
    for label, prof in [("Spasticity_Dom", p_spast), ("Stiffness_Dom", p_stiff)]:
        for spd in speeds:
            print(f"Control grid {label}, speed={spd:g}", flush=True)
            for pk in pressures:
                r = simulate_clinical_session(
                    prof, "P4_FS_AAN_Twin", seed=0, n_cycles=6,
                    custom_speed_dps=float(spd), custom_pressure_kpa=float(pk),
                )
                ss_rows.append({
                    "archetype": label, "subject": prof["subject"],
                    "v_reflex_th": float(prof["v_reflex_th"]),
                    "K_pass": float(prof["K_pass"]),
                    "vel_cap": float(spd), "assist_gain": float(pk), "TI": r["TI"],
                    "peak_spast_Nm": r["peak_spast_Nm"], "peak_fatigue": r["peak_fatigue"],
                })
    return obs_bundle, pd.DataFrame(ss_rows)


def run_decoder_in_loop_benchmark(
    profiles: List[Dict],
    loro_per_seed_df: pd.DataFrame,
    loto_per_seed_df: pd.DataFrame,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    model_name: str = "Hybrid_PINN_NMS",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Replay 25 Hz out-of-sample error/PI blocks. No online EMG inference or test-error tuning."""
    ids = [str(p["subject"]) for p in profiles]
    if not ids or len(set(ids)) != len(ids) or not len(seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Require unique profiles and simulation seeds")

    def collect(frame, keys):
        required = {"model", "subject", "seed", "replay_25hz_json", "rmse_deg", *keys}
        if missing := required.difference(frame.columns):
            raise ValueError(f"Rebuild stage2a and stage2c_p2, missing {sorted(missing)}")
        data = frame[frame["model"] == model_name].copy()
        if "group" in keys:
            data = data[data["group"] == "Stroke_Paretic"]
        data["subject"] = data["subject"].astype(str)
        index = ["subject", "seed", *keys]
        if "held_task" in keys:
            expected_tasks = set(data["held_task"])
            if any(set(group["held_task"]) != expected_tasks for _, group in data.groupby("subject")):
                raise ValueError("Incomplete LOTO task coverage across profiles")
        if (set(data["subject"]) != set(ids) or data.duplicated(index).any()
                or data[index].isna().any().any()):
            raise ValueError("Unpaired subjects, missing keys or duplicate decoder folds")
        expected = set(data["seed"])
        bank = {}
        for sid, group in data.sort_values(index).groupby("subject"):
            blocks = []
            for _, fold in group.groupby(keys[0]):
                if set(fold["seed"]) != expected:
                    raise ValueError(f"Incomplete decoder seeds for {sid}")
            for row in group.itertuples():
                if not isinstance(row.replay_25hz_json, str):
                    raise ValueError(f"Missing decoder replay for {sid}")
                trials = json.loads(row.replay_25hz_json)
                if not trials:
                    raise ValueError(f"Empty decoder replay for {sid}")
                rmses = []
                for trial in trials:
                    arr = np.asarray(trial, float)
                    if (arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 2
                            or not np.isfinite(arr).all() or np.any(arr[:, 1] <= 0)):
                        raise ValueError(f"Invalid paired residuals/intervals for {sid}")
                    rmses.append(np.sqrt(np.mean(arr[:, 0] ** 2)))
                    blocks.append(np.column_stack((arr, np.arange(len(arr)) == 0)))
                if not np.isclose(np.mean(rmses), row.rmse_deg, atol=1e-5):
                    raise ValueError(f"Replay does not reproduce reported RMSE for {sid}")
            bank[sid] = blocks
        return bank, expected

    fixed, fixed_seeds = collect(loro_per_seed_df, ["group"])
    ood, ood_seeds = collect(loto_per_seed_df, ["held_task"])
    if fixed_seeds != ood_seeds:
        raise ValueError("Inconsistent decoder seeds across conditions")
    conditions = [
        ("Ideal_Feedback", "ideal", False),
        ("Decoder_InLoop_LORO", "loro", False),
        ("Decoder_InLoop_LORO_PIGuard", "loro", True),
        ("Decoder_InLoop_LOTO_OOD", "loto", False),
        ("Decoder_InLoop_LOTO_OOD_PIGuard", "loto", True),
    ]
    rows = []
    for p in profiles:
        sid = str(p["subject"])
        print(f"Decoder error replay {sid}", flush=True)
        for cond, mode, pi_guard in conditions:
            for sd in seeds:
                if mode == "ideal":
                    # Match sampling, zero-order hold and velocity smoothing in the reference.
                    fb = {"trace": np.zeros((1, 3)), "pi_guard": False}
                else:
                    blocks = (fixed if mode == "loro" else ood)[sid]
                    order = np.random.default_rng(sd).permutation(len(blocks))
                    fb = {"trace": np.concatenate([blocks[i] for i in order]), "pi_guard": pi_guard}
                res = simulate_clinical_session(p, "P4_FS_AAN_Twin", seed=sd, decoder_feedback=fb)
                rows.append({
                    "subject": sid, "condition": cond, "seed": sd,
                    "injected_rmse_deg": res["injected_rmse_deg"],
                    "pi_halfwidth_deg": res["pi_halfwidth_deg"],
                    "decoder_updates": res["decoder_updates"], "pi_guard": int(pi_guard),
                    "TI": res["TI"], "rom_pct": res["rom_pct"], "active_effort": res["active_effort"],
                    "peak_spast_Nm": res["peak_spast_Nm"], "peak_fatigue": res["peak_fatigue"],
                    "slacking_pct": res["slacking_pct"], "sparc": res["sparc"],
                })
    df = pd.DataFrame(rows)
    sub_avg = df.groupby(["subject", "condition"], as_index=False)[
        ["injected_rmse_deg", "pi_halfwidth_deg", "TI", "rom_pct", "active_effort", "peak_spast_Nm", "peak_fatigue", "slacking_pct", "sparc"]
    ].mean()
    ideal_sub = sub_avg[sub_avg["condition"] == "Ideal_Feedback"].sort_values("subject")
    sum_rows = []
    for cond, _, _ in conditions:
        dm = sub_avg[sub_avg["condition"] == cond].sort_values("subject")
        runs = df[df["condition"] == cond]
        diff = dm["TI"].to_numpy() - ideal_sub["TI"].to_numpy()
        sum_rows.append({
            "condition": cond,
            "injected_rmse_mean_deg": float(dm["injected_rmse_deg"].mean()),
            "pi_halfwidth_mean_deg": float(dm["pi_halfwidth_deg"].mean()),
            "TI_mean": float(dm["TI"].mean()), "TI_sd": float(dm["TI"].std()),
            "median_delta_TI_vs_ideal": float(np.median(diff)),
            "rom_pct": float(dm["rom_pct"].mean()), "active_effort": float(dm["active_effort"].mean()),
            "peak_spast_Nm": float(dm["peak_spast_Nm"].mean()), "peak_fatigue": float(dm["peak_fatigue"].mean()),
            "max_peak_spast_Nm": float(runs["peak_spast_Nm"].max()),
            "max_peak_fatigue": float(runs["peak_fatigue"].max()),
            "n_spast_breaches": int((runs["peak_spast_Nm"] >= 0.14).sum()),
            "n_fatigue_breaches": int((runs["peak_fatigue"] > 0.36).sum()),
            "n_either_breach": int(((runs["peak_fatigue"] > 0.36) | (runs["peak_spast_Nm"] >= 0.14)).sum()),
            "n_runs": int(len(runs)),
            "slacking_pct": float(dm["slacking_pct"].mean()), "sparc": float(dm["sparc"].mean()),
        })
    return df, pd.DataFrame(sum_rows)


def run_dose_matched_microrest_benchmark(
    profiles: List[Dict],
    target_active_cycles: int = 14,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compare micro-rest at fixed 14 total cycles vs. dose-matched 14 active extension cycles."""
    if target_active_cycles != 14:
        raise ValueError("The prespecified 14Act benchmark requires target_active_cycles=14")
    if not profiles or not len(seeds) or len(set(seeds)) != len(seeds) or len({str(p["subject"]) for p in profiles}) != len(profiles):
        raise ValueError("Require unique profiles and seeds")
    specs = [
        ("Abl3_wo_MicroRest_14Act", "Abl3_wo_MicroRest", 14, 14),
        ("P4_FS_AAN_FixedTime_14Tot", "P4_FS_AAN_Twin", None, 14),
        ("P4_FS_AAN_DoseMatched_14Act", "P4_FS_AAN_Twin", int(target_active_cycles), 36),
        ("Abl2_MatchedSpeed_DoseMatched_14Act", "Abl2_MatchedSpeed", int(target_active_cycles), 36),
    ]
    rows = []
    for p in profiles:
        print(f"Dose matching {p['subject']}", flush=True)
        for cond, proto, tgt_act, n_cyc in specs:
            for sd in seeds:
                res = simulate_clinical_session(
                    p, proto, seed=sd, n_cycles=n_cyc,
                    target_active_cycles=tgt_act, max_cycles=n_cyc,
                )
                rows.append({
                    "subject": str(p["subject"]), "condition": cond, "seed": sd,
                    "n_active_cycles": res["n_active_cycles"], "n_rest_cycles": res["n_rest_cycles"],
                    "total_cycles": res["total_cycles"], "session_duration_s": res["session_duration_s"],
                    "rom_pct": res["rom_pct"], "active_effort": res["active_effort"],
                    "work_per_active_cycle_j": res["work_per_active_cycle_j"],
                    "peak_spast_Nm": res["peak_spast_Nm"], "peak_fatigue": res["peak_fatigue"],
                    "slacking_pct": res["slacking_pct"], "sparc": res["sparc"], "TI": res["TI"],
                })
    df = pd.DataFrame(rows)
    sub_avg = df.groupby(["subject", "condition"], as_index=False).mean(numeric_only=True)
    base = sub_avg[sub_avg["condition"] == "Abl3_wo_MicroRest_14Act"].sort_values("subject")
    sum_rows = []
    for cond, _, _, _ in specs:
        dm = sub_avg[sub_avg["condition"] == cond].sort_values("subject")
        sum_rows.append({
            "condition": cond,
            "n_active_cycles": float(dm["n_active_cycles"].mean()),
            "n_rest_cycles": float(dm["n_rest_cycles"].mean()),
            "total_cycles": float(dm["total_cycles"].mean()),
            "session_duration_s": float(dm["session_duration_s"].mean()),
            "TI_mean": float(dm["TI"].mean()), "TI_sd": float(dm["TI"].std()),
            "rom_pct": float(dm["rom_pct"].mean()),
            "active_effort": float(dm["active_effort"].mean()),
            "work_per_active_cycle_j": float(dm["work_per_active_cycle_j"].mean()),
            "peak_spast_Nm": float(dm["peak_spast_Nm"].mean()),
            "peak_fatigue": float(dm["peak_fatigue"].mean()),
            "median_delta_fatigue_vs_wo_rest": float(np.median(dm["peak_fatigue"].to_numpy() - base["peak_fatigue"].to_numpy())),
            "median_delta_work_vs_wo_rest": float(np.median(dm["active_effort"].to_numpy() - base["active_effort"].to_numpy())),
            "n_profiles_lower_fatigue": int(np.sum(dm["peak_fatigue"].to_numpy() < base["peak_fatigue"].to_numpy() - 1e-6)),
            "n_profiles_higher_work": int(np.sum(dm["active_effort"].to_numpy() > base["active_effort"].to_numpy() + 1e-6)),
            "sparc": float(dm["sparc"].mean()),
        })
    return df, pd.DataFrame(sum_rows)
