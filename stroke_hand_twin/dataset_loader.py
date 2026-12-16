"""Figshare Lucchetti 2025 Loader with Strictly Train-Only Normalization (Zero Test Leakage).

Collection 7720187 (Scientific Data 2025, CC BY 4.0):
  - 10 bilateral post-stroke patients (ST01-ST10): paretic (`DataULpleg`) & intact (`DataULnonpleg`)
  - 10 healthy controls (HS01-HS10): dominant (`DataULdom`)
  - 12-ch sEMG (1000 Hz) + 19 3D joint angles (125 Hz) across 6 ADL tasks x 5 repetitions.

Zero-Leakage Guarantee:
  `load_subject_trials_raw()` stores un-normalized 25 Hz EMG envelopes (`u12_raw`).
  Per-channel 95th-percentile scaling (`ch_p95`) and Buchanan activation are computed strictly on
  training trials inside `fit_apply_train_only_scaling()` with zero test-set leakage.
"""
from __future__ import annotations

import copy
import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import butter, filtfilt, freqz, group_delay, resample_poly, sosfilt

ANGLE_NAMES = [
    "ScapFlx", "ScapLatBend", "ScapRot", "ShoulderFlx", "ShoulderAdd", "ShoulderRot",
    "ElbowFlx", "ElbowAdd", "ElbowRot", "WristFlx", "WristUlnDev", "WristPron",
    "TIPF", "TAP", "TAB", "MCPF2", "PIPF2", "MCPF5", "PIPF5",
]
LX_FLIP_CHANNELS = {"ScapRot", "ScapLatBend", "PIPF2", "PIPF5", "MCPF2", "MCPF5", "TAP"}
EMG_NAMES = [
    "DELPOS", "DELML", "DELANT", "TRICP", "BICEP",
    "FLXCRR", "FLXDIGS", "EXTCRR", "EXTDIGC", "ABDPOL", "FDORS", "ADDMIG",
]
FS_SIM = 25.0


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_figshare_lucchetti2025(out_dir: Path, max_workers: int = 6) -> List[Path]:
    """Download and MD5-verify all 22 files of Figshare Collection 7720187 (run on Google Colab)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "curl/8.0"}
    arts = json.loads(urllib.request.urlopen(urllib.request.Request(
        "https://api.figshare.com/v2/collections/7720187/articles?page_size=50", headers=headers
    ), timeout=30).read().decode("utf-8"))

    items = []
    for art in arts:
        det = json.loads(urllib.request.urlopen(urllib.request.Request(
            f"https://api.figshare.com/v2/articles/{art['id']}", headers=headers
        ), timeout=30).read().decode("utf-8"))
        for f in det.get("files", []):
            items.append({"name": f["name"], "size": int(f["size"]), "url": f["download_url"], "md5": f.get("computed_md5", "")})

    def _fetch(it: Dict) -> str:
        dest = out_dir / it["name"]
        if dest.is_file() and dest.stat().st_size == it["size"] and (not it["md5"] or _md5_file(dest) == it["md5"]):
            return f"CACHED {it['name']}"
        last_err = ""
        for _ in range(3):
            tmp = out_dir / (it["name"] + ".part")
            try:
                with urllib.request.urlopen(urllib.request.Request(it["url"], headers=headers), timeout=180) as r, tmp.open("wb") as fp:
                    while True:
                        buf = r.read(1 << 20)
                        if not buf:
                            break
                        fp.write(buf)
                if tmp.stat().st_size == it["size"] and (not it["md5"] or _md5_file(tmp) == it["md5"]):
                    tmp.replace(dest)
                    return f"OK     {it['name']} ({it['size'] / (1024 * 1024):.1f} MB)"
                tmp.unlink(missing_ok=True)
            except Exception as exc:
                tmp.unlink(missing_ok=True)
                last_err = str(exc)
        raise RuntimeError(f"Failed downloading {it['name']}: {last_err}")

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for msg in pool.map(_fetch, sorted(items, key=lambda x: x["name"])):
            print(msg)
    return sorted(out_dir.glob("*.mat"))


def interp_1d(x: np.ndarray) -> np.ndarray:
    """Per-channel NaN-safe 1D linear interpolation before multi-joint averaging."""
    arr = np.asarray(x, dtype=float).copy()
    good = np.isfinite(arr)
    if good.sum() < 2:
        return np.zeros_like(arr)
    idx = np.arange(len(arr))
    return np.interp(idx, idx[good], arr[good])


def emg_envelope_25hz(
    raw_emg: np.ndarray,
    fs_e: float = 1000.0,
    fs_out: float = FS_SIM,
    causal: bool = False,
) -> np.ndarray:
    """Linear EMG envelope (20-450 Hz bandpass -> full-wave rectify -> 6 Hz lowpass -> 25 Hz).

    When `causal=False` (default): standard offline SENIAM zero-phase `filtfilt` + `resample_poly`.
    When `causal=True`: strictly causal online `sosfilt` + causal integer decimation (zero future lookahead!).
    """
    if (not np.isfinite([fs_e, fs_out]).all() or fs_e <= 900 or not 0 < fs_out <= fs_e
            or not np.isclose(fs_e / fs_out, round(fs_e / fs_out), rtol=0)):
        raise ValueError("EMG needs Nyquist above 450 Hz and integer decimation")
    raw = np.nan_to_num(np.asarray(raw_emg, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    factor = max(1, int(round(fs_e / fs_out)))
    if causal:
        sos_bp = butter(4, [20.0 / (0.5 * fs_e), 450.0 / (0.5 * fs_e)], btype="band", output="sos")
        sos_lp = butter(4, 6.0 / (0.5 * fs_e), btype="low", output="sos")
        env = np.zeros_like(raw)
        for c in range(raw.shape[0]):
            sig = raw[c]
            # Strictly causal bandpass (removes DC naturally without using future mean!) -> rectify -> causal 6 Hz LP
            bp = sosfilt(sos_bp, sig)
            env[c] = np.maximum(sosfilt(sos_lp, np.abs(bp)), 0.0)
        return np.maximum(env[:, ::factor], 0.0)

    b_bp, a_bp = butter(4, [20.0 / (0.5 * fs_e), 450.0 / (0.5 * fs_e)], btype="band")
    b_lp, a_lp = butter(4, 6.0 / (0.5 * fs_e), btype="low")
    env = np.zeros_like(raw)
    for c in range(raw.shape[0]):
        sig = raw[c] - np.mean(raw[c])
        if np.std(sig) < 1e-12:
            continue
        env[c] = np.maximum(filtfilt(b_lp, a_lp, np.abs(filtfilt(b_bp, a_bp, sig))), 0.0)
    return np.maximum(resample_poly(env, up=1, down=factor, axis=1), 0.0)


def compute_causal_filter_group_delay(
    freqs_hz: Tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0),
    fs_emg: float = 1000.0,
    fs_kin: float = 125.0,
) -> pd.DataFrame:
    """Compute exact group delay (ms) of the 4th-order 6 Hz causal Butterworth IIR low-pass filters."""
    freqs = np.asarray(freqs_hz, dtype=float)
    if (not np.isfinite([fs_emg, fs_kin]).all() or min(fs_emg, fs_kin) <= 12
            or freqs.ndim != 1 or not freqs.size or not np.isfinite(freqs).all()
            or np.any((freqs <= 0) | (freqs >= min(fs_emg, fs_kin) / 2))):
        raise ValueError("Expected positive frequencies below both Nyquist limits and fs > 12 Hz")
    rows = [{"freq_hz": f} for f in freqs]
    for prefix, fs in (("emg", fs_emg), ("kin", fs_kin)):
        # Section phases are continuous from DC to -pi for these low-pass biquads.
        delay = np.zeros_like(freqs)
        phase = np.zeros_like(freqs)
        for section in butter(4, 6.0, fs=fs, output="sos"):
            b, a = section[:3], section[3:]
            delay += group_delay((b, a), w=freqs, fs=fs)[1]
            phase += np.angle(freqz(b, a, worN=freqs, fs=fs)[1])
        for i, row in enumerate(rows):
            row[f"{prefix}_6hz_lp_group_delay_ms"] = delay[i] * 1000 / fs
            row[f"{prefix}_6hz_lp_phase_delay_ms"] = -phase[i] * 1000 / (2 * np.pi * freqs[i])
    return pd.DataFrame(rows)


def buchanan_activation(
    u: np.ndarray,
    dt: float = 1.0 / FS_SIM,
    tau_act: float = 0.045,
    tau_deact: float = 0.075,
    shape_A: float = -0.5,
) -> np.ndarray:
    """Causal muscle excitation-to-activation dynamics (Buchanan et al., JAB 2004)."""
    u_c = np.clip(np.asarray(u, dtype=float), 0.0, 2.0)
    a = np.zeros_like(u_c)
    if len(u_c) == 0:
        return a
    a[0] = u_c[0]
    for k in range(1, len(u_c)):
        tau = tau_act if u_c[k] >= a[k - 1] else tau_deact
        a[k] = np.clip(a[k - 1] + dt * (u_c[k] - a[k - 1]) / max(tau, 1e-3), 0.0, 2.0)
    if abs(shape_A) > 1e-6:
        a = (np.exp(shape_A * a) - 1.0) / (np.exp(shape_A) - 1.0)
    return np.clip(a, 0.0, 2.5)


def load_subject_trials_raw(
    mat_path: Path,
    use_nonpleg: bool = False,
    fs_out: float = FS_SIM,
    max_len: int = 500,
    causal_emg: bool = False,
) -> Tuple[List[Dict], Dict]:
    """Load UN-NORMALIZED raw 25 Hz EMG envelopes + hand angles (scaling deferred strictly to train split!)."""
    d = sio.loadmat(mat_path, struct_as_record=False, squeeze_me=True)
    s = d["s"]
    sid = mat_path.stem
    is_stroke = sid.startswith("ST")
    # Healthy subjects have no CMSA stage in this loader. 6 is a nominal code, not stage 7 (normal).
    lca = int(np.asarray(getattr(s, "L_CA", 6)).reshape(-1)[0]) if is_stroke else 6

    if is_stroke:
        if use_nonpleg:
            tasks = list(np.atleast_1d(s.DataULnonpleg))
            hemi = str(getattr(s, "HemiSide", "RX")).strip()
            side = "RX" if hemi == "LX" else "LX"
            group = "Stroke_Intact"
        else:
            tasks = list(np.atleast_1d(s.DataULpleg))
            side = str(getattr(s, "HemiSide", "RX")).strip()
            group = "Stroke_Paretic"
    else:
        tasks = list(np.atleast_1d(s.DataULdom))
        side = str(getattr(s, "DomSide", "RX")).strip()
        group = "Healthy"

    fs_k = float(getattr(s, "KinFreq", 125.0))
    fs_e = float(getattr(s, "EmgFreq", 1000.0))
    if (not np.isfinite([fs_e, fs_k, fs_out]).all() or not 0 < fs_out <= min(fs_e, fs_k)
            or any(not np.isclose(fs / fs_out, round(fs / fs_out), rtol=0) for fs in (fs_e, fs_k))):
        raise ValueError("Integer decimation required for synchronized EMG and angle frames")
    down_e, down_k = int(round(fs_e / fs_out)), int(round(fs_k / fs_out))
    trials: List[Dict] = []
    for t_idx, tk in enumerate(tasks):
        angles = np.asarray(tk.Angles, dtype=float)[15:19].copy()
        for i in range(4):
            if side == "LX" and ANGLE_NAMES[i + 15] in LX_FLIP_CHANNELS:
                angles[i] *= -1
        raw = np.asarray(tk.EMG)
        n_min = min((angles.shape[1] + down_k - 1) // down_k, (raw.shape[1] + down_e - 1) // down_e)
        if causal_emg:
            env = emg_envelope_25hz(raw, fs_e=fs_e, fs_out=fs_out, causal=True)
            # Forward fill only. Leading missing values use zero, like the IIR initial state.
            for channel in angles:
                idx = np.maximum.accumulate(np.where(np.isfinite(channel), np.arange(channel.size), -1))
                channel[:] = np.where(idx >= 0, channel[idx], 0.0)
            sos_k = butter(4, 6.0, fs=fs_k, output="sos")
            hand_ds = sosfilt(sos_k, angles.mean(axis=0))[::down_k]
        else:
            b_k, a_k = butter(4, 6.0, fs=fs_k)

        starts = np.atleast_1d(tk.Events.Start).astype(int) - 1
        ends = np.atleast_1d(tk.Events.End).astype(int) - 1
        if (len(starts) != len(ends) or np.any(ends < starts) or np.any(starts[1:] < ends[:-1])):
            raise ValueError(f"Invalid or overlapping trial events in {sid}, task {t_idx}")
        for r_idx in range(len(starts)):
            k0 = max(0, int(round(starts[r_idx] * fs_out / fs_k)))
            k1 = min(n_min, int(round(ends[r_idx] * fs_out / fs_k)))
            if k1 - k0 < 15:
                continue
            if k1 - k0 > max_len:
                k1 = k0 + max_len
            if causal_emg:
                u, theta = env[:, k0:k1], hand_ds[k0:k1]
            else:
                # Neither forward-backward filtering nor symmetric resampling may cross splits.
                segment = angles[:, k0 * down_k:k1 * down_k]
                hand = np.mean([interp_1d(ch) for ch in segment], axis=0)
                theta = resample_poly(filtfilt(b_k, a_k, hand), up=1, down=down_k, padtype="line")
                u = emg_envelope_25hz(raw[:, k0 * down_e:k1 * down_e], fs_e=fs_e, fs_out=fs_out, causal=False)
            if len(theta) != k1 - k0 or u.shape != (12, k1 - k0):
                raise ValueError(f"Invalid trial dimensions for {sid}, task {t_idx}, rep {r_idx}")
            trials.append({
                "start_frame": k0,
                "subject": sid if not use_nonpleg else f"{sid}_intact",
                "group": group,
                "is_stroke": is_stroke,
                "L_CA": lca,
                "task_idx": t_idx + 1,
                "rep_idx": r_idx + 1,
                "u12_raw": u.T.astype(np.float32),
                "theta": theta.astype(np.float32),
            })

    meta = {"subject": sid if not use_nonpleg else f"{sid}_intact", "group": group, "L_CA": lca, "is_stroke": is_stroke}
    return trials, meta


def fit_apply_train_only_scaling(
    train_trials: List[Dict],
    eval_trials: List[Dict],
    dt: float = 1.0 / FS_SIM,
) -> Tuple[List[Dict], List[Dict], np.ndarray]:
    """Compute per-channel 95th-percentile EMG scale STRICTLY on train_trials ONLY (zero test leakage!)."""
    cat_tr = np.concatenate([t["u12_raw"] for t in train_trials], axis=0)  # (N_tr_tot, 12)
    ch_p95 = np.percentile(cat_tr, 95, axis=0).astype(np.float64) + 1e-9

    def _transform(tlist: List[Dict]) -> List[Dict]:
        out = []
        for tr in tlist:
            item = {k: v for k, v in tr.items()}
            u12 = np.clip(tr["u12_raw"] / ch_p95[None, :], 0.0, 2.5).astype(np.float32)
            u_ext = (0.5 * (u12[:, 7] + u12[:, 8])).astype(np.float32)
            u_flx = (0.5 * (u12[:, 5] + u12[:, 6])).astype(np.float32)
            item["u12"] = u12
            item["u_ext_raw"] = u_ext
            item["u_flx_raw"] = u_flx
            item["a_ext"] = buchanan_activation(u_ext, dt=dt).astype(np.float32)
            item["a_flx"] = buchanan_activation(u_flx, dt=dt).astype(np.float32)
            out.append(item)
        return out

    return _transform(train_trials), _transform(eval_trials), ch_p95
