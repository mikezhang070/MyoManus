"""Strictly Causal Multi-Baseline Hand Kinematic Decoding & Personalization Benchmark Suite.

Evaluation design:
  1. Online Causal Mainline: all primary benchmarks run on strictly causal `sosfilt` EMG front-ends
     with strictly causal decoders (zero future EMG or network lookahead). Offline `filtfilt` is kept
     strictly as a separate sensitivity comparison (`run_offline_filtfilt_sensitivity`).
  2. Nested Validation Tuning + Out-of-Sample Split Conformal 90% PI Calibration:
     For the fixed temporal hold-out select learning rate on rep 2, refit on reps 1-2,
     calibrate on rep 3, then test on reps 4+. Frame dependence limits coverage claims.
  3. Explicit Initial-Angle Disclosure & Pure-sEMG Blind Control:
     `use_init_theta=True` (encoder-initialized at t=0) vs. `use_init_theta=False` (pure-sEMG
     blind mode using only training-set resting angle, zero test theta[0]).
  4. Objective Representative Trial Selection (`Fig 4`): selects the held-out stroke trial whose
     MyoManus RMSE is closest to the stroke cohort median.
  5. Estimated CPU `batch=1` component times (`emg_sosfilt + physics_ode + neural_step`).
  6. Two-Sided Primary Wilcoxon + Holm-Bonferroni (`p_2s`) reported alongside one-sided tests.
"""
from __future__ import annotations

import gc
import json
import os
import platform
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, sosfilt, sosfilt_zi
from scipy.stats import pearsonr, wilcoxon

from .dataset_loader import FS_SIM, buchanan_activation, fit_apply_train_only_scaling
from .neuromechanical_model import fit_physics_core_convex, simulate_physics_batch


def _begin_subject(sid, device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"Decoding {sid} on {device}", flush=True)


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _paired_wilcoxon(x, y, alternative):
    if not np.isfinite([x, y]).all():
        raise ValueError("Nonfinite paired contrast")
    if np.array_equal(x, y):
        return 0.0, 1.0
    return wilcoxon(x, y, alternative=alternative)


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, float(p) * (m - idx))
        running_max = max(running_max, adj)
        out[k] = running_max
    return out


class CausalChannelNorm(nn.Module):
    """Per-timestep channel LayerNorm on (B, C, T) tensors — strictly zero future leakage."""

    def __init__(self, channels: int):
        super().__init__()
        self.ln = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class CausalConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.08):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(c_in, c_out, kernel_size, dilation=dilation)
        self.norm1 = CausalChannelNorm(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel_size, dilation=dilation)
        self.norm2 = CausalChannelNorm(c_out)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.norm1(self.conv1(F.pad(x, (self.pad, 0))))))
        h = self.drop(F.gelu(self.norm2(self.conv2(F.pad(h, (self.pad, 0))))))
        return h + self.skip(x)


class CausalTCNBackbone(nn.Module):
    """Strictly causal dilated TCN (receptive field = 61 steps = 2.44 s at 25 Hz)."""

    def __init__(self, in_dim: int, hidden: int = 40):
        super().__init__()
        self.net = nn.Sequential(
            CausalConvBlock(in_dim, hidden, 3, 1),
            CausalConvBlock(hidden, hidden, 3, 2),
            CausalConvBlock(hidden, hidden, 3, 4),
            CausalConvBlock(hidden, hidden, 3, 8),
        )
        self.head = nn.Sequential(nn.Conv1d(hidden, 20, 1), nn.GELU(), nn.Conv1d(20, 2, 1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.head(self.net(x.transpose(1, 2)))
        return out[:, 0, :], out[:, 1, :]


class CausalLSTMBackbone(nn.Module):
    """Strictly unidirectional 2-layer causal LSTM."""

    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.rnn = nn.LSTM(in_dim, hidden, num_layers=2, batch_first=True, dropout=0.10, bidirectional=False)
        self.head = nn.Sequential(nn.Linear(hidden, 24), nn.GELU(), nn.Linear(24, 2))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h, _ = self.rnn(x)
        out = self.head(h)
        return out[:, :, 0], out[:, :, 1]


class CausalGRUBackbone(nn.Module):
    """Strictly unidirectional 2-layer causal GRU."""

    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.rnn = nn.GRU(in_dim, hidden, num_layers=2, batch_first=True, dropout=0.10, bidirectional=False)
        self.head = nn.Sequential(nn.Linear(hidden, 24), nn.GELU(), nn.Linear(24, 2))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h, _ = self.rnn(x)
        out = self.head(h)
        return out[:, :, 0], out[:, :, 1]


class CausalTransformerBackbone(nn.Module):
    """Strictly causal Transformer Encoder with upper-triangular lookahead attention mask."""

    def __init__(self, in_dim: int, d_model: int = 48, nhead: int = 4, num_layers: int = 2, max_len: int = 600):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=96, dropout=0.10, activation="gelu", batch_first=True
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(nn.Linear(d_model, 24), nn.GELU(), nn.Linear(24, 2))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        T = x.shape[1]
        h = self.proj(x) + self.pe[:, :T, :]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), diagonal=1)
        h = self.enc(h, mask=mask)
        out = self.head(h)
        return out[:, :, 0], out[:, :, 1]


def build_backbone(arch: str, in_dim: int) -> nn.Module:
    if arch == "tcn":
        return CausalTCNBackbone(in_dim)
    if arch == "lstm":
        return CausalLSTMBackbone(in_dim)
    if arch == "gru":
        return CausalGRUBackbone(in_dim)
    if arch == "transformer":
        return CausalTransformerBackbone(in_dim)
    raise ValueError(f"Unknown backbone architecture: {arch}")


def assert_model_strictly_causal(model: nn.Module, in_dim: int, seq_len: int = 64, t_split: int = 32, atol: float = 1e-5) -> float:
    """Perturb inputs strictly at t >= t_split and assert outputs for t < t_split are unchanged."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    torch.manual_seed(0)
    x1 = torch.randn(2, seq_len, in_dim, device=device)
    x2 = x1.clone()
    x2[:, t_split:, :] += 5.0 * torch.randn_like(x2[:, t_split:, :])
    with torch.no_grad():
        m1, s1 = model(x1)
        m2, s2 = model(x2)
    max_diff = float(max((m1[:, :t_split] - m2[:, :t_split]).abs().max().item(), (s1[:, :t_split] - s2[:, :t_split]).abs().max().item()))
    if was_training:
        model.train()
    if max_diff > atol:
        raise AssertionError(f"Causality violation in {type(model).__name__}: max_diff={max_diff:.3e} > {atol:.1e}")
    return max_diff


def make_batch_tensors(
    trials: List[Dict],
    phys_roll: List[Dict],
    use_physics_feats: bool = True,
    use_buchanan: bool = True,
    hybrid_residual: bool = True,
    use_init_theta: bool = True,
    train_theta_mean: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
    """Build padded sequence tensors from causal EMG + causal ODE forward rollout features."""
    B = len(trials)
    lens = [len(t["theta"]) for t in trials]
    Tmax = max(lens)
    ek, fk = ("a_ext", "a_flx") if use_buchanan else ("u_ext_raw", "u_flx_raw")
    n_feat = 19 if use_physics_feats else 15
    X = np.zeros((B, Tmax, n_feat), dtype=np.float32)
    Y_tgt = np.zeros((B, Tmax), dtype=np.float32)
    P_th = np.zeros((B, Tmax), dtype=np.float32)
    M = np.zeros((B, Tmax), dtype=np.float32)

    for i, (tr, ph) in enumerate(zip(trials, phys_roll, strict=True)):
        L = lens[i]
        th0 = float(tr["theta"][0]) if use_init_theta else float(train_theta_mean)
        base = np.column_stack([
            tr["u12"],
            tr[ek],
            tr[fk],
            np.full(L, th0 / 50.0, dtype=np.float32),
        ])  # 15 dims
        if use_physics_feats:
            pf = np.column_stack([
                (ph["theta"] - th0) / 50.0,
                ph["vel"] / 100.0,
                ph["tau_act"] / 20.0,
                ph["tau_spast"] / 20.0,
            ])
            feat = np.concatenate([base, pf], axis=1)
        else:
            feat = base
        X[i, :L] = feat
        P_th[i, :L] = ph["theta"]
        Y_tgt[i, :L] = (tr["theta"] - ph["theta"]) if hybrid_residual else (tr["theta"] - th0)
        M[i, :L] = 1.0

    return (
        torch.from_numpy(X),
        torch.from_numpy(Y_tgt),
        torch.from_numpy(P_th),
        torch.from_numpy(M),
        lens,
    )


def _velocity_lag_ms(pred, target):
    """Peak overlap Pearson correlation within ±8 frames. Positive means delayed prediction."""
    x, y = np.diff(pred), np.diff(target)
    scores = []
    for lag in range(-8, 9):
        a, b = x[max(lag, 0):len(x) + min(lag, 0)], y[max(-lag, 0):len(y) - max(lag, 0)]
        if len(a) < max(8, len(x) // 2):
            continue
        a, b = a - a.mean(), b - b.mean()
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        if norm > 1e-12:
            scores.append((round(float(a @ b / norm), 12), -abs(lag), lag))
    return max(scores)[2] * 1000.0 / FS_SIM if scores else np.nan


def _replay_trace(trials, preds, stds):
    """Keep signed errors and calibrated half-widths paired within each held-out trial."""
    blocks = []
    for trial, pred, sd in zip(trials, preds, stds, strict=True):
        err = np.asarray(pred, dtype=float) - trial["theta"]
        blocks.append(np.column_stack((err, 1.645 * np.maximum(sd, 0.5))).tolist())
    return json.dumps(blocks, allow_nan=False, separators=(",", ":"))


def evaluate_predictions(
    eval_trials: List[Dict],
    pred_list: List[np.ndarray],
    std_list: List[np.ndarray] | None = None,
    dt: float = 1.0 / FS_SIM,
) -> Dict[str, float]:
    """Compute subject-level RMSE, MAE, velocity Pearson r, Q90 absolute error, and 90% PI coverage."""
    if not eval_trials or (std_list is not None and len(std_list) != len(eval_trials)):
        raise ValueError("Empty trials or mismatched interval count")
    rmses, maes, vrs, q90s, covs = [], [], [], [], []
    for idx, (tr, yp) in enumerate(zip(eval_trials, pred_list, strict=True)):
        yt = np.asarray(tr["theta"], dtype=float)
        yp = np.asarray(yp, dtype=float)
        if yt.ndim != 1 or yp.shape != yt.shape or len(yt) < 2 or not np.isfinite([yt, yp]).all():
            raise ValueError("Invalid or misaligned prediction and target")
        err = yt - yp
        rmses.append(float(np.sqrt(np.mean(err ** 2))))
        maes.append(float(np.mean(np.abs(err))))
        q90s.append(float(np.percentile(np.abs(err), 90)))
        vt, vp = np.gradient(yt, dt), np.gradient(yp, dt)
        if np.std(vt) > 1e-6 and np.std(vp) > 1e-6:
            vrs.append(float(pearsonr(vt, vp)[0]))
        if std_list is not None:
            sd = np.maximum(np.asarray(std_list[idx], dtype=float), 0.5)
            if sd.shape != yt.shape or not np.isfinite(sd).all():
                raise ValueError("Invalid prediction interval")
            covs.append(float(np.mean(np.abs(err) <= 1.645 * sd) * 100.0))
    return {
        "rmse_deg": float(np.mean(rmses)),
        "mae_deg": float(np.mean(maes)),
        "vel_r": float(np.mean(vrs)) if vrs else 0.0,
        "q90_err_deg": float(np.mean(q90s)),
        "cov90_pct": float(np.mean(covs)) if covs else np.nan,
    }


def run_ridge_emg_causal(
    train_trials: List[Dict],
    eval_trials: List[Dict],
    n_lags: int = 10,
    alpha: float = 15.0,
    use_init_theta: bool = True,
) -> Tuple[List[np.ndarray], List[np.ndarray], float]:
    """Strictly causal multi-lag Ridge regression baseline on 12-ch sEMG + Buchanan activations."""
    tr_theta0_mean = float(np.mean([float(t["theta"][0]) for t in train_trials]))

    def _build_mat(tlist: List[Dict]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        Xs, Ys = [], []
        for tr in tlist:
            L = len(tr["theta"])
            raw = np.column_stack([tr["u12"], tr["a_ext"], tr["a_flx"]])  # (L, 14)
            pad = np.vstack([np.repeat(raw[:1], n_lags, axis=0), raw])
            lagged = np.hstack([pad[n_lags - lag: n_lags - lag + L] for lag in range(n_lags + 1)])
            th_base = float(tr["theta"][0]) if use_init_theta else tr_theta0_mean
            th0_feat = np.full((L, 1), th_base / 50.0)
            Xs.append(np.hstack([lagged, th0_feat, np.ones((L, 1))]))
            Ys.append(tr["theta"] - th_base)
        return Xs, Ys

    Xtr_l, Ytr_l = _build_mat(train_trials)
    Xtr = np.vstack(Xtr_l)
    Ytr = np.concatenate(Ytr_l)
    D = Xtr.shape[1]
    reg = alpha * np.eye(D)
    reg[-1, -1] = 1e-6
    w = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ Ytr)
    resid_sd = float(np.sqrt(np.mean((Ytr - Xtr @ w) ** 2)))

    t0 = time.perf_counter()
    Xte_l, _ = _build_mat(eval_trials)
    preds = [
        (float(tr["theta"][0]) if use_init_theta else tr_theta0_mean) + x @ w
        for tr, x in zip(eval_trials, Xte_l)
    ]
    ms_per_trial = 1000.0 * (time.perf_counter() - t0) / max(len(eval_trials), 1)
    stds = [np.full(len(p), resid_sd, dtype=np.float32) for p in preds]
    return preds, stds, ms_per_trial


def _fit_neural_weights(
    Xtr: torch.Tensor,
    Ytr: torch.Tensor,
    Mtr: torch.Tensor,
    arch: str,
    seed: int,
    device: torch.device,
    w_vel: float,
    epochs: int,
    lr: float,
    use_init_theta: bool,
) -> nn.Module:
    set_all_seeds(seed)
    in_dim = Xtr.shape[-1]
    model = build_backbone(arch, in_dim).to(device)
    Xtr_d, Ytr_d, Mtr_d = Xtr.to(device), Ytr.to(device), Mtr.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)

    M_sum = Mtr_d.sum() + 1e-6
    M_vel = Mtr_d[:, 1:] * Mtr_d[:, :-1]
    Mv_sum = M_vel.sum() + 1e-6

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        mu, log_v = model(Xtr_d)
        log_v = torch.clamp(log_v, -1.5, 5.0)
        l_pos = (F.smooth_l1_loss(mu, Ytr_d, beta=2.0, reduction="none") * Mtr_d).sum() / M_sum
        l_bc = (0.25 * (mu[:, 0] ** 2).mean()) if use_init_theta else 0.0
        err_det = (Ytr_d - mu.detach()) ** 2
        l_unc = 0.15 * ((0.5 * (torch.exp(-log_v) * err_det + log_v)) * Mtr_d).sum() / M_sum
        loss = l_pos + l_bc + l_unc  # identical objective for direct and residual heads
        if w_vel > 0.0 and mu.shape[1] > 2:
            dmu = mu[:, 1:] - mu[:, :-1]
            dy = Ytr_d[:, 1:] - Ytr_d[:, :-1]
            l_vel = (F.smooth_l1_loss(dmu, dy, beta=1.0, reduction="none") * M_vel).sum() / Mv_sum
            loss = loss + w_vel * l_vel
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
    model.eval()
    return model


def _split_inner_train_val(train_trials: List[Dict], phys_tr: List[Dict]) -> Tuple[List[Dict], List[Dict], List[Dict], List[Dict]]:
    """Deterministic internal validation split strictly inside train_trials (Rep 3 for LORO, else last task)."""
    reps = sorted({int(t["rep_idx"]) for t in train_trials})
    if len(reps) >= 3:
        hold_r = max(reps)
        tr_idx = [i for i, t in enumerate(train_trials) if int(t["rep_idx"]) != hold_r]
        va_idx = [i for i, t in enumerate(train_trials) if int(t["rep_idx"]) == hold_r]
    else:
        tasks = sorted({int(t["task_idx"]) for t in train_trials})
        hold_t = max(tasks)
        tr_idx = [i for i, t in enumerate(train_trials) if int(t["task_idx"]) != hold_t]
        va_idx = [i for i, t in enumerate(train_trials) if int(t["task_idx"]) == hold_t]
    return (
        [train_trials[i] for i in tr_idx],
        [train_trials[i] for i in va_idx],
        [phys_tr[i] for i in tr_idx],
        [phys_tr[i] for i in va_idx],
    )


def _conformal_scale_from_val(
    model: nn.Module,
    Xval: torch.Tensor,
    Yval: torch.Tensor,
    Mval: torch.Tensor,
    device: torch.device,
) -> float:
    """Frame-level split calibration for a nominal 90% PI, conditional on the fitted model."""
    model.eval()
    with torch.no_grad():
        mu_v, lv_v = model(Xval.to(device))
        sd_v = torch.exp(0.5 * torch.clamp(lv_v, -1.5, 5.0)).cpu()
        valid = Mval > 0.5
        z_v = (torch.abs(Yval - mu_v.cpu())[valid] / sd_v[valid]).numpy()
    n_v = len(z_v)
    rank = int(np.ceil(0.90 * (n_v + 1)))
    if rank > n_v or not np.isfinite(z_v).all():
        raise ValueError("Insufficient or invalid split calibration scores")
    return float(np.partition(z_v, rank - 1)[rank - 1] / 1.645)


def prepare_train_calib(train_raw: List[Dict], test_raw: List[Dict], use_buchanan: bool = True, use_init_theta: bool = True):
    """Select the learning rate inside the fit split. Reserve separate trials for calibration.

    The last training repetition is calibration only. The preceding repetition selects the learning rate.
    Scaling and the physics fit used by the tested model exclude the calibration repetition.
    """
    reps = sorted({int(t["rep_idx"]) for t in train_raw})
    if len(reps) < 2:
        raise ValueError("Conformal training needs at least one fit repetition and one calibration repetition")
    cal_rep = reps[-1]
    earlier = [r for r in reps if r != cal_rep]
    sel_rep = earlier[-1] if len(earlier) >= 2 else None
    core_reps = earlier[:-1] if sel_rep is not None else earlier

    def _take(chosen: Sequence[int]) -> List[Dict]:
        return [t for t in train_raw if int(t["rep_idx"]) in set(chosen)]

    final_raw = _take(earlier)
    cal_raw = _take([cal_rep])
    final_s, cal_s, _ = fit_apply_train_only_scaling(final_raw, cal_raw)
    _, test_s, _ = fit_apply_train_only_scaling(final_raw, test_raw)
    theta_override = None if use_init_theta else float(np.mean([float(t["theta"][0]) for t in final_s]))
    phys_final = fit_physics_core_convex(final_s, use_buchanan=use_buchanan)
    phys_final_roll = simulate_physics_batch(final_s, phys_final, use_buchanan=use_buchanan, init_theta_override=theta_override)
    phys_cal = simulate_physics_batch(cal_s, phys_final, use_buchanan=use_buchanan, init_theta_override=theta_override)
    phys_te = simulate_physics_batch(test_s, phys_final, use_buchanan=use_buchanan, init_theta_override=theta_override)
    sel_pack = None
    if sel_rep is not None:
        core_s, sel_s, _ = fit_apply_train_only_scaling(_take(core_reps), _take([sel_rep]))
        core_override = None if use_init_theta else float(np.mean([float(t["theta"][0]) for t in core_s]))
        phys_core = fit_physics_core_convex(core_s, use_buchanan=use_buchanan)
        sel_pack = (
            core_s,
            sel_s,
            simulate_physics_batch(core_s, phys_core, use_buchanan=use_buchanan, init_theta_override=core_override),
            simulate_physics_batch(sel_s, phys_core, use_buchanan=use_buchanan, init_theta_override=core_override),
        )
    return final_s, phys_final_roll, cal_s, phys_cal, test_s, phys_te, sel_pack


def train_and_predict_neural(
    train_trials: List[Dict],
    eval_trials: List[Dict],
    phys_tr: List[Dict],
    phys_te: List[Dict],
    arch: str,
    seed: int,
    device: torch.device,
    hybrid_residual: bool = False,
    use_physics_feats: bool = False,
    use_buchanan: bool = True,
    w_vel: float = 2.0,
    epochs: int | None = None,
    tune_and_conformal: bool = True,
    use_init_theta: bool = True,
    select_train: List[Dict] | None = None,
    phys_select_train: List[Dict] | None = None,
    select_trials: List[Dict] | None = None,
    phys_select: List[Dict] | None = None,
    calib_trials: List[Dict] | None = None,
    phys_calib: List[Dict] | None = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], float]:
    """Train one causal model. Learning-rate selection and conformal calibration use disjoint trials.

    `train_trials` is the final fit. `select_trials` chooses the learning rate and is not reused as the
    calibration set. `calib_trials` scores the same final model that is applied to `eval_trials`.
    """
    tr_theta0_mean = float(np.mean([float(t["theta"][0]) for t in train_trials]))
    arch_epochs = epochs if epochs is not None else (180 if arch in ("lstm", "gru") else 150)
    lr_grid = (3e-3, 8e-3) if arch in ("lstm", "gru") else (2e-3, 4e-3)
    best_lr = lr_grid[-1]

    if tune_and_conformal and (not calib_trials or not phys_calib):
        raise ValueError("Conformal prediction requires independent calibration trials")
    if tune_and_conformal and select_trials and phys_select:
        lr_train = select_train if select_train is not None else train_trials
        lr_phys = phys_select_train if phys_select_train is not None else phys_tr
        lr_theta = float(np.mean([float(t["theta"][0]) for t in lr_train]))
        Xitr, Yitr, _, Mitr, _ = make_batch_tensors(
            lr_train, lr_phys, use_physics_feats, use_buchanan, hybrid_residual, use_init_theta, lr_theta,
        )
        Xsel, Ysel, _, Msel, _ = make_batch_tensors(
            select_trials, phys_select, use_physics_feats, use_buchanan, hybrid_residual, use_init_theta, lr_theta,
        )
        best_rmse = float("inf")
        for cand_lr in lr_grid:
            m_cand = _fit_neural_weights(
                Xitr, Yitr, Mitr, arch, seed, device, w_vel,
                max(80, int(0.8 * arch_epochs)), cand_lr, use_init_theta,
            )
            with torch.no_grad():
                mu_va, variance_va = m_cand(Xsel.to(device))
                va_err = (Ysel - mu_va.cpu())[Msel > 0.5].numpy()
                va_rmse = float(np.sqrt(np.mean(va_err ** 2)))
            del m_cand, mu_va, variance_va
            if not np.isfinite(va_rmse):
                raise FloatingPointError(f'Nonfinite validation RMSE for {arch}, seed={seed}')
            if va_rmse < best_rmse:
                best_rmse = va_rmse
                best_lr = cand_lr

    Xtr, Ytr, _, Mtr, _ = make_batch_tensors(train_trials, phys_tr, use_physics_feats, use_buchanan, hybrid_residual, use_init_theta, tr_theta0_mean)
    Xte, _, Pte, _, lens_te = make_batch_tensors(eval_trials, phys_te, use_physics_feats, use_buchanan, hybrid_residual, use_init_theta, tr_theta0_mean)

    model = _fit_neural_weights(Xtr, Ytr, Mtr, arch, seed, device, w_vel, arch_epochs, best_lr, use_init_theta)

    if calib_trials and phys_calib:
        Xcal, Ycal, _, Mcal, _ = make_batch_tensors(
            calib_trials, phys_calib, use_physics_feats, use_buchanan, hybrid_residual, use_init_theta, tr_theta0_mean,
        )
        q_scale = _conformal_scale_from_val(model, Xcal, Ycal, Mcal, device)
    else:
        with torch.no_grad():
            mu_tr, lv_tr = model(Xtr.to(device))
            sd_tr = torch.exp(0.5 * torch.clamp(lv_tr, -1.5, 5.0))
            valid = Mtr.to(device) > 0.5
            z_tr = (torch.abs(Ytr.to(device) - mu_tr)[valid] / (sd_tr[valid] + 1e-4)).cpu().numpy()
            q_scale = float(np.clip(1.30 * np.percentile(z_tr, 90) / 1.645, 0.85, 4.0))

    Xte_d = Xte.to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        mu_te, lv_te = model(Xte_d)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_trial = 1000.0 * (time.perf_counter() - t0) / max(len(eval_trials), 1)

    mu_np = mu_te.cpu().numpy()
    sd_np = (torch.exp(0.5 * torch.clamp(lv_te, -1.5, 5.0)) * q_scale).cpu().numpy()
    Pte_np = Pte.numpy()

    preds, stds = [], []
    for i, (tr, L) in enumerate(zip(eval_trials, lens_te)):
        base = Pte_np[i, :L] if hybrid_residual else np.full(L, float(tr["theta"][0]) if use_init_theta else tr_theta0_mean, dtype=np.float32)
        preds.append(base + mu_np[i, :L])
        stds.append(np.maximum(sd_np[i, :L], 0.5))
    return preds, stds, ms_per_trial


MODEL_SPECS: Dict[str, Dict] = {
    "Pure_Physics_ODE": {"kind": "physics"},
    "Ridge_EMG": {"kind": "ridge"},
    "Causal_LSTM": {"kind": "neural", "arch": "lstm", "hybrid": False, "phys_feats": False, "buchanan": True, "w_vel": 2.0},
    "Causal_GRU": {"kind": "neural", "arch": "gru", "hybrid": False, "phys_feats": False, "buchanan": True, "w_vel": 2.0},
    "Causal_Transformer": {"kind": "neural", "arch": "transformer", "hybrid": False, "phys_feats": False, "buchanan": True, "w_vel": 2.0},
    "Causal_TCN": {"kind": "neural", "arch": "tcn", "hybrid": False, "phys_feats": False, "buchanan": True, "w_vel": 2.0},
    "Hybrid_PINN_NMS": {"kind": "neural", "arch": "tcn", "hybrid": True, "phys_feats": True, "buchanan": True, "w_vel": 2.0},
}

ABLATION_SPECS: Dict[str, Dict] = {
    "Full_Hybrid_PINN_NMS": {"arch": "tcn", "hybrid": True, "phys_feats": True, "buchanan": True, "w_vel": 2.0},
    "Abl_wo_PhysicsCore_TCN": {"arch": "tcn", "hybrid": False, "phys_feats": False, "buchanan": True, "w_vel": 2.0},
    "Abl_wo_PhysicsResidual_KeepFeats": {"arch": "tcn", "hybrid": False, "phys_feats": True, "buchanan": True, "w_vel": 2.0},
    "Abl_wo_VelocityLoss": {"arch": "tcn", "hybrid": True, "phys_feats": True, "buchanan": True, "w_vel": 0.0},
    "Abl_wo_BuchananAct": {"arch": "tcn", "hybrid": True, "phys_feats": True, "buchanan": False, "w_vel": 2.0},
    "Abl_wo_PhysicsFeats": {"arch": "tcn", "hybrid": True, "phys_feats": False, "buchanan": True, "w_vel": 2.0},
}


def run_loro_7model_benchmark(
    all_raw_data: Dict[str, List[Dict]],
    all_meta: Dict[str, Dict],
    seeds: Sequence[int] = (42, 123, 2026),
    device: torch.device | None = None,
    epochs: int | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Run strictly causal zero-leakage 7-model x 3-seed within-subject LORO benchmark (Reps 1-3 -> Reps 4-5)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for arch in ("lstm", "gru", "transformer", "tcn"):
        assert_model_strictly_causal(build_backbone(arch, 19).to(device), 19)

    rows = []
    stroke_candidates: List[Dict] = []

    for sid in sorted(all_raw_data.keys()):
        if all_meta[sid]["group"] not in ("Healthy", "Stroke_Paretic"):
            continue
        _begin_subject(sid, device)
        raw_trs = all_raw_data[sid]
        tr_raw = [t for t in raw_trs if t["rep_idx"] <= 3]
        te_raw = [t for t in raw_trs if t["rep_idx"] >= 4]
        if not tr_raw or not te_raw:
            raise ValueError(f"Missing fixed temporal training or test trials for {sid}")

        tr_s, phys_tr, cal_s, phys_cal, te_s, phys_te, sel_pack = prepare_train_calib(tr_raw, te_raw, use_buchanan=True)
        timing_core = fit_physics_core_convex(tr_s, use_buchanan=True)
        t0_ph = time.perf_counter()
        simulate_physics_batch(te_s, timing_core, use_buchanan=True)
        ms_phys = 1000.0 * (time.perf_counter() - t0_ph) / max(len(te_s), 1)

        m_phys = evaluate_predictions(te_s, [p["theta"] for p in phys_te])
        r_preds, r_stds, ms_ridge = run_ridge_emg_causal(tr_s, te_s)
        m_ridge = evaluate_predictions(te_s, r_preds, r_stds)

        for sd in seeds:
            rows.append({"subject": sid, "group": all_meta[sid]["group"], "seed": sd, "model": "Pure_Physics_ODE", **m_phys, "ms_per_trial": ms_phys})
            rows.append({"subject": sid, "group": all_meta[sid]["group"], "seed": sd, "model": "Ridge_EMG", **m_ridge, "ms_per_trial": ms_ridge})
            cached_pair: Dict[str, Tuple[List[np.ndarray], List[np.ndarray]]] = {}
            for mname, spec in MODEL_SPECS.items():
                if spec["kind"] != "neural":
                    continue
                sel_train, sel_eval, ph_sel_train, ph_sel_eval = (sel_pack if sel_pack is not None else (None, None, None, None))
                preds, stds, ms_tr = train_and_predict_neural(
                    tr_s, te_s, phys_tr, phys_te,
                    arch=spec["arch"], seed=sd, device=device,
                    hybrid_residual=spec["hybrid"], use_physics_feats=spec["phys_feats"],
                    use_buchanan=spec["buchanan"], w_vel=spec["w_vel"], epochs=epochs,
                    tune_and_conformal=True, use_init_theta=True,
                    select_train=sel_train, phys_select_train=ph_sel_train,
                    select_trials=sel_eval, phys_select=ph_sel_eval,
                    calib_trials=cal_s, phys_calib=phys_cal,
                )
                met = evaluate_predictions(te_s, preds, stds)
                if mname == "Hybrid_PINN_NMS":
                    met["replay_25hz_json"] = _replay_trace(te_s, preds, stds)
                rows.append({"subject": sid, "group": all_meta[sid]["group"], "seed": sd, "model": mname, **met, "ms_per_trial": ms_tr})
                if all_meta[sid]["group"] == "Stroke_Paretic" and sd == seeds[0] and mname in ("Causal_TCN", "Hybrid_PINN_NMS"):
                    cached_pair[mname] = (preds, stds)

            if all_meta[sid]["group"] == "Stroke_Paretic" and sd == seeds[0] and len(cached_pair) == 2:
                p_hyb, s_hyb = cached_pair["Hybrid_PINN_NMS"]
                p_tcn, _ = cached_pair["Causal_TCN"]
                for i_t, tr in enumerate(te_s):
                    if float(np.ptp(tr["theta"])) < 15.0:
                        continue
                    rmse_i = float(np.sqrt(np.mean((tr["theta"] - p_hyb[i_t]) ** 2)))
                    stroke_candidates.append({
                        "subject": sid, "idx": i_t, "task_idx": int(tr["task_idx"]), "rep_idx": int(tr["rep_idx"]),
                        "trial_rmse_deg": rmse_i,
                        "theta_true": tr["theta"].tolist(),
                        "theta_phys": phys_te[i_t]["theta"].tolist(),
                        "a_ext": tr["a_ext"].tolist(),
                        "a_flx": tr["a_flx"].tolist(),
                        "tau_spast": phys_te[i_t]["tau_spast"].tolist(),
                        "pred_Causal_TCN": p_tcn[i_t].tolist(),
                        "pred_Hybrid_PINN_NMS": p_hyb[i_t].tolist(),
                        "std_Hybrid_PINN_NMS": s_hyb[i_t].tolist(),
                    })

    df = pd.DataFrame(rows)
    sub_avg = df.groupby(["subject", "group", "model"], as_index=False)[["rmse_deg", "mae_deg", "vel_r", "q90_err_deg", "cov90_pct", "ms_per_trial"]].mean()

    hyb = sub_avg[sub_avg["model"] == "Hybrid_PINN_NMS"].sort_values("subject")
    p_rmse_1s, p_rmse_2s, p_vr_1s, p_vr_2s = {}, {}, {}, {}
    for mname in MODEL_SPECS:
        if mname == "Hybrid_PINN_NMS":
            continue
        oth = sub_avg[sub_avg["model"] == mname].sort_values("subject")
        _, pr1 = _paired_wilcoxon(hyb["rmse_deg"].to_numpy(), oth["rmse_deg"].to_numpy(), alternative="less")
        _, pr2 = _paired_wilcoxon(hyb["rmse_deg"].to_numpy(), oth["rmse_deg"].to_numpy(), alternative="two-sided")
        _, pv1 = _paired_wilcoxon(hyb["vel_r"].to_numpy(), oth["vel_r"].to_numpy(), alternative="greater")
        _, pv2 = _paired_wilcoxon(hyb["vel_r"].to_numpy(), oth["vel_r"].to_numpy(), alternative="two-sided")
        p_rmse_1s[mname], p_rmse_2s[mname] = float(pr1), float(pr2)
        p_vr_1s[mname], p_vr_2s[mname] = float(pv1), float(pv2)
    h_rmse_1s = holm_bonferroni(p_rmse_1s)
    h_rmse_2s = holm_bonferroni(p_rmse_2s)
    h_vr_1s = holm_bonferroni(p_vr_1s)
    h_vr_2s = holm_bonferroni(p_vr_2s)

    sum_rows = []
    for mname in MODEL_SPECS:
        dm = sub_avg[sub_avg["model"] == mname]
        ds = dm[dm["group"] == "Stroke_Paretic"]
        dh = dm[dm["group"] == "Healthy"]
        seed_means = df[df["model"] == mname].groupby("seed")["rmse_deg"].mean()
        sum_rows.append({
            "model": mname,
            "overall_rmse_deg": float(dm["rmse_deg"].mean()),
            "overall_rmse_sd": float(dm["rmse_deg"].std()),
            "seed_rmse_sd": float(seed_means.std()) if len(seed_means) > 1 else 0.0,
            "stroke_rmse_deg": float(ds["rmse_deg"].mean()),
            "stroke_rmse_sd": float(ds["rmse_deg"].std()),
            "healthy_rmse_deg": float(dh["rmse_deg"].mean()),
            "healthy_rmse_sd": float(dh["rmse_deg"].std()),
            "vel_r": float(dm["vel_r"].mean()),
            "q90_err_deg": float(dm["q90_err_deg"].mean()),
            "cov90_pct": float(dm["cov90_pct"].mean()) if dm["cov90_pct"].notna().any() else np.nan,
            "ms_per_trial": float(dm["ms_per_trial"].mean()),
            "wilcoxon_p_vs_hybrid": p_rmse_1s.get(mname, np.nan),
            "holm_p_vs_hybrid": h_rmse_1s.get(mname, np.nan),
            "wilcoxon_p_rmse_2s": p_rmse_2s.get(mname, np.nan),
            "holm_p_rmse_2s": h_rmse_2s.get(mname, np.nan),
            "wilcoxon_p_vel_r_1s": p_vr_1s.get(mname, np.nan),
            "holm_p_vel_r_1s": h_vr_1s.get(mname, np.nan),
            "wilcoxon_p_vel_r_2s": p_vr_2s.get(mname, np.nan),
            "holm_p_vel_r_2s": h_vr_2s.get(mname, np.nan),
        })

    example_bundle: Dict = {}
    if stroke_candidates:
        med_rmse = float(sub_avg[(sub_avg["model"] == "Hybrid_PINN_NMS") & (sub_avg["group"] == "Stroke_Paretic")]["rmse_deg"].median())
        chosen = min(stroke_candidates, key=lambda c: abs(c["trial_rmse_deg"] - med_rmse))
        example_bundle = {
            **chosen,
            "stroke_cohort_median_rmse_deg": med_rmse,
            "selection_rule": "held_out_stroke_trial_closest_to_cohort_median_rmse",
        }
    return df, pd.DataFrame(sum_rows), example_bundle


def run_module2_ablation(
    all_raw_data: Dict[str, List[Dict]],
    all_meta: Dict[str, Dict],
    seeds: Sequence[int] = (42, 123, 2026),
    device: torch.device | None = None,
    epochs: int | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Six paired variants with train-only scaling and identical fitting budgets."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for sid in sorted(all_raw_data.keys()):
        if all_meta[sid]["group"] not in ("Healthy", "Stroke_Paretic"):
            continue
        _begin_subject(sid, device)
        raw_trs = all_raw_data[sid]
        tr_raw = [t for t in raw_trs if t["rep_idx"] <= 3]
        te_raw = [t for t in raw_trs if t["rep_idx"] >= 4]
        if not tr_raw or not te_raw:
            raise ValueError(f"Missing fixed temporal training or test trials for {sid}")
        packs = {flag: prepare_train_calib(tr_raw, te_raw, use_buchanan=flag) for flag in (True, False)}

        for sd in seeds:
            for vname, spec in ABLATION_SPECS.items():
                tr_s, phys_tr, cal_s, phys_cal, te_s, phys_te, sel_pack = packs[bool(spec["buchanan"])]
                sel_train, sel_eval, ph_sel_train, ph_sel_eval = (sel_pack if sel_pack is not None else (None, None, None, None))
                preds, stds, _ = train_and_predict_neural(
                    tr_s, te_s, phys_tr, phys_te, arch=spec["arch"], seed=sd, device=device,
                    hybrid_residual=spec["hybrid"], use_physics_feats=spec["phys_feats"],
                    use_buchanan=spec["buchanan"], w_vel=spec["w_vel"], epochs=epochs,
                    tune_and_conformal=True, use_init_theta=True,
                    select_train=sel_train, phys_select_train=ph_sel_train,
                    select_trials=sel_eval, phys_select=ph_sel_eval,
                    calib_trials=cal_s, phys_calib=phys_cal,
                )
                met = evaluate_predictions(te_s, preds, stds)
                rows.append({"subject": sid, "group": all_meta[sid]["group"], "seed": sd, "variant": vname, **met})

    df = pd.DataFrame(rows)
    sub_avg = df.groupby(["subject", "variant"], as_index=False)[["rmse_deg", "vel_r", "q90_err_deg", "cov90_pct"]].mean()
    full = sub_avg[sub_avg["variant"] == "Full_Hybrid_PINN_NMS"].sort_values("subject")

    p_rmse_raw, p_vr_raw = {}, {}
    for vname in ABLATION_SPECS:
        if vname == "Full_Hybrid_PINN_NMS":
            continue
        oth = sub_avg[sub_avg["variant"] == vname].sort_values("subject")
        _, pr = _paired_wilcoxon(full["rmse_deg"].to_numpy(), oth["rmse_deg"].to_numpy(), alternative="two-sided")
        _, pv = _paired_wilcoxon(full["vel_r"].to_numpy(), oth["vel_r"].to_numpy(), alternative="two-sided")
        p_rmse_raw[vname], p_vr_raw[vname] = float(pr), float(pv)
    p_rmse_holm = holm_bonferroni(p_rmse_raw)
    p_vr_holm = holm_bonferroni(p_vr_raw)

    sum_rows = []
    for vname in ABLATION_SPECS:
        dm = sub_avg[sub_avg["variant"] == vname]
        sum_rows.append({
            "variant": vname,
            "rmse_deg": float(dm["rmse_deg"].mean()),
            "rmse_sd": float(dm["rmse_deg"].std()),
            "vel_r": float(dm["vel_r"].mean()),
            "q90_err_deg": float(dm["q90_err_deg"].mean()),
            "cov90_pct": float(dm["cov90_pct"].mean()),
            "wilcoxon_p_rmse": p_rmse_raw.get(vname, np.nan),
            "holm_p_rmse": p_rmse_holm.get(vname, np.nan),
            "wilcoxon_p_vel_r": p_vr_raw.get(vname, np.nan),
            "holm_p_vel_r": p_vr_holm.get(vname, np.nan),
        })
    return df, pd.DataFrame(sum_rows)


def run_loto_ood_subset(
    all_raw_data: Dict[str, List[Dict]],
    all_meta: Dict[str, Dict],
    model_names: Sequence[str],
    seeds: Sequence[int] = (42, 123, 2026),
    device: torch.device | None = None,
    epochs: int = 110,
) -> pd.DataFrame:
    """Strictly zero-leakage within-subject Stroke Leave-One-Task-Out OOD benchmark."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for sid in sorted(all_raw_data.keys()):
        if all_meta[sid]["group"] != "Stroke_Paretic":
            continue
        _begin_subject(sid, device)
        raw_trs = all_raw_data[sid]
        tasks = sorted({t["task_idx"] for t in raw_trs})
        for hold_t in tasks:
            print(f'LOTO {sid}, held task {hold_t}', flush=True)
            tr_raw = [t for t in raw_trs if t["task_idx"] != hold_t]
            te_raw = [t for t in raw_trs if t["task_idx"] == hold_t]
            if not tr_raw or not te_raw:
                raise ValueError(f"Missing LOTO trials for {sid}, task {hold_t}")
            tr_s, phys_tr, cal_s, phys_cal, te_s, phys_te, sel_pack = prepare_train_calib(tr_raw, te_raw, use_buchanan=True)
            sel_train, sel_eval, ph_sel_train, ph_sel_eval = (sel_pack if sel_pack is not None else (None, None, None, None))

            if "Pure_Physics_ODE" in model_names:
                m_ph = evaluate_predictions(te_s, [p["theta"] for p in phys_te])
                for sd in seeds:
                    rows.append({"subject": sid, "held_task": hold_t, "seed": sd, "model": "Pure_Physics_ODE", **m_ph})
            if "Ridge_EMG" in model_names:
                rp, rs, _ = run_ridge_emg_causal(tr_s, te_s)
                m_ri = evaluate_predictions(te_s, rp, rs)
                for sd in seeds:
                    rows.append({"subject": sid, "held_task": hold_t, "seed": sd, "model": "Ridge_EMG", **m_ri})

            for mname in model_names:
                spec = MODEL_SPECS[mname]
                if spec["kind"] != "neural":
                    continue
                for sd in seeds:
                    ep_use = max(epochs, 140) if spec["arch"] in ("lstm", "gru") else epochs
                    preds, stds, _ = train_and_predict_neural(
                        tr_s, te_s, phys_tr, phys_te,
                        arch=spec["arch"], seed=sd, device=device,
                        hybrid_residual=spec["hybrid"], use_physics_feats=spec["phys_feats"],
                        use_buchanan=spec["buchanan"], w_vel=spec["w_vel"], epochs=ep_use,
                        tune_and_conformal=True, use_init_theta=True,
                        select_train=sel_train, phys_select_train=ph_sel_train,
                        select_trials=sel_eval, phys_select=ph_sel_eval,
                        calib_trials=cal_s, phys_calib=phys_cal,
                    )
                    met = evaluate_predictions(te_s, preds, stds)
                    if mname == "Hybrid_PINN_NMS":
                        met["replay_25hz_json"] = _replay_trace(te_s, preds, stds)
                    rows.append({"subject": sid, "held_task": hold_t, "seed": sd, "model": mname, **met})
    return pd.DataFrame(rows)


def cpu_runtime_identity() -> Dict[str, object]:
    """Name the CPU that produced a latency row. Do not invent a model after the fact."""
    name = platform.processor() or platform.machine()
    if os.name == "nt":
        try:
            import subprocess
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True, timeout=20,
            )
            named = " ".join(out.split())
            if named:
                name = named
        except (OSError, subprocess.SubprocessError):
            name = os.environ.get("PROCESSOR_IDENTIFIER", name)
    else:
        try:
            cpuinfo = Path("/proc/cpuinfo")
            if cpuinfo.is_file():
                for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.lower().startswith("model name"):
                        named = line.split(":", 1)[1].strip()
                        if named:
                            name = named
                            break
        except OSError:
            pass
    return {
        "cpu_name": name,
        "cpu_logical_cores": int(os.cpu_count() or 0),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
    }


def benchmark_cpu_b1_streaming_latency(in_dim: int = 19, seq_len: int = 150, n_runs: int = 30) -> pd.DataFrame:
    """Measure complete END-TO-END single-frame (batch=1) CPU streaming latency vs 25 Hz (40 ms/step):
      1. emg_sosfilt_ms: 12-ch 4th-order bandpass + 6 Hz lowpass IIR `sosfilt` state update over 40 ms raw EMG (40 samples)
      2. ode_step_ms: 1-step Buchanan activation + 4D physics ODE state advance (Hybrid only)
      3. neural_step_ms: causal decoder sliding-window inference (B=1, T=61)
      4. total_e2e_step_ms = sum of all 3 stages
    """
    sos_bp = butter(4, [20.0 / 500.0, 450.0 / 500.0], btype="band", output="sos")
    sos_lp = butter(4, 6.0 / 500.0, btype="low", output="sos")
    zi_bp = np.stack([sosfilt_zi(sos_bp) for _ in range(12)], axis=0)
    zi_lp = np.stack([sosfilt_zi(sos_lp) for _ in range(12)], axis=0)
    raw_chunk = np.random.randn(12, 40)

    t_e0 = time.perf_counter()
    for _ in range(n_runs):
        for ch in range(12):
            bp, zi_bp[ch] = sosfilt(sos_bp, raw_chunk[ch], zi=zi_bp[ch])
            _, zi_lp[ch] = sosfilt(sos_lp, np.abs(bp), zi=zi_lp[ch])
    emg_ms = 1000.0 * (time.perf_counter() - t_e0) / n_runs

    # Single-step Buchanan + 4D ODE update
    dt = 1.0 / FS_SIM
    ae, af, th, vel = 0.25, 0.30, 15.0, -5.0
    t_o0 = time.perf_counter()
    for _ in range(n_runs * 10):
        _ = buchanan_activation(np.array([ae, ae]), dt=dt)
        t_act = 12.0 * af - 15.0 * ae + 5.0 * ae * af
        t_sp = 0.5 * max(0.0, -vel - 18.0)
        t_pa = -1.1 * (th - 10.0) - 0.4 * vel
        vel_n = np.clip(vel + dt * (t_act + t_sp + t_pa) / 0.035, -250.0, 250.0)
        _ = th + dt * vel_n
    ode_ms = 1000.0 * (time.perf_counter() - t_o0) / (n_runs * 10)

    rows = []
    cpu_meta = cpu_runtime_identity()
    for mname, arch, uses_ode in [
        ("Causal_LSTM", "lstm", False),
        ("Causal_GRU", "gru", False),
        ("Causal_Transformer", "transformer", False),
        ("Causal_TCN", "tcn", False),
        ("Hybrid_PINN_NMS", "tcn", True),
    ]:
        width = in_dim if uses_ode else 15
        x1 = torch.randn(1, seq_len, width)
        x_step = torch.randn(1, 61, width)
        m = build_backbone(arch, width).cpu().eval()
        with torch.no_grad():
            _ = m(x1)
            t0 = time.perf_counter()
            for _ in range(n_runs):
                _ = m(x1)
            tot_ms = 1000.0 * (time.perf_counter() - t0) / n_runs
            t1 = time.perf_counter()
            for _ in range(n_runs):
                _ = m(x_step)
            step_ms = 1000.0 * (time.perf_counter() - t1) / n_runs
        ode_step_val = float(ode_ms) if uses_ode else 0.0
        total_e2e = float(emg_ms + ode_step_val + step_ms)
        rows.append({
            "model": mname,
            "emg_sosfilt_ms": float(emg_ms),
            "ode_step_ms": ode_step_val,
            "cpu_b1_step_ms": float(step_ms),
            "total_e2e_step_ms": total_e2e,
            "cpu_b1_trial_ms": float(tot_ms),
            "realtime_25hz_budget_ms": 40.0,
            "meets_realtime_budget": bool(total_e2e < 40.0),
            **cpu_meta,
        })
    return pd.DataFrame(rows)


def _run_subset_loro(
    raw_data: Dict[str, List[Dict]],
    all_meta: Dict[str, Dict],
    eval_models: Sequence[str],
    seeds: Sequence[int] = (42, 123, 2026),
    device: torch.device | None = None,
    use_init_theta: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for sid in sorted(raw_data.keys()):
        if all_meta[sid]["group"] not in ("Healthy", "Stroke_Paretic"):
            continue
        _begin_subject(sid, device)
        raw_trs = raw_data[sid]
        tr_raw = [t for t in raw_trs if t["rep_idx"] <= 3]
        te_raw = [t for t in raw_trs if t["rep_idx"] >= 4]
        if not tr_raw or not te_raw:
            raise ValueError(f"Missing fixed temporal training or test trials for {sid}")
        tr_s, phys_tr, cal_s, phys_cal, te_s, phys_te, sel_pack = prepare_train_calib(
            tr_raw, te_raw, use_buchanan=True, use_init_theta=use_init_theta,
        )
        sel_train, sel_eval, ph_sel_train, ph_sel_eval = (sel_pack if sel_pack is not None else (None, None, None, None))

        if "Pure_Physics_ODE" in eval_models:
            m_ph = evaluate_predictions(te_s, [p["theta"] for p in phys_te])
        if "Ridge_EMG" in eval_models:
            rp, rs, _ = run_ridge_emg_causal(tr_s, te_s, use_init_theta=use_init_theta)
            m_ri = evaluate_predictions(te_s, rp, rs)
        for sd in seeds:
            if "Pure_Physics_ODE" in eval_models:
                rows.append({"subject": sid, "group": all_meta[sid]["group"], "seed": sd, "model": "Pure_Physics_ODE", **m_ph})
            if "Ridge_EMG" in eval_models:
                rows.append({"subject": sid, "group": all_meta[sid]["group"], "seed": sd, "model": "Ridge_EMG", **m_ri})
            for mname in eval_models:
                spec = MODEL_SPECS[mname]
                if spec["kind"] != "neural":
                    continue
                preds, stds, _ = train_and_predict_neural(
                    tr_s, te_s, phys_tr, phys_te,
                    arch=spec["arch"], seed=sd, device=device,
                    hybrid_residual=spec["hybrid"], use_physics_feats=spec["phys_feats"],
                    use_buchanan=spec["buchanan"], w_vel=spec["w_vel"],
                    tune_and_conformal=True, use_init_theta=use_init_theta,
                    select_train=sel_train, phys_select_train=ph_sel_train,
                    select_trials=sel_eval, phys_select=ph_sel_eval,
                    calib_trials=cal_s, phys_calib=phys_cal,
                )
                metrics = evaluate_predictions(te_s, preds, stds)
                lags = [_velocity_lag_ms(pred, tr["theta"]) for pred, tr in zip(preds, te_s)]
                metrics["empirical_lag_ms"] = float(np.nanmean(lags)) if np.isfinite(lags).any() else np.nan
                rows.append({"subject": sid, "group": all_meta[sid]["group"], "seed": sd, "model": mname, **metrics})

    df = pd.DataFrame(rows)
    sub_avg = df.groupby(["subject", "group", "model"], as_index=False)[["rmse_deg", "vel_r", "q90_err_deg", "cov90_pct"]].mean()
    hyb = sub_avg[sub_avg["model"] == "Hybrid_PINN_NMS"].sort_values("subject")
    p_r1, p_r2, p_v1, p_v2 = {}, {}, {}, {}
    for mname in eval_models:
        if mname == "Hybrid_PINN_NMS":
            continue
        oth = sub_avg[sub_avg["model"] == mname].sort_values("subject")
        _, pr1 = _paired_wilcoxon(hyb["rmse_deg"].to_numpy(), oth["rmse_deg"].to_numpy(), alternative="less")
        _, pr2 = _paired_wilcoxon(hyb["rmse_deg"].to_numpy(), oth["rmse_deg"].to_numpy(), alternative="two-sided")
        _, pv1 = _paired_wilcoxon(hyb["vel_r"].to_numpy(), oth["vel_r"].to_numpy(), alternative="greater")
        _, pv2 = _paired_wilcoxon(hyb["vel_r"].to_numpy(), oth["vel_r"].to_numpy(), alternative="two-sided")
        p_r1[mname], p_r2[mname], p_v1[mname], p_v2[mname] = float(pr1), float(pr2), float(pv1), float(pv2)
    h_r2 = holm_bonferroni(p_r2)
    h_v2 = holm_bonferroni(p_v2)
    sum_rows = []
    for mname in eval_models:
        dm = sub_avg[sub_avg["model"] == mname]; ds = dm[dm["group"] == "Stroke_Paretic"]; dh = dm[dm["group"] == "Healthy"]
        sum_rows.append({
            "model": mname,
            "overall_rmse_deg": float(dm["rmse_deg"].mean()),
            "stroke_rmse_deg": float(ds["rmse_deg"].mean()),
            "healthy_rmse_deg": float(dh["rmse_deg"].mean()),
            "vel_r": float(dm["vel_r"].mean()),
            "q90_err_deg": float(dm["q90_err_deg"].mean()),
            "cov90_pct": float(dm["cov90_pct"].mean()) if dm["cov90_pct"].notna().any() else np.nan,
            "holm_p_rmse_2s": h_r2.get(mname, np.nan),
            "wilcoxon_p_vel_r_2s": p_v2.get(mname, np.nan),
            "holm_p_vel_r_2s": h_v2.get(mname, np.nan),
        })
    return df, pd.DataFrame(sum_rows)


def run_offline_filtfilt_sensitivity(
    offline_raw_data: Dict[str, List[Dict]],
    all_meta: Dict[str, Dict],
    seeds: Sequence[int] = (42, 123, 2026),
    device: torch.device | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Sensitivity comparison: offline SENIAM zero-phase `filtfilt` vs online causal `sosfilt` mainline."""
    return _run_subset_loro(
        offline_raw_data, all_meta,
        eval_models=["Pure_Physics_ODE", "Ridge_EMG", "Causal_LSTM", "Causal_GRU", "Causal_Transformer", "Causal_TCN", "Hybrid_PINN_NMS"],
        seeds=seeds, device=device, use_init_theta=True,
    )


def run_blind_no_theta0_sensitivity(
    causal_raw_data: Dict[str, List[Dict]],
    all_meta: Dict[str, Dict],
    seeds: Sequence[int] = (42, 123, 2026),
    device: torch.device | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Sensitivity audit: pure-sEMG blind causal prediction WITHOUT test initial angle theta_0."""
    return _run_subset_loro(
        causal_raw_data, all_meta,
        eval_models=["Pure_Physics_ODE", "Ridge_EMG", "Causal_LSTM", "Causal_GRU", "Causal_Transformer", "Causal_TCN", "Hybrid_PINN_NMS"],
        seeds=seeds, device=device, use_init_theta=False,
    )


def run_causal_sosfilt_verification(
    causal_raw_data: Dict[str, List[Dict]],
    all_meta: Dict[str, Dict],
    seeds: Sequence[int] = (42, 123, 2026),
    device: torch.device | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Backwards-compatible subset runner on causal sosfilt data."""
    return _run_subset_loro(
        causal_raw_data, all_meta,
        eval_models=["Pure_Physics_ODE", "Ridge_EMG", "Causal_LSTM", "Causal_GRU", "Causal_Transformer", "Causal_TCN", "Hybrid_PINN_NMS"],
        seeds=seeds, device=device, use_init_theta=True,
    )


def run_causal_to_zerophase_target_eval(
    causal_raw_data: Dict[str, List[Dict]],
    offline_raw_data: Dict[str, List[Dict]],
    all_meta: Dict[str, Dict],
    seeds: Sequence[int] = (42, 123, 2026),
    device: torch.device | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Audit causal-EMG to unshifted zero-phase target tracking plus direct target filter lag."""
    combined_raw: Dict[str, List[Dict]] = {}
    signal_rows = []

    def index_trials(trials):
        indexed = {(int(t["task_idx"]), int(t["rep_idx"])): t for t in trials}
        if len(indexed) != len(trials):
            raise ValueError("Duplicate task/repetition in target evaluation")
        return indexed

    if set(causal_raw_data) != set(offline_raw_data):
        raise ValueError("Unpaired subjects in causal and offline caches")
    for sid in sorted(causal_raw_data):
        if all_meta[sid]["group"] not in ("Healthy", "Stroke_Paretic"):
            continue
        causal = index_trials(causal_raw_data[sid])
        offline = index_trials(offline_raw_data[sid])
        if (causal.keys() != offline.keys() or not any(rep >= 4 for _, rep in causal)
                or not {1, 2, 3}.issubset({rep for _, rep in causal})):
            raise ValueError(f"Unpaired trials or missing temporal hold-out for {sid}")
        combined_raw[sid] = []
        for key, tc in causal.items():
            to = offline[key]
            u = np.asarray(tc["u12_raw"])
            x, y = np.asarray(tc["theta"], float), np.asarray(to["theta"], float)
            if (x.ndim != 1 or x.shape != y.shape or x.size < 15 or u.shape != (x.size, 12)
                    or tc.get("start_frame") != to.get("start_frame")
                    or not np.isfinite(u).all() or not np.isfinite([x, y]).all()):
                raise ValueError(f"Misaligned or invalid trial {sid} {key}")
            if key[1] >= 4:
                signal_rows.append((sid, np.sqrt(np.mean((x - y) ** 2)), _velocity_lag_ms(x, y)))
            combined_raw[sid].append({**tc, "theta": y})

    if not signal_rows:
        raise ValueError("No matched held-out trials")
    signals = pd.DataFrame(signal_rows, columns=["subject", "rmse", "lag"]).groupby("subject").mean()
    per_seed_df, summ_df = _run_subset_loro(
        combined_raw, all_meta,
        eval_models=["Causal_TCN", "Hybrid_PINN_NMS"],
        seeds=seeds, device=device, use_init_theta=False,
    )
    lag = per_seed_df.groupby(["model", "subject"])["empirical_lag_ms"].mean().groupby(level=0).mean()
    summ_df["empirical_lag_ms"] = summ_df["model"].map(lag)
    sig_row = pd.DataFrame([{
        "model": "Target_Causal_vs_ZeroPhase_Signal",
        "overall_rmse_deg": float(signals["rmse"].mean()),
        "stroke_rmse_deg": np.nan,
        "healthy_rmse_deg": np.nan,
        "vel_r": np.nan,
        "q90_err_deg": np.nan,
        "cov90_pct": np.nan,
        "holm_p_rmse_2s": np.nan,
        "wilcoxon_p_vel_r_2s": np.nan,
        "holm_p_vel_r_2s": np.nan,
        "empirical_lag_ms": float(signals["lag"].mean()),
    }])
    return per_seed_df, pd.concat([summ_df, sig_row], ignore_index=True)


def summarize_loto_ood(loto_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate LOTO OOD per-subject metrics + two-sided & one-sided Wilcoxon vs Hybrid_PINN_NMS."""
    sub_avg = loto_df.groupby(["subject", "model"], as_index=False)[["rmse_deg", "vel_r", "q90_err_deg", "cov90_pct"]].mean()
    hyb = sub_avg[sub_avg["model"] == "Hybrid_PINN_NMS"].sort_values("subject")
    p_r1, p_r2, p_v1, p_v2 = {}, {}, {}, {}
    for mname in sorted(sub_avg["model"].unique()):
        if mname == "Hybrid_PINN_NMS":
            continue
        oth = sub_avg[sub_avg["model"] == mname].sort_values("subject")
        _, pr1 = _paired_wilcoxon(hyb["rmse_deg"].to_numpy(), oth["rmse_deg"].to_numpy(), alternative="less")
        _, pr2 = _paired_wilcoxon(hyb["rmse_deg"].to_numpy(), oth["rmse_deg"].to_numpy(), alternative="two-sided")
        _, pv1 = _paired_wilcoxon(hyb["vel_r"].to_numpy(), oth["vel_r"].to_numpy(), alternative="greater")
        _, pv2 = _paired_wilcoxon(hyb["vel_r"].to_numpy(), oth["vel_r"].to_numpy(), alternative="two-sided")
        p_r1[mname], p_r2[mname], p_v1[mname], p_v2[mname] = float(pr1), float(pr2), float(pv1), float(pv2)
    h_r1 = holm_bonferroni(p_r1)
    h_r2 = holm_bonferroni(p_r2)
    h_v2 = holm_bonferroni(p_v2)

    rows = []
    for mname in MODEL_SPECS:
        if mname not in set(sub_avg["model"].unique()):
            continue
        dm = sub_avg[sub_avg["model"] == mname]
        s_sd = loto_df[loto_df["model"] == mname].groupby("seed")["rmse_deg"].mean().std()
        rows.append({
            "model": mname,
            "loto_rmse_deg": float(dm["rmse_deg"].mean()),
            "loto_rmse_sd": float(dm["rmse_deg"].std()),
            "seed_rmse_sd": float(s_sd) if np.isfinite(s_sd) else 0.0,
            "loto_vel_r": float(dm["vel_r"].mean()),
            "loto_q90_deg": float(dm["q90_err_deg"].mean()),
            "wilcoxon_p_rmse": p_r1.get(mname, np.nan),
            "holm_p_rmse": h_r1.get(mname, np.nan),
            "wilcoxon_p_rmse_2s": p_r2.get(mname, np.nan),
            "holm_p_rmse_2s": h_r2.get(mname, np.nan),
            "wilcoxon_p_vel_r": p_v1.get(mname, np.nan),
            "wilcoxon_p_vel_r_2s": p_v2.get(mname, np.nan),
            "holm_p_vel_r_2s": h_v2.get(mname, np.nan),
        })
    return pd.DataFrame(rows)
