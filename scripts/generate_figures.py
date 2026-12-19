"""Publication figure suite (Elsevier engineering-journal style): Fig 2 - Fig 10 and Fig S1 - S6.

Composite layout: every figure answers one question and its panels share one plot type,
so rows / columns carry meaning (e.g. Fig 3: rows = fixed temporal hold-out / LOTO / ablation, columns = RMSE / r).

House style (Elsevier engineering-journal look):
  - Times New Roman for all lettering (math in STIX, which is metrically matched to Times),
    TrueType-embedded in the PDF; printed sizes 7.5-9 pt at the final 190 mm double-column width.
  - Closed axes box, inward ticks on all four sides, light dashed major grid behind the data.
  - Sub-figure captions "(a) ..." centred under each panel instead of bold titles above it.
  - Square, thin black legend frames; MATLAB-like engineering palette, with the proposed method
    (MyoManus / P4 FS-AAN) drawn in the same red in every figure.
  - 600-dpi RGB PNG + LZW TIFF + vector PDF, exported exactly <= 190 mm wide.
  - Statistics are read directly from V4 ``results/``: two-sided Holm-Bonferroni tests for
    Module 2 subject-level comparisons, subject-level Mann-Whitney U (N = 10 vs. 10) for
    Module 1, and descriptive across-profile effect sizes (no simulator p-values) for Module 3.
"""
from __future__ import annotations

import json
import gc
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
if str(_SCRIPTS.parent) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS.parent))
from stroke_hand_twin import MYOMANUS_KEY
from typing import List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker
import matplotlib.patches as mpatches
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image
from scipy.interpolate import RectBivariateSpline
from scipy.stats import gaussian_kde, wilcoxon

_INSTALLED = {f.name for f in font_manager.fontManager.ttflist}
SERIF_FONT = next((f for f in ("Times New Roman", "Times", "Nimbus Roman", "STIXGeneral") if f in _INSTALLED), "DejaVu Serif")

# Engineering palette (MATLAB-like), proposed method in red.
C = {
    "prop": "#C82423",        # proposed method (MyoManus / P4 FS-AAN)
    "prop_l": "#F4C6C3",
    "blue": "#0072BD",
    "blue_l": "#BFDDF2",
    "orange": "#D95319",
    "gold": "#EDB120",
    "purple": "#7E2F8E",
    "green": "#77AC30",
    "green_d": "#3D7A1F",
    "green_l": "#E3F1D6",
    "cyan": "#4DBEEE",
    "gray": "#808080",
    "gray_l": "#BDBDBD",
    "gray_d": "#404040",
    "red_zone": "#FBE3DF",
    "k": "#000000",
}
GROUP_COL = {"Healthy": C["blue"], "Stroke": C["orange"]}

PRINT_WIDTH_IN = 189.5 / 25.4   # stays just inside the 190 mm double-column limit
W_FULL = 7.6
_PAD_IN = 0.04

FS = 8.0          # annotation text
FS_TICK = 7.5     # tick labels
FS_LABEL = 8.5    # axis labels
FS_LEG = 7.5      # legends
FS_SUB = 9.0      # "(a) ..." sub-figure captions

MODEL_ORDER = ["Pure_Physics_ODE", "Ridge_EMG", "Causal_LSTM", "Causal_Transformer", "Causal_GRU", "Causal_TCN", MYOMANUS_KEY]
MODEL_NAME = {
    "Pure_Physics_ODE": "Phys. ODE", "Causal_LSTM": "Causal LSTM", "Ridge_EMG": "Causal Ridge", "Causal_GRU": "Causal GRU",
    "Causal_Transformer": "Causal Transf.", "Causal_TCN": "Causal TCN", MYOMANUS_KEY: "MyoManus",
}
MODEL_COL = {
    "Pure_Physics_ODE": C["gray"], "Causal_LSTM": C["gold"], "Ridge_EMG": C["cyan"], "Causal_GRU": C["green"],
    "Causal_Transformer": C["purple"], "Causal_TCN": C["blue"], MYOMANUS_KEY: C["prop"],
}
PROTO_ORDER = [
    "P1_CPM", "P2_Fixed_EMG", "P3_Standard_AAN", "P3_SafeSpeed_AAN",
    "Abl3_wo_MicroRest", "Abl1_wo_TraitDecouple", "Abl2_wo_4D_TwinCalib",
    "Abl2_MatchedSpeed", "P4_FS_AAN_Twin",
]
PROTO_NAME = {
    "P1_CPM": "Passive CPM", "P2_Fixed_EMG": "Fixed EMG", "P3_Standard_AAN": "Standard AAN",
    "P3_SafeSpeed_AAN": "Slow-speed AAN", "Abl3_wo_MicroRest": "w/o Micro-rest",
    "Abl1_wo_TraitDecouple": "Trait-corrupted observer (stress test)", "Abl2_wo_4D_TwinCalib": "w/o 4D calib.",
    "Abl2_MatchedSpeed": r"FS-AAN (fixed $P_{\rm ff}, v_{\rm ctrl}$)", "P4_FS_AAN_Twin": "MyoManus FS-AAN",
}
PROTO_TICK = {
    "P1_CPM": "Passive\nCPM", "P2_Fixed_EMG": "Fixed\nEMG", "P3_Standard_AAN": "Std.\nAAN",
    "P3_SafeSpeed_AAN": "Slow\nAAN", "Abl3_wo_MicroRest": "w/o\nRest",
    "Abl1_wo_TraitDecouple": "Trait\nstress", "Abl2_wo_4D_TwinCalib": "w/o\n4D",
    "Abl2_MatchedSpeed": "Fixed\nPff/vctrl", "P4_FS_AAN_Twin": "FS-\nAAN",
}
PROTO_COL = {
    "P1_CPM": C["gray"], "P2_Fixed_EMG": C["gray_d"], "P3_Standard_AAN": C["gold"],
    "P3_SafeSpeed_AAN": C["orange"], "Abl3_wo_MicroRest": C["purple"],
    "Abl1_wo_TraitDecouple": C["green"], "Abl2_wo_4D_TwinCalib": C["blue"],
    "Abl2_MatchedSpeed": C["cyan"], "P4_FS_AAN_Twin": C["prop"],
}
PROTO_MARK = {
    "P1_CPM": "v", "P2_Fixed_EMG": "D", "P3_Standard_AAN": "^",
    "P3_SafeSpeed_AAN": "<", "Abl3_wo_MicroRest": "s",
    "Abl1_wo_TraitDecouple": "P", "Abl2_wo_4D_TwinCalib": "X",
    "Abl2_MatchedSpeed": "p", "P4_FS_AAN_Twin": "*",
}


def apply_bspc_print_style() -> None:
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [SERIF_FONT, "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": FS,
        "axes.labelsize": FS_LABEL,
        "axes.titlesize": FS_SUB,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_LEG,
        "text.color": C["k"],
        "axes.labelcolor": C["k"],
        "axes.edgecolor": C["k"],
        "axes.linewidth": 0.6,
        "axes.labelpad": 3.0,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#D9D9D9",
        "grid.linestyle": "--",
        "grid.linewidth": 0.4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.pad": 3.0,
        "ytick.major.pad": 3.0,
        "lines.linewidth": 1.2,
        "lines.markersize": 4.0,
        "patch.linewidth": 0.6,
        "hatch.linewidth": 0.5,
        "legend.frameon": True,
        "legend.fancybox": False,
        "legend.framealpha": 1.0,
        "legend.edgecolor": C["k"],
        "legend.borderpad": 0.35,
        "legend.borderaxespad": 0.4,
        "legend.handlelength": 1.8,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.0,
        "legend.labelspacing": 0.3,
        "errorbar.capsize": 2.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 600,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def p_stars(p: float) -> str:
    if p is None or not np.isfinite(p):
        return ""
    return "***" if p < 1e-3 else ("**" if p < 1e-2 else ("*" if p < 0.05 else "n.s."))


def p_math(p: float, sym: str = "p") -> str:
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / 10 ** exp
        if round(mant, 1) >= 10.0:
            mant, exp = mant / 10.0, exp + 1
        return rf"${sym} = {mant:.1f}\times10^{{{exp}}}$"
    if p < 0.01:
        return rf"${sym} = {p:.4f}$"
    return rf"${sym} = {p:.3f}$"


def abs_rho_ci(rho: float, lo: float, hi: float) -> tuple[float, float]:
    """95% CI of |rho| implied by the CI of rho (lower bound is 0 when the CI crosses zero)."""
    a, b = abs(lo), abs(hi)
    if lo <= 0.0 <= hi:
        return 0.0, max(a, b)
    return min(a, b), max(a, b)


def sublabel(ax: plt.Axes, text: str, where: str = "below") -> None:
    """Register an Elsevier-style sub-figure caption, placed in ``_save`` once the layout is final.

    Call it before attaching a colour bar to ``ax``: the grid row is recorded now, so that captions of
    panels in the same row can share one baseline even after a colour bar re-grids the axes."""
    fig = ax.figure
    if not hasattr(fig, "_bspc_sublabels"):
        fig._bspc_sublabels = []
    spec = ax.get_subplotspec()
    key = (id(spec.get_gridspec()), spec.rowspan.stop) if spec is not None else id(ax)
    fig._bspc_sublabels.append((ax, text, where, key))


def _place_sublabels(fig: plt.Figure) -> list:
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    pad_px = 3.0 / 72.0 * fig.dpi
    labels = getattr(fig, "_bspc_sublabels", [])
    # Captions of panels in the same grid row share one baseline (the lowest panel decoration).
    row_y = {}
    for ax, _, where, key in labels:
        if where == "below":
            row_y[key] = min(row_y.get(key, np.inf), ax.get_tightbbox(r).y0)
    texts = []
    for ax, text, where, key in labels:
        ab = ax.get_window_extent(r)
        if where == "below":
            x, y = inv.transform(((ab.x0 + ab.x1) / 2.0, row_y[key] - pad_px))
            texts.append(fig.text(x, y, text, ha="center", va="top", fontsize=FS_SUB))
        else:  # above, left-aligned (stacked time-series panels)
            x, y = inv.transform((ab.x0, ab.y1 + pad_px))
            texts.append(fig.text(x, y, text, ha="left", va="bottom", fontsize=FS_SUB))
    return texts


def _fit_width(fig: plt.Figure, target_in: float = PRINT_WIDTH_IN) -> None:
    for _ in range(6):
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        width = bb.width + 2 * _PAD_IN
        if abs(width - target_in) < 0.002:
            break
        w, h = fig.get_size_inches()
        fig.set_size_inches(w + (target_in - width), h)


def _save(fig: plt.Figure, out_dir: Path, stem: str, width_mm: float = PRINT_WIDTH_IN * 25.4) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = width_mm / 25.4
    for _ in range(4):  # captions may stick out past the panels: shrink until the whole artwork fits
        _fit_width(fig, target)
        texts = _place_sublabels(fig)
        fig.canvas.draw()
        over = fig.get_tightbbox(fig.canvas.get_renderer()).width + 2 * _PAD_IN - width_mm / 25.4
        if over <= 0.002 or not texts:
            break
        for t in texts:
            t.remove()
        target -= over + 0.002
    kw = dict(bbox_inches="tight", pad_inches=_PAD_IN, facecolor="white")
    png = out_dir / f"{stem}.png"
    fig.savefig(png, dpi=600, **kw)
    fig.savefig(out_dir / f"{stem}.pdf", **kw)
    plt.close(fig)
    im = Image.open(png)
    rgb = Image.new("RGB", im.size, "white")
    rgb.paste(im, mask=im.split()[-1] if im.mode == "RGBA" else None)
    im.close()
    rgb.save(png, dpi=(600, 600), optimize=True)
    rgb.save(out_dir / f"{stem}.tif", dpi=(600, 600), compression="tiff_lzw")
    print(f"  {stem}: {rgb.size[0] / 600 * 25.4:.1f} x {rgb.size[1] / 600 * 25.4:.1f} mm @ 600 dpi")
    rgb.close()


def _fig_legend(fig: plt.Figure, gs_top: float, handles, labels=None, ncol: int = 5):
    kw = dict(loc="lower center", bbox_to_anchor=(0.5, gs_top + 0.012), bbox_transform=fig.transFigure, ncol=ncol)
    leg = fig.legend(handles, labels, **kw) if labels is not None else fig.legend(handles=handles, **kw)
    leg.get_frame().set_linewidth(0.5)
    return leg


def _legend(ax: plt.Axes, **kw):
    leg = ax.legend(**kw)
    leg.get_frame().set_linewidth(0.5)
    return leg


def draw_raincloud(ax: plt.Axes, data: List[np.ndarray], pos: Sequence[float], colors: Sequence[str],
                   markers: List[np.ndarray] | None = None, width: float = 0.32, seed: int = 0, s: float = 9.0) -> None:
    """Half violin (right) + narrow box + jittered points (left)."""
    rng = np.random.default_rng(seed)
    for i, (vals, x, col) in enumerate(zip(data, pos, colors)):
        v = np.asarray(vals, float)
        v = v[np.isfinite(v)]
        if len(v) == 0:
            continue
        if len(v) > 2 and np.std(v) > 1e-6:
            kde = gaussian_kde(v, bw_method=0.45)
            g = np.linspace(v.min() - 0.1 * np.ptp(v), v.max() + 0.1 * np.ptp(v), 160)
            d = kde(g); d = d / d.max() * width
            ax.fill_betweenx(g, x + 0.06, x + 0.06 + d, facecolor=col, alpha=0.30, edgecolor="none", zorder=2)
            ax.plot(x + 0.06 + d, g, color=col, lw=0.8, zorder=3)
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        iqr = q3 - q1
        lo, hi = max(v.min(), q1 - 1.5 * iqr), min(v.max(), q3 + 1.5 * iqr)
        bw = 0.10
        ax.plot([x, x], [lo, q1], color=C["k"], lw=0.6, zorder=4)
        ax.plot([x, x], [q3, hi], color=C["k"], lw=0.6, zorder=4)
        ax.add_patch(mpatches.Rectangle((x - bw / 2, q1), bw, max(q3 - q1, 1e-6), facecolor="white", edgecolor=C["k"], lw=0.6, zorder=5))
        ax.plot([x - bw / 2, x + bw / 2], [q2, q2], color=col, lw=1.4, solid_capstyle="butt", zorder=6)
        jit = rng.uniform(-0.30, -0.12, len(v))
        if markers is None:
            ax.scatter(x + jit, v, s=s, facecolor=col, edgecolor="white", linewidth=0.3, alpha=0.9, zorder=7)
        else:
            mk = np.asarray(markers[i])
            for m in np.unique(mk):
                sel = mk == m
                ax.scatter(x + jit[sel], v[sel], s=s, marker=m, facecolor=col, edgecolor="white", linewidth=0.3, alpha=0.9, zorder=7)


def stars_row(ax: plt.Axes, xs: Sequence[float], ps: Sequence[float], y: float, ref_x: float | None = None) -> None:
    for x, p in zip(xs, ps):
        s = p_stars(p)
        if not s:
            continue
        ax.text(x, y, s, ha="center", va="bottom", fontsize=FS if s == "n.s." else FS + 1, color=C["k"])
    if ref_x is not None:
        ax.text(ref_x, y, "ref.", ha="center", va="bottom", fontsize=FS, style="italic", color=C["prop"])


def sig_bracket(ax: plt.Axes, x1: float, x2: float, y: float, h: float, text: str) -> None:
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=C["k"], lw=0.6)
    ax.text(0.5 * (x1 + x2), y + 1.4 * h, text, ha="center", va="bottom", fontsize=FS)


# ---------------------------------------------------------------------------
# Fig 2  Trait-state observability (PhysioMio + Figshare)
# ---------------------------------------------------------------------------
def plot_fig2_observability(res_dir: Path, fig_dir: Path) -> None:
    apply_bspc_print_style()
    trade = pd.read_csv(res_dir / "module1_physiomio_clinical_identity_tradeoff.csv")
    full_tis = res_dir.parent / "data" / "physiomio" / "task_informativeness.csv"
    staged = res_dir / "module1_physiomio_task_informativeness.csv"
    tis = pd.read_csv(staged if staged.is_file() else full_tis)
    fig_cc = pd.read_csv(res_dir / "module1_figshare_cross_cohort.csv")
    trials = pd.read_csv(res_dir / "module1_figshare_trial_features.csv")
    vc_path = res_dir / "module1_physiomio_variance_components.csv"
    vc = pd.read_csv(vc_path) if vc_path.is_file() else None

    fig = plt.figure(figsize=(W_FULL, 6.3))
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.0, 1.0], hspace=0.44, wspace=0.42)

    # (a) trait-state map
    ax = fig.add_subplot(gs[0, 0])
    td = trade.dropna(subset=["ICC1"]).copy()
    x_thr, y_thr, x_lim, y_lim = 0.68, 0.32, (0.49, 0.94), (-0.02, 0.80)
    ax.add_patch(mpatches.Rectangle((x_lim[0], y_thr), x_lim[1] - x_lim[0], y_lim[1] - y_thr, facecolor=C["green_l"], edgecolor="none", zorder=0))
    ax.add_patch(mpatches.Rectangle((x_thr, y_lim[0]), x_lim[1] - x_thr, y_thr - y_lim[0], facecolor=C["red_zone"], edgecolor="none", zorder=0))
    ax.axhline(y_thr, color=C["gray_d"], ls="--", lw=0.6, zorder=1)
    ax.axvline(x_thr, color=C["gray_d"], ls="--", lw=0.6, zorder=1)
    kind_style = {
        "state": (C["blue"], "o", 46, r"State feature (RMS$_{\rm mean}$)"),
        "trait": (C["orange"], "s", 30, r"Trait features ($C_{\rm B}$, bilateral $z$)"),
        "other": (C["gray"], "o", 20, "Other sEMG features"),
    }
    for _, r in td.iterrows():
        feat = str(r["feature"])
        kind = "state" if feat == "rms_mean" else ("trait" if feat in ("C_B", "bilateral_mean_z") else "other")
        col, mk, sz, _ = kind_style[kind]
        icc, rho = float(r["ICC1"]), abs(float(r["rho"]))
        lo, hi = abs_rho_ci(float(r["rho"]), float(r["rho_ci_lo"]), float(r["rho_ci_hi"]))
        ax.errorbar(icc, rho, yerr=[[rho - lo], [hi - rho]], fmt="none", ecolor=col, elinewidth=0.7, capsize=1.8, capthick=0.6, zorder=3)
        ax.scatter(icc, rho, s=sz, marker=mk, facecolor=col, edgecolor=C["k"], linewidth=0.5, zorder=5 if kind != "other" else 4)
    r_rms = td[td["feature"] == "rms_mean"].iloc[0]
    ax.annotate(r"RMS$_{\rm mean}$ (state)" + "\n" + rf"ICC = {r_rms['ICC1']:.2f}, CIUR = {r_rms['CIUR']:.2f}" + "\n" + rf"$\rho$ = {r_rms['rho']:.2f}", (r_rms["ICC1"], abs(r_rms["rho"])),
                xytext=(0.78, 0.63), textcoords="data", ha="center", va="center", fontsize=FS, color=C["blue"],
                arrowprops=dict(arrowstyle="-", color=C["blue"], lw=0.5, shrinkB=4))
    r_cb = td[td["feature"] == "C_B"]
    if len(r_cb):
        r0 = r_cb.iloc[0]
        ax.annotate(rf"$C_{{\rm B}}$, bilateral $z$" + "\n" + rf"(trait, ICC $\approx$ {r0['ICC1']:.2f})",
                    (r0["ICC1"], abs(r0["rho"])), xytext=(0.845, 0.215),
                    textcoords="data", ha="center", va="center", fontsize=FS, color=C["orange"],
                    arrowprops=dict(arrowstyle="-", color=C["orange"], lw=0.5, shrinkB=4))
    ax.text(x_lim[0] + 0.008, y_lim[1] - 0.02, "Clinical-state zone", fontsize=FS, style="italic", color=C["green_d"], va="top")
    ax.text(x_lim[1] - 0.008, y_lim[0] + 0.015, "Trait-confounded zone", fontsize=FS, style="italic", color=C["prop"], ha="right", va="bottom")
    ax.set_xlim(*x_lim); ax.set_ylim(*y_lim)
    ax.set_xlabel("Between-subject ICC(1,1)")
    ax.set_ylabel(r"|Spearman $\rho$| with clinical score")
    ax.grid(False)
    sublabel(ax, "(a) Trait–state map (PhysioMio)")

    # (b) task informativeness
    ax = fig.add_subplot(gs[0, 1])
    tis_s = tis.sort_values("TIS", ascending=True).tail(9).reset_index(drop=True)
    task_clean = {
        "SphereGrasp": "Sphere grasp", "PinchGraspMiddle": "Pinch grasp (middle)", "DiameterGrasp": "Diameter grasp",
        "PinchGraspRing": "Pinch grasp (ring)", "HookGrasp": "Hook grasp", "WristDorsiFlexion": "Wrist dorsiflexion",
        "MassFlexion": "Mass flexion", "PinchGraspPinkie": "Pinch grasp (little)", "ThumbAdduction": "Thumb adduction",
    }
    y = np.arange(len(tis_s))
    top3 = tis_s["TIS_rank"].astype(int) <= 3
    ax.barh(y, tis_s["TIS"], height=0.62, color=np.where(top3, C["blue"], C["gray_l"]), edgecolor=C["k"], linewidth=0.5, zorder=3)
    ax.axvline(0, color=C["k"], lw=0.6, zorder=4)
    for yi, r in tis_s.iterrows():
        if int(r["TIS_rank"]) <= 3:
            ax.text(float(r["TIS"]) + 0.03, yi, rf"$\rho$ = {r['clin_rho']:.2f}", va="center", ha="left", fontsize=FS, color=C["blue"])
    ax.set_yticks(y); ax.set_yticklabels([task_clean.get(str(t), str(t)) for t in tis_s["task"]])
    ax.set_xlim(min(0.0, float(tis_s["TIS"].min())) - 0.12, float(tis_s["TIS"].max()) + 0.38)
    ax.set_ylim(-0.6, len(tis_s) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Task informativeness score (TIS)")
    _legend(ax, handles=[mpatches.Patch(facecolor=C["blue"], edgecolor=C["k"], lw=0.5, label="Top-3 tasks"),
                         mpatches.Patch(facecolor=C["gray_l"], edgecolor=C["k"], lw=0.5, label="Other ADL tasks")], loc="lower right")
    sublabel(ax, "(b) Motor-task informativeness (PhysioMio)")

    # (c) cross-cohort AUC
    ax = fig.add_subplot(gs[1, 0])
    dfc = fig_cc.sort_values("healthy_vs_stroke_AUC", ascending=True).reset_index(drop=True)
    feat_map = {
        "ext_flex_ratio": "Ext./flex. ratio", "hand_rom_deg": "Hand ROM", "hand_peak_vel_dps": "Hand peak velocity",
        "wrist_rom_deg": "Wrist ROM", "ext_rms_norm": "Ext. RMS (norm.)", "spatial_entropy": "Spatial entropy",
        "top3_muscle_frac": "Top-3 muscle fraction", "distal_prox_ratio": "Distal/proximal ratio",
    }
    y = np.arange(len(dfc))
    ax.axvline(0.5, color=C["gray_d"], ls="--", lw=0.7, zorder=2)
    for yi, r in dfc.iterrows():
        auc, p = float(r["healthy_vs_stroke_AUC"]), float(r["holm_p"] if "holm_p" in r.index else r["mannwhitney_p"])
        col = C["blue"] if p < 0.05 else C["gray"]
        ax.plot([0.5, auc], [yi, yi], color=col, lw=1.4, zorder=3, solid_capstyle="butt")
        ax.scatter(auc, yi, s=26, facecolor=col, edgecolor=C["k"], linewidth=0.5, zorder=4)
        ax.text(auc + 0.012, yi, f"{auc:.3f} {p_stars(p)}", va="center", ha="left", fontsize=FS)
    ax.text(0.505, -0.55, "chance", fontsize=FS - 0.5, style="italic", color=C["gray_d"], va="center")
    ax.set_yticks(y); ax.set_yticklabels([feat_map.get(f, f) for f in dfc["feature"]])
    ax.set_ylim(-0.9, len(dfc) - 0.4); ax.set_xlim(0.45, 1.11)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Subject-level ROC-AUC, healthy vs. stroke")
    sublabel(ax, f"(c) Cross-cohort discrimination (Figshare, N = {trials.subject.nunique()})")

    # (d) extensor/flexor separation
    ax = fig.add_subplot(gs[1, 1])
    h = trials.loc[trials["is_stroke"] == 0, "ext_flex_ratio"].to_numpy()
    s = trials.loc[trials["is_stroke"] == 1, "ext_flex_ratio"].to_numpy()
    n_h = trials.loc[trials["is_stroke"] == 0, "subject"].nunique(); n_s = trials.loc[trials["is_stroke"] == 1, "subject"].nunique()
    draw_raincloud(ax, [h, s], [0.0, 1.0], [GROUP_COL["Healthy"], GROUP_COL["Stroke"]], width=0.34, seed=7, s=5.0)
    med = trials.groupby(["subject", "is_stroke"])["ext_flex_ratio"].mean().reset_index()
    for st, x in [(0, 0.0), (1, 1.0)]:
        m = med.loc[med["is_stroke"] == st, "ext_flex_ratio"].to_numpy()
        ax.scatter(np.full_like(m, x + 0.20), m, s=14, marker="D", facecolor="white", edgecolor=C["k"], linewidth=0.6, zorder=8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Healthy\n(N = {n_h}, n = {len(h)})", f"Stroke (paretic)\n(N = {n_s}, n = {len(s)})"])
    ax.set_xlim(-0.5, 1.55)
    top = max(h.max(), s.max()); bot = min(h.min(), s.min())
    ax.set_ylim(bot - 0.05, top + 0.16)
    ax.grid(axis="x", visible=False)
    r_ef = fig_cc.set_index("feature").loc["ext_flex_ratio"]
    sig_bracket(ax, 0.0, 1.0, top + 0.03, 0.02,
                f"Subject AUC = {r_ef['healthy_vs_stroke_AUC']:.3f} ({r_ef.get('auc_favored_group', 'higher')}), "
                + p_math(float(r_ef["holm_p"] if "holm_p" in r_ef.index else r_ef["mannwhitney_p"]))
                + f" {p_stars(r_ef['holm_p'] if 'holm_p' in r_ef.index else r_ef['mannwhitney_p'])}")
    ax.set_ylabel("Extensor-to-flexor ratio")
    _legend(ax, handles=[Line2D([0], [0], marker="o", ls="none", markerfacecolor=C["gray"], markeredgecolor="white", ms=3.5, label="Trial"),
                         Line2D([0], [0], marker="D", ls="none", markerfacecolor="white", markeredgecolor=C["k"], ms=3.8, label="Subject mean")],
            loc="lower left", ncol=2)
    sublabel(ax, "(d) Extensor/flexor separation (subject-level test)")

    _save(fig, fig_dir, "Fig2_Trait_State_Observability")


# ---------------------------------------------------------------------------
# Fig 4  Example held-out stroke trial
# ---------------------------------------------------------------------------
def plot_fig4_tracking(res_dir: Path, fig_dir: Path) -> None:
    apply_bspc_print_style()
    ex = json.loads((res_dir / "module2_example_stroke_trace.json").read_text(encoding="utf-8"))
    th = np.array(ex["theta_true"]); ph = np.array(ex["theta_phys"])
    tcn = np.array(ex["pred_Causal_TCN"]); hyb = np.array(ex[f"pred_{MYOMANUS_KEY}"]); sd = np.array(ex[f"std_{MYOMANUS_KEY}"])
    a_ext = np.array(ex["a_ext"]); a_flx = np.array(ex["a_flx"])
    t = np.arange(len(th)) / 25.0

    fig = plt.figure(figsize=(W_FULL, 5.5))
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.6, 1.0], height_ratios=[1.35, 1.0], hspace=0.48, wspace=0.28)

    ax = fig.add_subplot(gs[0, 0])
    ax.fill_between(t, hyb - 1.645 * sd, hyb + 1.645 * sd, color=C["prop_l"], alpha=0.8, lw=0, label="90% PI (MyoManus)")
    ax.plot(t, th, color=C["k"], lw=1.4, label="Motion capture", zorder=5)
    ax.plot(t, ph, color=C["gray"], lw=1.0, ls="--", label="Phys. ODE")
    ax.plot(t, tcn, color=C["blue"], lw=1.0, ls="-.", label="Causal TCN")
    ax.plot(t, hyb, color=C["prop"], lw=1.2, label="MyoManus", zorder=6)
    lo = min(th.min(), ph.min(), tcn.min(), (hyb - 1.645 * sd).min()); hi = max(th.max(), tcn.max(), (hyb + 1.645 * sd).max(), ph.max())
    ax.set_xlim(t[0], t[-1]); ax.set_ylim(lo - 3, hi + 0.36 * (hi - lo))
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Hand angle (deg)")
    _legend(ax, loc="upper left", ncol=3)
    sublabel(ax, f"(a) Median-RMSE stroke trial ({ex['subject']}, RMSE = {ex['trial_rmse_deg']:.2f}°)")

    ax = fig.add_subplot(gs[1, 0])
    ax.plot(t, a_ext, color=C["blue"], lw=1.0, label=r"Extensor $a_{\rm ext}$")
    ax.plot(t, a_flx, color=C["orange"], lw=1.0, ls="--", label=r"Flexor $a_{\rm flx}$")
    ax.set_xlim(t[0], t[-1]); ax.set_ylim(0, max(a_ext.max(), a_flx.max()) * 1.35)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Activation (a.u.)")
    _legend(ax, loc="upper left", ncol=2)
    sublabel(ax, "(b) Causal muscle-activation estimates")

    ax = fig.add_subplot(gs[0, 1])
    for name, pred, col, ls, lw in [("MyoManus", hyb, C["prop"], "-", 1.3), ("Causal TCN", tcn, C["blue"], "-.", 1.1), ("Phys. ODE", ph, C["gray"], "--", 1.1)]:
        ae = np.sort(np.abs(th - pred))
        rmse = float(np.sqrt(np.mean((th - pred) ** 2)))
        ax.plot(ae, np.arange(1, len(ae) + 1) / len(ae) * 100, color=col, ls=ls, lw=lw, label=f"{name} ({rmse:.1f}°)")
    ax.axvline(5.0, color=C["green_d"], ls=":", lw=0.9)
    ax.text(5.4, 8, "5° tolerance", rotation=90, fontsize=FS - 0.5, color=C["green_d"], va="bottom")
    ax.set_xlim(0, max(16.0, *(np.max(np.abs(th - p)) for p in (ph, tcn, hyb)))); ax.set_ylim(0, 102)
    ax.set_xlabel("Absolute error (deg)"); ax.set_ylabel("Cumulative proportion (%)")
    _legend(ax, loc="lower right", title="Model (RMSE)", title_fontsize=FS_LEG)
    sublabel(ax, "(c) Empirical CDF of absolute error")

    ax = fig.add_subplot(gs[1, 1])
    lo_p, hi_p = min(th.min(), hyb.min(), tcn.min()) - 4, max(th.max(), hyb.max(), tcn.max()) + 4
    g = np.linspace(lo_p, hi_p, 50)
    ax.fill_between(g, g - 5, g + 5, color=C["green_l"], lw=0, label="±5° band")
    ax.plot(g, g, color=C["k"], lw=0.6, ls="--")
    ax.scatter(th, tcn, s=4, color=C["blue"], alpha=0.45, lw=0, label="Causal TCN")
    ax.scatter(th, hyb, s=4, color=C["prop"], alpha=0.7, lw=0, label="MyoManus")
    ax.set_xlim(lo_p, hi_p); ax.set_ylim(lo_p, hi_p); ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Measured angle (deg)"); ax.set_ylabel("Predicted angle (deg)")
    _legend(ax, loc="upper left", markerscale=2.0, handletextpad=0.2)
    sublabel(ax, "(d) Predicted vs. measured angle")

    _save(fig, fig_dir, "Fig4_Stroke_Tracking_Trajectory")


# ---------------------------------------------------------------------------
# Fig 8  Closed-loop telemetry with mismatched dual-state observer
# ---------------------------------------------------------------------------
def plot_fig8_telemetry(res_dir: Path, fig_dir: Path) -> None:
    apply_bspc_print_style()
    o = json.loads((res_dir / "module3_dual_state_observer.json").read_text(encoding="utf-8"))
    t = np.array(o["t"]); th = np.array(o["theta"]); pr = np.array(o["pressure"])
    mf, mfh = np.array(o["mf"]), np.array(o["mf_hat"]); sl, slh = np.array(o["slk"]), np.array(o["slk_hat"]); sp = np.array(o["spast"])
    duration = float(o["cycle_duration_s"])
    rests = [(i * duration, (i + 1) * duration) for i, rest in enumerate(o["rest_cycles"]) if rest]

    fig, axes = plt.subplots(4, 1, figsize=(W_FULL, 6.2), sharex=True, gridspec_kw={"hspace": 0.48, "height_ratios": [1.3, 1.1, 0.75, 0.75]})
    for ax in axes:
        for k, (a, b) in enumerate(rests):
            ax.axvspan(a, b, color=C["green_l"], lw=0, zorder=0, label="Micro-rest" if (ax is axes[0] and k == 0) else None)
        ax.grid(axis="x", visible=False)

    ax = axes[0]
    axr = ax.twinx()
    axr.fill_between(t, 0, pr, color=C["blue_l"], alpha=0.6, lw=0)
    axr.plot(t, pr, color=C["blue"], lw=0.9, label="Glove pressure")
    axr.set_ylim(0, 130); axr.set_ylabel("Pressure (kPa)", color=C["blue"])
    axr.tick_params(axis="y", direction="in", colors=C["blue"]); axr.spines["right"].set_color(C["blue"]); axr.grid(False)
    ax.tick_params(axis="y", right=False)
    ax.plot(t, th, color=C["k"], lw=1.1, label=r"Hand angle $\theta$", zorder=5)
    ax.axhline(5.0, color=C["green_d"], ls=":", lw=0.8, label="Target (5°)")
    ax.set_zorder(axr.get_zorder() + 1); ax.patch.set_visible(False)
    ax.set_ylabel("Angle (deg)"); ax.set_ylim(-5, 78)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = axr.get_legend_handles_labels()
    _legend(ax, handles=h1 + h2, labels=l1 + l2, loc="upper right", ncol=4)
    reg = str(o.get("mismatch_regime") or "")
    if reg == "Exact_20pct_F_rate":
        tag = f", +{o.get('F_rate_mismatch_pct', 20):.0f}% fatigue-rate mismatch, {o.get('init_p_floor_kPa', 100):.0f} kPa init."
    elif reg.startswith("Param_") and reg.endswith("pct"):
        tag = f", ±{reg[6:-3]}% plant–model mismatch"
    else:
        tag = ""
    sublabel(ax, f"(a) Closed-loop telemetry ({o['subject']}{tag})", where="above")

    ax = axes[1]
    ax.plot(t, mf, color=C["k"], lw=1.1, label=r"True $M_{\rm F}$")
    ax.plot(t, mfh, color=C["prop"], lw=1.0, ls="--", label=rf"Observer $\hat{{M}}_{{\rm F}}$ (RMSE = {o['mf_rmse']:.3f})")
    ax.axhline(0.28, color=C["gray_d"], ls=":", lw=0.8, label="Rest trigger (0.28)")
    ax.set_ylabel(r"Fatigue $M_{\rm F}$"); ax.set_ylim(-0.02, max(0.56, float(max(mf.max(), mfh.max())) * 1.25))
    _legend(ax, loc="upper right", ncol=3)
    sublabel(ax, "(b) Fatigue estimation under unmodelled parameter mismatch", where="above")

    ax = axes[2]
    ax.plot(t, sl, color=C["k"], lw=1.1, label=r"True slacking $S$")
    ax.plot(t, slh, color=C["prop"], lw=1.0, ls="--", label=rf"Load-share monitor $\hat{{S}}$")
    ax.axhline(0.15, color=C["gray_d"], ls=":", lw=0.8, label="Slow shed (0.15)")
    ax.axhline(0.35, color=C["gray"], ls="--", lw=0.7, label="Fast shed (0.35)")
    sl_top = max(0.52, float(max(sl.max(), slh.max())) * 1.38)
    ax.set_ylabel(r"Slacking / share"); ax.set_ylim(-0.03, sl_top); ax.set_yticks([0, 0.15, 0.35])
    _legend(ax, loc="upper right", ncol=3)
    sublabel(ax, "(c) Over-assistance load-share monitor vs. true slacking", where="above")

    ax = axes[3]
    ax.plot(t, sp, color=C["orange"], lw=1.0, label=r"Reflex torque $\tau_{\rm spast}$")
    ax.axhline(0.14, color=C["prop"], ls="--", lw=0.8, label="Safety ceiling (0.14 N·m)")
    sp_top = max(0.26, float(sp.max()) * 1.25)
    ax.set_ylabel(r"$\tau_{\rm spast}$ (N·m)"); ax.set_ylim(-0.015, sp_top)
    ax.set_yticks([0, 0.14, round(0.8 * sp_top, 1)] if sp_top > 0.30 else [0, 0.1, 0.2])
    ax.set_xlabel("Time (s)"); ax.set_xlim(t[0] - 1, t[-1] + 1)
    _legend(ax, loc="upper right", ncol=2)
    sublabel(ax, "(d) Stretch-reflex torque under the velocity cap", where="above")
    fig.align_ylabels(axes)

    _save(fig, fig_dir, "Fig8_Closed_Loop_Telemetry")


# ---------------------------------------------------------------------------
# Statistics helpers (same conventions as the analysis pipeline)
#   * model vs. MyoManus and protocol vs. P4 on the primary metric: one-sided
#     Wilcoxon signed-rank on subject means (H1: proposed method better), Holm-corrected;
#   * ablation and secondary outcomes: two-sided Wilcoxon, Holm-corrected.
# ---------------------------------------------------------------------------
def holm(ps: Sequence[float]) -> np.ndarray:
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def wilcox_p(x: np.ndarray, y: np.ndarray, alternative: str = "two-sided") -> float:
    d = np.asarray(x, float) - np.asarray(y, float)
    if np.all(np.abs(d) < 1e-9):
        return 1.0
    return float(wilcoxon(x, y, alternative=alternative).pvalue)


MODEL_TICK = {
    "Pure_Physics_ODE": "Phys.\nODE", "Causal_LSTM": "LSTM", "Ridge_EMG": "Ridge", "Causal_GRU": "GRU",
    "Causal_Transformer": "Transf.", "Causal_TCN": "TCN", MYOMANUS_KEY: "MyoManus",
}
PROTO_CODE = {
    "P1_CPM": "CPM", "P2_Fixed_EMG": "Fixed EMG", "P3_Standard_AAN": "Std. AAN", "P3_SafeSpeed_AAN": "Slow AAN",
    "Abl3_wo_MicroRest": "w/o Rest", "Abl1_wo_TraitDecouple": "Trait stress", "Abl2_wo_4D_TwinCalib": "w/o 4D",
    "Abl2_MatchedSpeed": "Fixed Pff/vctrl", "P4_FS_AAN_Twin": "FS-AAN",
}


def _highlight_last_tick(ax: plt.Axes) -> None:
    tl = ax.get_xticklabels()[-1]
    tl.set_color(C["prop"]); tl.set_fontweight("bold")


def _rain_panel(ax: plt.Axes, data: List[np.ndarray], colors: Sequence[str], ticks: Sequence[str], ps: Sequence[float] | None,
                ylabel: str, markers: List[np.ndarray] | None = None, seed: int = 0, ref: bool = True,
                y0: float | None = None, highlight_last: bool = True) -> None:
    """One raincloud panel with per-group significance labels against the last (reference) group."""
    x = np.arange(len(data), dtype=float)
    draw_raincloud(ax, data, x, colors, markers=markers, width=0.30, seed=seed, s=7.0)
    lo = min(np.min(d) for d in data); hi = max(np.max(d) for d in data)
    span = (hi - lo) or 1.0
    bottom = y0 if y0 is not None else lo - 0.14 * span
    ax.set_ylim(bottom, hi + 0.24 * span)
    if ps is not None:
        stars_row(ax, x[:len(ps)], ps, hi + 0.07 * span, ref_x=x[-1] if ref else None)
    ax.set_xticks(x); ax.set_xticklabels(ticks)
    if highlight_last:
        _highlight_last_tick(ax)
    ax.set_xlim(-0.6, len(data) - 0.4)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(ylabel)


# ---------------------------------------------------------------------------
# Fig 3  Decoder benchmark: rows = fixed temporal hold-out / LOTO / ablation, columns = RMSE / velocity r
# ---------------------------------------------------------------------------
def plot_fig3_benchmark(res_dir: Path, fig_dir: Path) -> None:
    apply_bspc_print_style()
    loro = pd.read_csv(res_dir / "module2_loro_per_seed.csv")
    loro_sum = pd.read_csv(res_dir / "module2_loro_summary.csv").set_index("model")
    loto = pd.read_csv(res_dir / "module2_loto_ood_per_seed.csv")
    loto_sum = pd.read_csv(res_dir / "module2_loto_ood_summary.csv").set_index("model")
    abl = pd.read_csv(res_dir / "module2_ablation_per_seed.csv")
    abl_sum = pd.read_csv(res_dir / "module2_ablation_summary.csv").set_index("variant")
    _check_fingerprints(loro, loto, abl)
    base = MODEL_ORDER[:-1]
    cols = [MODEL_COL[m] for m in MODEL_ORDER]
    ticks = [MODEL_TICK[m] for m in MODEL_ORDER]

    fig = plt.figure(figsize=(W_FULL, 8.3))
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.62, wspace=0.26)

    # Fixed temporal hold-out (causal sosfilt mainline, both cohorts); marker shape = cohort
    sub = loro.groupby(["subject", "group", "model"], as_index=False)[["rmse_deg", "vel_r"]].mean()
    grp = sub[sub["model"] == MYOMANUS_KEY].set_index("subject")["group"]
    wide = sub.pivot(index="subject", columns="model")
    mk = np.where(grp.loc[wide.index] == "Stroke_Paretic", "o", "^")
    p_rmse = [float(loro_sum.loc[m, "holm_p_rmse_2s"]) for m in base]
    p_r = [float(loro_sum.loc[m, "holm_p_vel_r_2s"]) for m in base]
    ax = fig.add_subplot(gs[0, 0])
    _rain_panel(ax, [wide["rmse_deg"][m].to_numpy() for m in MODEL_ORDER], cols, ticks, p_rmse, "Held-out RMSE (deg)",
                markers=[mk] * 7, seed=11, y0=0.0)
    n_st = int((grp == "Stroke_Paretic").sum()); n_he = len(grp) - n_st
    _legend(ax, handles=[Line2D([0], [0], marker="o", ls="none", markerfacecolor=C["gray"], markeredgecolor="white", ms=4, label=f"Stroke (N = {n_st})"),
                         Line2D([0], [0], marker="^", ls="none", markerfacecolor=C["gray"], markeredgecolor="white", ms=4, label=f"Healthy (N = {n_he})")],
            loc="upper right", bbox_to_anchor=(1.0, 0.83), fontsize=FS_LEG - 0.5)
    sublabel(ax, f"(a) Fixed temporal hold-out: RMSE (N = {len(wide)})")
    ax = fig.add_subplot(gs[0, 1])
    _rain_panel(ax, [wide["vel_r"][m].to_numpy() for m in MODEL_ORDER], cols, ticks, p_r, r"Velocity correlation $r$",
                markers=[mk] * 7, seed=12)
    sublabel(ax, "(b) Fixed temporal hold-out: velocity r, pooled Holm")
    strat_path = res_dir / "module2_loro_stratified.csv"
    if strat_path.is_file():
        strat = pd.read_csv(strat_path)
        stroke_r = strat[(strat["group"] == "Stroke_Paretic") & (strat["metric"] == "vel_r")]
        if len(stroke_r):
            row = stroke_r.iloc[0]
            ax.text(0.98, 0.04, f"Stroke only: Δr = {row['mean_difference']:+.3f}, p = {row['wilcoxon_p']:.2f}",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=FS - 1.0,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.2), zorder=9)

    # LOTO (causal IIR, stroke only)
    sub = loto.groupby(["subject", "model"])[["rmse_deg", "vel_r"]].mean().unstack()
    p_rmse = [float(loto_sum.loc[m, "holm_p_rmse_2s"]) for m in base]
    p_r = [float(loto_sum.loc[m, "holm_p_vel_r_2s"]) for m in base]
    ax = fig.add_subplot(gs[1, 0])
    _rain_panel(ax, [sub["rmse_deg"][m].to_numpy() for m in MODEL_ORDER], cols, ticks, p_rmse, "Unseen-task RMSE (deg)", seed=23)
    sublabel(ax, f"(c) LOTO (causal IIR): unseen-task RMSE (stroke, N = {len(sub)})")
    ax = fig.add_subplot(gs[1, 1])
    _rain_panel(ax, [sub["vel_r"][m].to_numpy() for m in MODEL_ORDER], cols, ticks, p_r, r"Velocity correlation $r$", seed=24)
    sublabel(ax, "(d) LOTO (causal IIR): velocity correlation")

    # Ablation: paired change versus the full model (two-sided Holm)
    order = ["Abl_wo_PhysicsCore_TCN", "Abl_wo_PhysicsResidual_KeepFeats", "Abl_wo_VelocityLoss",
             "Abl_wo_BuchananAct", "Abl_wo_PhysicsFeats"]
    expected = {f"Full_{MYOMANUS_KEY}", *order}
    if (set(abl_sum.index) != expected or not abl_sum.index.is_unique
            or abl.duplicated(["subject", "seed", "variant"]).any()
            or any(v != expected for v in abl.groupby(["subject", "seed"])["variant"].agg(set))):
        raise ValueError("Fig 3 requires all six paired variants from stage2b")
    names = ["Causal TCN\n(no ODE)", "No residual\nkeep feats.", "No velocity\nloss",
             "No Buchanan", "No ODE\nfeatures"]
    sm = abl.groupby(["subject", "variant"])[["rmse_deg", "vel_r"]].mean().unstack()
    for j, (met, lab, pcol) in enumerate([("rmse_deg", r"$\Delta$RMSE (deg), variant $-$ full", "holm_p_rmse"),
                                          ("vel_r", r"$\Delta r$, variant $-$ full", "holm_p_vel_r")]):
        ax = fig.add_subplot(gs[2, j])
        d = [(sm[met][v] - sm[met][f"Full_{MYOMANUS_KEY}"]).to_numpy() for v in order]
        ps = [float(abl_sum.loc[v, pcol]) for v in order]
        ax.axhline(0, color=C["prop"], ls="--", lw=0.8, zorder=2)
        _rain_panel(ax, d, [C["gray_d"]] * len(order), names, ps, lab, seed=5 + j, ref=False, highlight_last=False)
        sublabel(ax, f"({'ef'[j]}) Ablation: change in {'RMSE' if j == 0 else 'velocity correlation'} (N = {len(sm)})")

    _save(fig, fig_dir, "Fig3_Decoder_Benchmark")


# ---------------------------------------------------------------------------
# Fig 5  4D biomarker validity: row 1 = group distributions, row 2 = clinical association
# ---------------------------------------------------------------------------
BIOMARKERS = [("alpha_ext", r"$\alpha_{\rm ext}$", "extensor drive"), ("beta_coact", r"$\beta_{\rm coact}$", "co-activation"),
              ("gamma_spast", r"$\gamma_{\rm spast}$", "spasticity"), ("K_pass", r"$K_{\rm pass}$", "passive stiffness")]


def plot_fig5_biomarkers(res_dir: Path, fig_dir: Path) -> None:
    apply_bspc_print_style()
    bio = pd.read_csv(res_dir / "module2_4d_biomarkers.csv")
    cv = pd.read_csv(res_dir / "module2_4d_construct_validity.csv").set_index("biomarker")
    mw_holm = holm([float(cv.loc[bm, "mannwhitney_p"]) for bm, _, _ in BIOMARKERS])
    groups = [("Healthy", "Healthy", C["blue"]), ("Stroke_Intact", "Intact", C["gray"]), ("Stroke_Paretic", "Paretic", C["orange"])]

    fig = plt.figure(figsize=(W_FULL, 5.2))
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.46, wspace=0.50, top=0.92)
    for j, (bm, sym, desc) in enumerate(BIOMARKERS):
        r = cv.loc[bm]
        # row 1: three-group distribution
        ax = fig.add_subplot(gs[0, j])
        data = [bio.loc[bio["group"] == g, bm].to_numpy() for g, _, _ in groups]
        draw_raincloud(ax, data, [0, 1, 2], [c for _, _, c in groups], width=0.30, seed=40 + j, s=8.0)
        lo = min(d.min() for d in data); hi = max(d.max() for d in data); span = hi - lo
        ax.set_ylim(lo - 0.08 * span, hi + 0.42 * span)
        sig_bracket(ax, 0, 2, hi + 0.08 * span, 0.04 * span, rf"$|\delta|$ = {abs(r['cliffs_delta']):.2f} {p_stars(mw_holm[j])}")
        ax.text(0.03, 0.97, f"ICC: H {r['split_half_ICC1_healthy']:.2f}, S {r['split_half_ICC1_stroke']:.2f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=FS - 0.8)
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels([n for _, n, _ in groups])
        ax.set_xlim(-0.55, 2.55); ax.grid(axis="x", visible=False)
        ax.set_ylabel(sym)
        sublabel(ax, f"({'abcd'[j]}) {sym}, {desc}")
        # row 2: association with L-CA (pooled N = 20 and within-stroke N = 10)
        ax = fig.add_subplot(gs[1, j])
        rng = np.random.default_rng(60 + j)
        for g, lab, col, mkr in [("Healthy", "Healthy", C["blue"], "o"), ("Stroke_Paretic", "Stroke (paretic)", C["orange"], "s")]:
            d = bio[bio["group"] == g]
            ax.scatter(d["L_CA"] + rng.uniform(-0.12, 0.12, len(d)), d[bm], s=16, marker=mkr, facecolor=col, edgecolor=C["k"],
                       linewidth=0.4, zorder=4, label=lab)
        ax.text(0.03, 0.97,
                rf"$\rho_{{\rm pooled}}$ = {r['spearman_rho_L_CA']:+.2f} {p_stars(r['spearman_p_L_CA'])}" + "\n"
                + rf"$\rho_{{\rm S}}$ = {r['spearman_rho_L_CA_stroke']:+.2f} {p_stars(r['spearman_p_L_CA_stroke_holm'] if 'spearman_p_L_CA_stroke_holm' in r.index else r['spearman_p_L_CA_stroke'])}",
                transform=ax.transAxes, ha="left", va="top", fontsize=FS - 0.5, linespacing=1.18)
        yl = ax.get_ylim(); ax.set_ylim(yl[0], yl[1] + 0.36 * (yl[1] - yl[0]))
        ax.set_xticks([3, 4, 5, 6]); ax.set_xlim(2.5, 6.5)
        ax.set_xlabel(r"$L_{\rm CA}$ score"); ax.set_ylabel(sym)
        sublabel(ax, rf"({'efgh'[j]}) {sym} vs. $L_{{\rm CA}}$ (N = {bio[bio.group.isin(['Healthy', 'Stroke_Paretic'])].subject.nunique()})")
    n = bio.groupby("group").size()
    _fig_legend(fig, 0.92, [Line2D([0], [0], marker="o", ls="none", markerfacecolor=C["blue"], markeredgecolor=C["k"], markeredgewidth=0.4, ms=4.5, label=f"Healthy (N = {n['Healthy']})"),
                            Line2D([0], [0], marker="o", ls="none", markerfacecolor=C["gray"], markeredgecolor=C["k"], markeredgewidth=0.4, ms=4.5, label=f"Stroke, intact side (N = {n['Stroke_Intact']})"),
                            Line2D([0], [0], marker="s", ls="none", markerfacecolor=C["orange"], markeredgecolor=C["k"], markeredgewidth=0.4, ms=4.5, label=f"Stroke, paretic side (N = {n['Stroke_Paretic']})")], ncol=3)

    _save(fig, fig_dir, "Fig5_4D_Biomarker_Validity")


# ---------------------------------------------------------------------------
# Fig 6  Individual phenotype profiles
# ---------------------------------------------------------------------------
def plot_fig6_phenotype(res_dir: Path, fig_dir: Path) -> None:
    apply_bspc_print_style()
    bio = pd.read_csv(res_dir / "module2_4d_biomarkers.csv")
    fig = plt.figure(figsize=(W_FULL, 3.7))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.3], wspace=0.40)

    ax = fig.add_subplot(gs[0, 0], projection="polar")
    H = bio[bio["group"] == "Healthy"]; S = bio[bio["group"] == "Stroke_Paretic"].sort_values("L_CA")

    def _vec(r):
        return np.array([np.clip((1.15 - r["alpha_ext"]) / 0.70, 0.05, 1.0), np.clip(r["beta_coact"] / 0.55, 0.05, 1.0),
                         np.clip(r["gamma_spast"] / 0.65, 0.05, 1.0), np.clip((r["K_pass"] - 0.55) / 0.75, 0.05, 1.0)])
    ang = np.linspace(0, 2 * np.pi, 4, endpoint=False).tolist(); ang += ang[:1]
    p_sp = S.loc[S["gamma_spast"].idxmax()]; p_st = S.loc[S["K_pass"].idxmax()]
    for lab, v, col, ls, fill in [(f"Healthy (N = {len(H)})", _vec(H.mean(numeric_only=True)), C["blue"], "-", True),
                                  (f"Stroke (N = {len(S)})", _vec(S.mean(numeric_only=True)), C["orange"], "-", True),
                                  (f"{p_sp['subject']} (max spast.)", _vec(p_sp), C["purple"], "--", False),
                                  (f"{p_st['subject']} (max stiff.)", _vec(p_st), C["green"], ":", False)]:
        vv = v.tolist() + [v[0]]
        ax.plot(ang, vv, color=col, ls=ls, lw=1.2, label=lab)
        if fill:
            ax.fill(ang, vv, color=col, alpha=0.12, lw=0)
    ax.set_theta_offset(np.pi / 4)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(["Extensor\nweakness", "Co-\ncontraction", "Spasticity\ncatch", "Passive\nstiffness"])
    ax.tick_params(axis="x", pad=7)
    ax.set_ylim(0, 1.0); ax.set_yticks([0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels([])
    for rv in (0.5, 1.0):
        ax.text(np.deg2rad(45), rv, f"{rv:.1f}", fontsize=FS_TICK - 0.5, color=C["gray_d"], ha="left", va="bottom")
    ax.grid(color="#BFBFBF", lw=0.4, ls="--"); ax.spines["polar"].set_linewidth(0.6)
    _legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=FS_LEG - 0.5, columnspacing=0.8)
    sublabel(ax, "(a) Normalized 4D impairment profile")

    ax = fig.add_subplot(gs[0, 1])
    zc = ["z_weakness", "z_coactivation", "z_spasticity", "z_stiffness"]
    So = S.sort_values(["L_CA", "z_spasticity"], ascending=[True, False]).reset_index(drop=True)
    Z = So[zc].to_numpy(); zl = float(np.ceil(np.nanmax(np.abs(Z))))
    im = ax.imshow(Z, cmap="RdBu_r", norm=Normalize(-zl, zl), aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            ax.text(j, i, f"{Z[i, j]:+.1f}", ha="center", va="center", fontsize=FS_TICK, color="white" if abs(Z[i, j]) > 0.6 * zl else C["k"])
    ax.set_xticks(range(4)); ax.set_xticklabels(["Weak.", "Co-act.", "Spast.", "Stiff."])
    ax.set_yticks(range(len(So))); ax.set_yticklabels([rf"{r.subject} ($L_{{\rm CA}}$ {int(r.L_CA)})" for r in So.itertuples()])
    ax.tick_params(top=False, right=False, length=0); ax.grid(False)
    sublabel(ax, "(b) Continuous stroke z-score profiles vs. healthy")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.05, ticks=np.arange(-zl, zl + 0.1, 2))
    cb.set_label("z-score vs. healthy"); cb.ax.tick_params(labelsize=FS_TICK, direction="in", length=2, width=0.5); cb.outline.set_linewidth(0.6)
    _save(fig, fig_dir, "Fig6_Phenotype_Profiles")


# ---------------------------------------------------------------------------
# Fig 7  Matched 9-variant trial: six outcomes, descriptive comparison (no simulator p-values)
# ---------------------------------------------------------------------------
def plot_fig7_trial_outcomes(res_dir: Path, fig_dir: Path) -> None:
    apply_bspc_print_style()
    runs = pd.read_csv(res_dir / "module3_matched_7variant_runs.csv")
    sub = runs.groupby(["subject", "protocol"]).mean(numeric_only=True)
    metrics = [("TI", "Therapeutic index (TI)", "therapeutic index"),
               ("rom_pct", "Range of motion (%)", "range of motion"),
               ("active_effort", "Active mechanical work (J)", "active mechanical work"),
               ("peak_spast_Nm", r"Peak $\tau_{\rm spast}$ (N·m)", "peak spasticity torque"),
               ("peak_fatigue", r"Peak $M_{\rm F}$", "peak muscle fatigue"),
               ("slacking_pct", "Motor slacking (%)", "motor slacking")]
    cols = [PROTO_COL[p] for p in PROTO_ORDER]
    ticks = [PROTO_CODE[p] for p in PROTO_ORDER]

    fig = plt.figure(figsize=(W_FULL, 5.4))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.56, wspace=0.40)
    for k, (met, ylab, name) in enumerate(metrics):
        ax = fig.add_subplot(gs[k // 3, k % 3])
        wide = sub[met].unstack()
        data = [wide[p].to_numpy() for p in PROTO_ORDER]
        if met == "peak_spast_Nm":
            ax.axhline(0.14, color=C["prop"], ls="--", lw=0.7, zorder=1)
            ax.text(-0.45, 0.145, "ceiling 0.14", fontsize=FS - 1.2, color=C["prop"], va="bottom", style="italic")
        elif met == "peak_fatigue":
            ax.axhline(0.36, color=C["prop"], ls="--", lw=0.7, zorder=1)
            ax.text(-0.45, 0.368, "ceiling 0.36", fontsize=FS - 1.2, color=C["prop"], va="bottom", style="italic")
        _rain_panel(ax, data, cols, ticks, None, ylab, seed=70 + k, ref=False,
                    y0=0.0 if met in ("TI", "slacking_pct") else None, highlight_last=False)
        ax.set_xticklabels(ticks, rotation=32, ha="right", rotation_mode="anchor", fontsize=FS_TICK - 0.5)
        _highlight_last_tick(ax)
        sublabel(ax, f"({'abcdef'[k]}) {name.capitalize()}")
    _save(fig, fig_dir, "Fig7_Closed_Loop_Trial_Outcomes")


# ---------------------------------------------------------------------------
# Fig 9  Speed-pressure maps: rows = archetype, columns = outcome (shared colour scale per column)
# ---------------------------------------------------------------------------
def plot_fig9_parameter_maps(res_dir: Path, fig_dir: Path) -> None:
    apply_bspc_print_style()
    ss = pd.read_csv(res_dir / "module3_sweet_spots.csv")
    arch = sorted(ss["archetype"].unique())
    rows = [a for a in ("Spasticity_Dom", "Stiffness_Dom", "Weakness_Dom") if a in arch][:2]
    outcomes = [("TI", "Therapeutic index (TI)", "viridis", [25, 45, 60], "TI", "white"),
                ("peak_spast_Nm", r"Peak $\tau_{\rm spast}$ (N·m)", "YlOrRd", [0.3, 0.45], r"peak $\tau_{\rm spast}$", C["gray_d"]),
                ("peak_fatigue", r"Peak $M_{\rm F}$", "Blues", [0.40, 0.48, 0.56], r"peak $M_{\rm F}$", C["gray_d"])]

    fig = plt.figure(figsize=(W_FULL, 5.6))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[0.05, 2.0], hspace=0.10, top=0.90)
    cgs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.12)
    gs = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=outer[1], hspace=0.55, wspace=0.12)
    grids = {}
    for a in rows:
        sub = ss[ss["archetype"] == a]
        grids[a] = {}
        for met, *_ in outcomes:
            pv = sub.pivot(index="assist_gain", columns="vel_cap", values=met)
            xr, yr = pv.columns.to_numpy(float), pv.index.to_numpy(float)
            spl = RectBivariateSpline(yr, xr, pv.values, kx=3, ky=3)
            xf, yf = np.linspace(xr.min(), xr.max(), 200), np.linspace(yr.min(), yr.max(), 200)
            grids[a][met] = (xr, yr, pv.values, xf, yf, spl(yf, xf))
    ax_ref = None
    for j, (met, clab, cmap, lines, short, lcol) in enumerate(outcomes):
        vmin = min(float(np.min(grids[a][met][2])) for a in rows); vmax = max(float(np.max(grids[a][met][2])) for a in rows)
        levels = np.linspace(vmin, vmax, 15)
        cf = None
        for i, a in enumerate(rows):
            ax = fig.add_subplot(gs[i, j], sharex=ax_ref, sharey=ax_ref); ax_ref = ax_ref or ax
            xr, yr, raw, xf, yf, Zf = grids[a][met]
            X, Y = np.meshgrid(xf, yf)
            cf = ax.contourf(X, Y, np.clip(Zf, vmin, vmax), levels=levels, cmap=cmap)
            cs = ax.contour(X, Y, Zf, levels=[v for v in lines if vmin < v < vmax], colors=lcol, linewidths=0.5)
            ax.clabel(cs, fmt="%.0f" if met == "TI" else "%.2f", fontsize=FS_TICK - 0.5, inline=True)
            Zs = grids[a]["peak_spast_Nm"][5]
            if Zs.min() < 0.14 < Zs.max():
                ax.contour(X, Y, Zs, levels=[0.14], colors=[C["prop"] if met != "peak_spast_Nm" else C["k"]], linewidths=1.1, linestyles="--")
            ti_raw = grids[a]["TI"][2]
            bi, bj = np.unravel_index(int(np.argmax(ti_raw)), ti_raw.shape)
            ax.scatter([xr[bj]], [yr[bi]], marker="*", s=90, facecolor=C["prop"], edgecolor="white", linewidth=0.6, zorder=8)
            ax.grid(False)
            ax.set_xlabel("Speed ceiling (deg/s)")
            if j == 0:
                ax.set_ylabel("Assist pressure (kPa)")
            else:
                plt.setp(ax.get_yticklabels(), visible=False)
            subj = ss.loc[ss["archetype"] == a, "subject"].iloc[0]
            sublabel(ax, f"({'abcdef'[i * 3 + j]}) {subj}, {short}")
        cax = fig.add_subplot(cgs[0, j])
        cb = fig.colorbar(cf, cax=cax, orientation="horizontal")
        cb.ax.xaxis.set_ticks_position("top"); cb.ax.xaxis.set_label_position("top")
        cb.set_label(clab, labelpad=3); cb.ax.tick_params(direction="in", length=2, width=0.5, labelsize=FS_TICK - 0.5)
        cb.locator = matplotlib.ticker.MaxNLocator(5); cb.update_ticks(); cb.outline.set_linewidth(0.6)
    handles = [Line2D([0], [0], marker="*", ls="none", markerfacecolor=C["prop"], markeredgecolor="white", ms=8, label="TI optimum"),
               Line2D([0], [0], color=C["prop"], ls="--", lw=1.1, label=r"$\tau_{\rm spast}$ = 0.14 N·m boundary (black in b, e)")]
    _fig_legend(fig, 0.955, handles, ncol=2)
    _save(fig, fig_dir, "Fig9_Speed_Pressure_Parameter_Maps")


# ---------------------------------------------------------------------------
# Fig 10  Robustness: row 1 = plant-model mismatch, row 2 = slacking recovery
# ---------------------------------------------------------------------------
def plot_fig10_robustness(res_dir: Path, fig_dir: Path) -> None:
    apply_bspc_print_style()
    mis = pd.read_csv(res_dir / "module3_plant_mismatch_runs.csv")
    mis_sum = pd.read_csv(res_dir / "module3_plant_mismatch_summary.csv")
    cyc = pd.read_csv(res_dir / "module3_slacking_recovery_cycles.csv")
    ssum = pd.read_csv(res_dir / "module3_slacking_recovery_summary.csv")

    fig = plt.figure(figsize=(W_FULL, 5.65))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.50, wspace=0.36, top=0.885)
    regs = ["Nominal_0pct", "Param_15pct", "Param_25pct", "Param_35pct", "Structural_20pct_NL"]
    reg_lbl = ["Nom.", "±15%", "±25%", "±35%", "Struct."]
    protos = [
        ("P4_FS_AAN_Twin", "-"),
        ("Abl2_MatchedSpeed", "--"),
        ("Abl2_wo_4D_TwinCalib", "-."),
        ("P3_Standard_AAN", "-."),
        ("P3_SafeSpeed_AAN", ":"),
        ("P2_Fixed_EMG", ":"),
        ("P1_CPM", ":"),
    ]
    sub = mis.groupby(["regime", "subject", "protocol"], as_index=False).mean(numeric_only=True)
    xr = np.arange(len(regs), dtype=float)
    for j, (met, ylab, name) in enumerate([("TI", "Therapeutic index (TI)", "TI"),
                                           ("peak_spast_Nm", r"Peak $\tau_{\rm spast}$ (N·m)", r"peak $\tau_{\rm spast}$"),
                                           ("peak_fatigue", r"Peak $M_{\rm F}$", r"peak $M_{\rm F}$")]):
        ax = fig.add_subplot(gs[0, j])
        for p, ls in protos:
            m_, q1, q3 = [], [], []
            for rg in regs:
                v = sub[(sub["regime"] == rg) & (sub["protocol"] == p)][met].to_numpy()
                m_.append(v.mean()); q1.append(np.percentile(v, 25)); q3.append(np.percentile(v, 75))
            ax.fill_between(xr, q1, q3, color=PROTO_COL[p], alpha=0.12, lw=0)
            ax.plot(xr, m_, color=PROTO_COL[p], ls=ls, lw=1.35 if p == "P4_FS_AAN_Twin" else 0.95,
                    marker="o" if p == "P4_FS_AAN_Twin" else PROTO_MARK[p], ms=3.5, markerfacecolor=PROTO_COL[p],
                    markeredgecolor=C["k"], markeredgewidth=0.4, label=PROTO_NAME[p])
        if met == "TI":
            sel = mis_sum["regime"] == "Structural_20pct_NL"
            p4 = float(mis_sum[sel & (mis_sum["protocol"] == "P4_FS_AAN_Twin")]["TI_mean"].iloc[0])
            a2 = mis_sum[sel & (mis_sum["protocol"] == "Abl2_wo_4D_TwinCalib")].iloc[0]
            a2_ti = float(a2["TI_mean"])
            n_bet = int(a2["n_profiles_P4_better"])
            ax.annotate("", xy=(4.22, p4), xytext=(4.22, a2_ti),
                        arrowprops=dict(arrowstyle="<|-|>", color=C["k"], lw=0.6, mutation_scale=6, shrinkA=0, shrinkB=0))
            ax.text(4.28, 55.5, f"{p4 - a2_ti:+.1f}\n({n_bet}/{mis.subject.nunique()})",
                    ha="left", va="center", fontsize=FS - 0.8)
            ax.set_xlim(-0.3, 5.45)
        else:
            ax.set_xlim(-0.3, 4.3)
        if met == "peak_spast_Nm":
            ax.axhline(0.14, color=C["prop"], ls="--", lw=0.65, zorder=1)
        elif met == "peak_fatigue":
            ax.axhline(0.36, color=C["prop"], ls="--", lw=0.65, zorder=1)
        ax.set_xticks(xr); ax.set_xticklabels(reg_lbl)
        ax.set_xlabel("Plant–model mismatch"); ax.set_ylabel(ylab)
        sublabel(ax, f"({'abc'[j]}) {name[0].upper() + name[1:]} under mismatch")
        if j == 0:
            h, l = ax.get_legend_handles_labels()
    _fig_legend(fig, 0.885, h, l, ncol=4)

    sc = cyc.groupby(["subject", "protocol", "cycle"], as_index=False)[["slacking_pct", "pressure_kPa", "active_effort"]].mean()
    for j, (met, ylab, name) in enumerate([("slacking_pct", "Motor slacking (%)", "Motor slacking"),
                                           ("pressure_kPa", "Assist pressure (kPa)", "Assist pressure"),
                                           ("active_effort", r"Voluntary drive $u_{\rm vol}$ (0–1)", "Voluntary drive")]):
        ax = fig.add_subplot(gs[1, j])
        ax.axvspan(4, 14, color=C["green_l"], lw=0, zorder=0, label="Steady state (cycles 4–14)")
        for p, lab, col, ls in [("Abl4_wo_SlackingAdapt", "w/o load-share adaptation", C["gray_d"], "--"), ("P4_FS_AAN_Twin", "MyoManus FS-AAN", C["prop"], "-")]:
            d = sc[sc["protocol"] == p]
            if met == "slacking_pct":   # individual courses reveal the two slow responders
                for _, g in d.groupby("subject"):
                    g = g.sort_values("cycle")
                    ax.plot(g["cycle"], g[met], color=col, lw=0.4, alpha=0.35, zorder=2)
            else:
                q = d.groupby("cycle")[met]
                ax.fill_between(q.mean().index, q.quantile(0.25), q.quantile(0.75), color=col, alpha=0.15, lw=0, zorder=2)
            mean = d.groupby("cycle")[met].mean()
            ax.plot(mean.index, mean.values, color=col, ls=ls, lw=1.3, marker="o", ms=2.8, markeredgecolor="white",
                    markeredgewidth=0.3, label=f"{lab}, mean", zorder=4)
        ax.set_xlim(0.7, 14.3); ax.set_xticks([1, 4, 7, 10, 14])
        ax.set_xlabel("Rehabilitation cycle"); ax.set_ylabel(ylab)
        if met == "slacking_pct":
            ax.set_ylim(-5, 128); ax.set_yticks(np.arange(0, 101, 25))
            p4s = ssum[ssum["protocol"] == "P4_FS_AAN_Twin"].iloc[0]; a4s = ssum[ssum["protocol"] == "Abl4_wo_SlackingAdapt"].iloc[0]
            n_less = int(a4s["n_profiles_P4_less_slacking"])
            ax.text(0.97, 0.97, f"{p4s['ss_slacking_pct']:.1f}% vs. {a4s['ss_slacking_pct']:.1f}% ({n_less}/{cyc.subject.nunique()})",
                    transform=ax.transAxes, ha="right", va="top", fontsize=FS - 0.6)
            _legend(ax, loc="center right", fontsize=FS_LEG - 0.6, borderpad=0.25)
        elif met == "pressure_kPa":
            ax.annotate("micro-rest\ncycles", xy=(8.0, 11.5), xytext=(10.2, 46.0),
                        ha="center", va="center", fontsize=FS - 1.2, style="italic", color=C["gray_d"],
                        arrowprops=dict(arrowstyle="-|>", color=C["gray_d"], lw=0.55, mutation_scale=5.5, shrinkA=1, shrinkB=2))
        sublabel(ax, f"({'def'[j]}) {name}, slacking recovery")
    _save(fig, fig_dir, "Fig10_Robustness")


# ---------------------------------------------------------------------------
# Supplementary single-column figures (90 mm)
# ---------------------------------------------------------------------------
W_SINGLE = 3.6
SINGLE_MM = 89.0


def plot_figS1_tradeoff(res_dir: Path, fig_dir: Path) -> None:
    apply_bspc_print_style()
    s = pd.read_csv(res_dir / "module2_loro_summary.csv").set_index("model")
    fig, ax = plt.subplots(figsize=(W_SINGLE, 2.9))
    offs = {"Pure_Physics_ODE": (-2, 9, "center"), "Ridge_EMG": (0, -10, "center"), "Causal_LSTM": (0, 9, "center"),
            "Causal_Transformer": (-2, -10, "center"), "Causal_GRU": (8, 0, "left"), "Causal_TCN": (8, -9, "left"),
            MYOMANUS_KEY: (7, 7, "left")}
    for m in MODEL_ORDER:
        r = s.loc[m]; hyb = m == MYOMANUS_KEY
        ax.scatter(r["overall_rmse_deg"], r["vel_r"], s=80 if hyb else 30, marker="*" if hyb else "o",
                   facecolor=MODEL_COL[m], edgecolor=C["k"], linewidth=0.5, zorder=5)
        dx, dy, ha = offs[m]
        ax.annotate(MODEL_NAME[m], (r["overall_rmse_deg"], r["vel_r"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=FS - 0.3, color=C["prop"] if hyb else C["k"], fontweight="bold" if hyb else "normal")
    ax.margins(x=0.24, y=0.22)
    ax.set_xlabel("Held-out RMSE (deg, causal IIR)"); ax.set_ylabel(r"Velocity correlation $r$")
    _save(fig, fig_dir, "FigS1_Accuracy_Velocity_Tradeoff", width_mm=SINGLE_MM)


def plot_figS2_safety_plane(res_dir: Path, fig_dir: Path) -> None:
    apply_bspc_print_style()
    summ = pd.read_csv(res_dir / "module3_matched_7variant_summary.csv").set_index("protocol")
    fig, ax = plt.subplots(figsize=(W_SINGLE, 3.05))
    ax.add_patch(mpatches.Rectangle((0, 0), 0.14, 0.36, facecolor=C["green_l"], edgecolor=C["green_d"], lw=0.7, ls="--", zorder=1))
    ax.text(0.07, 0.02, "safe\nzone", fontsize=FS - 0.8, style="italic", color=C["green_d"], ha="center", va="bottom")
    lab_off = {
        "P1_CPM": (0, 9, "center"),
        "P2_Fixed_EMG": (0, 9, "center"),
        "P3_Standard_AAN": (7, 1, "left"),
        "P3_SafeSpeed_AAN": (7, -2, "left"),
        "Abl3_wo_MicroRest": (7, 2, "left"),
        "Abl1_wo_TraitDecouple": (7, 2, "left"),
        "Abl2_wo_4D_TwinCalib": (7, -5, "left"),
        "Abl2_MatchedSpeed": (54, 6, "left"),
        "P4_FS_AAN_Twin": (20, -24, "left"),
    }
    for p in PROTO_ORDER:
        r = summ.loc[p]; p4 = p == "P4_FS_AAN_Twin"
        ax.scatter(r["peak_spast_Nm"], r["peak_fatigue"], s=90 if p4 else 28, marker=PROTO_MARK[p], facecolor=PROTO_COL[p],
                   edgecolor=C["k"], linewidth=0.5, zorder=5)
        dx, dy, ha = lab_off[p]
        lab = f"{PROTO_NAME[p]} (TI={r['TI_mean']:.1f})" if p in ("P4_FS_AAN_Twin", "Abl2_MatchedSpeed") else PROTO_NAME[p]
        arrow = dict(arrowstyle="-", color=C["prop"] if p4 else C["cyan"], lw=0.55, shrinkB=4) if p in ("P4_FS_AAN_Twin", "Abl2_MatchedSpeed") else None
        ax.annotate(lab, (r["peak_spast_Nm"], r["peak_fatigue"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=FS - 0.5, color=C["prop"] if p4 else C["k"], fontweight="bold" if p4 else "normal", arrowprops=arrow)
    ax.set_xlim(-0.03, max(1.02, summ.peak_spast_Nm.max() * 1.1)); ax.set_ylim(0, max(0.86, summ.peak_fatigue.max() * 1.1))
    ax.set_xlabel(r"Peak $\tau_{\rm spast}$ (N·m)"); ax.set_ylabel(r"Peak $M_{\rm F}$")
    _save(fig, fig_dir, "FigS2_Spasticity_Fatigue_Safety_Plane", width_mm=SINGLE_MM)


def plot_figS3_weight_sensitivity(res_dir: Path, fig_dir: Path) -> None:
    apply_bspc_print_style()
    sens = pd.read_csv(res_dir / "module3_ti_weight_sensitivity.csv")
    meta = json.loads((res_dir / "module3_ti_weight_sensitivity_summary.json").read_text(encoding="utf-8"))
    mg = sens["margin_vs_runner_up"].to_numpy()
    n = int(meta.get("n_draws", len(mg))); n_win = int(round(meta["P4_rank1_win_rate_pct"] / 100 * n))
    pct = int(round(100 * float(meta.get("perturb_pct", 0.3))))
    tpct = int(round(100 * float(meta.get("thresh_perturb_pct", 0.2))))
    fig, ax = plt.subplots(figsize=(W_SINGLE, 2.95))
    span = float(np.ptp(mg))
    if span < 1.0:
        pad = max(0.01, 0.18 * span)
        lo_b = float(min(mg.min(), 0.0) - pad)
        hi_b = float(max(mg.max(), 0.0) + pad)
        bw = max(0.004, float(np.round((hi_b - lo_b) / 14.0, 4)))
        bins = np.arange(lo_b, hi_b + bw * 0.5, bw)
        if len(bins) < 6:
            bins = np.linspace(lo_b, hi_b, 12)
            bw = float(bins[1] - bins[0])
    else:
        bw = 0.75
        lo_b = float(np.floor(mg.min())) - 0.5
        hi_b = max(2.5, float(np.ceil(mg.max())) + 0.5)
        bins = np.arange(lo_b, hi_b + 0.51, bw)
    cnt, _, _ = ax.hist(mg, bins=bins, color=C["prop_l"], edgecolor=C["prop"], lw=0.5, zorder=3, label=f"Joint draws (n = {n})")
    xg = np.linspace(bins[0], bins[-1], 300)
    if len(mg) > 1 and span > 1e-12:
        ax.plot(xg, gaussian_kde(mg, bw_method=0.4)(xg) * len(mg) * bw, color=C["blue"], lw=1.2, zorder=4, label="Kernel density")
    ax.axvline(0.0, color=C["green_d"], ls="-", lw=0.9, zorder=5, label=r"Parity ($\Delta$TI = 0)")
    mean_fmt = f"{mg.mean():+.2f}" if abs(mg.mean()) < 1.0 else f"{mg.mean():+.1f}"
    ax.axvline(mg.mean(), color=C["k"], ls="--", lw=0.8, zorder=5, label=f"Mean ({mean_fmt})")
    note_line = "Margin is FS-AAN minus best other"
    ax.text(0.04, 0.96,
            f"FS-AAN ranked #1: {n_win}/{n} ({meta['P4_rank1_win_rate_pct']:.1f}%)\n"
            f"Mean margin: {mean_fmt} TI\n{note_line}",
            transform=ax.transAxes, ha="left", va="top", fontsize=FS - 0.8, linespacing=1.25,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.84, pad=1.5), zorder=6)
    ax.set_xlim(bins[0] - 0.08 * (bins[-1] - bins[0]), bins[-1] + 0.08 * (bins[-1] - bins[0]))
    ax.set_ylim(0, max(cnt.max(), 1) * 1.48)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel(rf"TI margin: FS-AAN $-$ best ($\pm${pct}% wt, $\pm${tpct}% thr)"); ax.set_ylabel("Number of draws")
    _legend(ax, loc="upper right", fontsize=FS_LEG - 1.0)
    _save(fig, fig_dir, "FigS3_TI_Weight_Sensitivity", width_mm=SINGLE_MM)


def plot_figS4_loto_task_shift(res_dir: Path, fig_dir: Path) -> None:
    apply_bspc_print_style()
    df = pd.read_csv(res_dir / "module2_loto_ood_per_seed.csv")
    df = df[df["model"].isin(["Causal_TCN", MYOMANUS_KEY])].copy()
    subj_mean = df.groupby(["model", "held_task", "subject"], as_index=False)[["rmse_deg", "cov90_pct"]].mean()
    tasks = sorted(subj_mean['held_task'].unique())
    task_codes = {1: "BA", 2: "BC", 3: "HH", 4: "HM", 5: "PS", 6: "SC"}
    x = np.arange(len(tasks))
    w = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_FULL, 2.85), gridspec_kw={"wspace": 0.25})
    for m, offset, col, lab in (
        ("Causal_TCN", -w / 2, C["blue"], "Causal TCN"),
        (MYOMANUS_KEY, w / 2, C["prop"], "MyoManus"),
    ):
        sub = subj_mean[subj_mean["model"] == m]
        rmse_m = [sub[sub["held_task"] == t]["rmse_deg"].mean() for t in tasks]
        rmse_s = [sub[sub["held_task"] == t]["rmse_deg"].std(ddof=1) for t in tasks]
        cov_m = [sub[sub["held_task"] == t]["cov90_pct"].mean() for t in tasks]
        cov_s = [sub[sub["held_task"] == t]["cov90_pct"].std(ddof=1) for t in tasks]
        ax1.bar(x + offset, rmse_m, width=w, color=col, edgecolor=C["k"], lw=0.5, alpha=0.88, yerr=rmse_s,
                error_kw={"lw": 0.65, "ecolor": C["k"], "capsize": 2.0}, label=lab, zorder=3)
        ax2.bar(x + offset, cov_m, width=w, color=col, edgecolor=C["k"], lw=0.5, alpha=0.88, yerr=cov_s,
                error_kw={"lw": 0.65, "ecolor": C["k"], "capsize": 2.0}, label=lab, zorder=3)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Task {t}\n({task_codes[int(t)]})" for t in tasks])
    ax1.set_ylabel("Unseen-task LOTO RMSE (deg)")
    ax1.set_ylim(bottom=0)
    ax1.margins(y=0.25)
    _legend(ax1, loc="upper left", fontsize=FS_LEG - 0.5)
    sublabel(ax1, f"(a) Per-task LOTO RMSE (N = {df.subject.nunique()} stroke)")

    ax2.axhline(90.0, color=C["green_d"], ls="--", lw=0.9, zorder=4, label="90% target")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Task {t}\n({task_codes[int(t)]})" for t in tasks])
    ax2.set_ylabel("Empirical 90% PI coverage (%)")
    ax2.set_ylim(0, 118)
    _legend(ax2, loc="lower left", fontsize=FS_LEG - 0.5)
    sublabel(ax2, "(b) Split-conformal PI coverage by held-out task")
    _save(fig, fig_dir, "FigS4_LOTO_Task_Shift", width_mm=PRINT_WIDTH_IN * 25.4)


def plot_figS5_single_factor_decomp(res_dir: Path, fig_dir: Path) -> None:
    apply_bspc_print_style()
    df = pd.read_csv(res_dir / "module3_single_factor_decomp_runs.csv")
    subj = df.groupby(["protocol", "subject"], as_index=False)[["TI", "sparc"]].mean()

    proto_order = ["Abl2_wo_4D_TwinCalib", "Abl2_MatchedSpeed", "Abl2_OnlyPopPff", "Abl2_OnlyPopVth", "P4_FS_AAN_Twin"]
    proto_lbl = ["w/o 4D\ncalib.", "Fixed\nPff/vctrl", r"Pop. $P_{\rm ff}$" + "\n(62 kPa)", r"Pop. $v_{\rm ctrl}$" + "\n(28°/s)", "MyoManus\nFS-AAN"]
    proto_col = [C["blue"], C["cyan"], C["purple"], C["orange"], C["prop"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_FULL, 2.95), gridspec_kw={"wspace": 0.27})
    x = np.arange(len(proto_order))
    means = [subj[subj["protocol"] == p]["TI"].mean() for p in proto_order]
    sds = [subj[subj["protocol"] == p]["TI"].std(ddof=1) for p in proto_order]
    ax1.bar(x, means, width=0.56, color=proto_col, edgecolor=C["k"], lw=0.55, alpha=0.86, yerr=sds,
            error_kw={"lw": 0.65, "ecolor": C["k"], "capsize": 2.2}, zorder=3)
    rng = np.random.default_rng(42)
    for xi, p in enumerate(proto_order):
        vals = subj[subj["protocol"] == p]["TI"].to_numpy()
        ax1.scatter(xi + rng.uniform(-0.14, 0.14, size=len(vals)), vals, s=11, color=C["k"], alpha=0.55, zorder=4)
        ax1.text(xi, means[xi] + sds[xi] + 1.4, f"{means[xi]:.2f}", ha="center", va="bottom",
                 fontsize=FS - 0.6, fontweight="bold" if p == "P4_FS_AAN_Twin" else "normal",
                 color=C["prop"] if p == "P4_FS_AAN_Twin" else C["k"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(proto_lbl, fontsize=FS_TICK - 0.3)
    ax1.set_ylabel("Therapeutic Index (TI)")
    ax1.set_ylim(0, max(means) + max(sds) + 10)
    sublabel(ax1, "(a) Single-factor calibration effect on TI")

    subjects = sorted(subj["subject"].unique())
    xs = np.arange(len(subjects))
    for p, col, mk, lab in (
        ("P4_FS_AAN_Twin", C["prop"], "o", "MyoManus FS-AAN"),
        ("Abl2_MatchedSpeed", C["cyan"], "s", "Fixed Pff/vctrl"),
        ("Abl2_OnlyPopPff", C["purple"], "^", r"Pop. $P_{\rm ff}$ = 62 kPa"),
    ):
        s_map = subj[subj["protocol"] == p].set_index("subject")["sparc"]
        yv = [float(s_map.loc[s]) for s in subjects]
        ax2.plot(xs, yv, marker=mk, ms=4.2, lw=1.25 if p == "P4_FS_AAN_Twin" else 0.95, color=col,
                 markeredgecolor=C["k"], markeredgewidth=0.35, label=lab, zorder=5 if p == "P4_FS_AAN_Twin" else 4)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(subjects, rotation=35, ha="right", fontsize=FS_TICK - 0.4)
    ax2.set_ylabel("SPARC smoothness (less negative = smoother)")
    ax2.margins(y=0.22)
    _legend(ax2, loc="lower right", fontsize=FS_LEG - 0.6)
    sublabel(ax2, "(b) Velocity smoothness by profile")
    _save(fig, fig_dir, "FigS5_Single_Factor_Decomp", width_mm=PRINT_WIDTH_IN * 25.4)


def _check_fingerprints(*tables):
    tokens = set()
    for table in tables:
        if "run_fingerprint" not in table or table["run_fingerprint"].isna().any():
            raise ValueError("Rebuild revision results before plotting")
        tokens.update(table["run_fingerprint"])
    if len(tokens) != 1:
        raise ValueError("Results from incompatible decoder runs")


def plot_figS6_decoder_and_dose(res_dir: Path, fig_dir: Path) -> None:
    dil_p = res_dir / "module3_decoder_in_loop_runs.csv"
    dose_p = res_dir / "module3_dose_matched_runs.csv"
    apply_bspc_print_style()
    def read_runs(path, metrics):
        runs = pd.read_csv(path)
        keys = ["subject", "condition", "seed"]
        if (runs.empty or runs.duplicated(keys).any() or runs[keys].isna().any().any()
                or not np.isfinite(runs[metrics].to_numpy(dtype=float)).all()):
            raise ValueError(f"Invalid paired stage3 runs in {path}")
        return runs

    dil_raw = read_runs(dil_p, ["TI", "peak_spast_Nm", "peak_fatigue", "decoder_updates"])
    dose_raw = read_runs(dose_p, ["n_active_cycles", "n_rest_cycles", "total_cycles", "session_duration_s",
                                  "peak_fatigue", "work_per_active_cycle_j", "active_effort"])
    _check_fingerprints(dil_raw, dose_raw)
    if not dil_raw.decoder_updates.eq(14 * 6.5 * 25).all():
        raise ValueError("Expected 25 Hz decoder updates throughout each fixed-time session")
    if set(zip(dil_raw.subject, dil_raw.seed)) != set(zip(dose_raw.subject, dose_raw.seed)):
        raise ValueError("Unpaired stage3 runs")
    fixed = dose_raw["condition"] == "P4_FS_AAN_FixedTime_14Tot"
    if (not dose_raw.loc[fixed, "total_cycles"].eq(14).all()
            or not dose_raw.loc[~fixed, "n_active_cycles"].eq(14).all()
            or not (dose_raw.n_active_cycles + dose_raw.n_rest_cycles).eq(dose_raw.total_cycles).all()
            or not np.allclose(dose_raw.session_duration_s, 6.5 * dose_raw.total_cycles)
            or not np.allclose(dose_raw.work_per_active_cycle_j * dose_raw.n_active_cycles, dose_raw.active_effort)):
        raise ValueError("Invalid dose accounting in stage3 runs")

    def paired(runs, order):
        expected = {key for key, _, _ in order}
        groups = runs.groupby(["subject", "seed"])["condition"].agg(set)
        if any(group != expected for group in groups) or runs.subject.nunique() < 2:
            raise ValueError("Fig S6 requires complete paired conditions and at least two profiles for SD")
        return runs.groupby(["subject", "condition"], as_index=False).mean(numeric_only=True)

    fig, axes = plt.subplots(2, 2, figsize=(W_FULL, 5.2), gridspec_kw={"hspace": 0.56, "wspace": 0.30})
    dil_order = [
        ("Ideal_Feedback", "Ideal\n25 Hz", C["blue"]),
        ("Decoder_InLoop_LORO", "Hold-out\nreplay", C["cyan"]),
        ("Decoder_InLoop_LORO_PIGuard", "Hold-out\n+ PI guard", C["prop"]),
        ("Decoder_InLoop_LOTO_OOD", "LOTO OOD\nreplay", C["orange"]),
        ("Decoder_InLoop_LOTO_OOD_PIGuard", "LOTO OOD\n+ PI guard", C["purple"]),
    ]
    dil = paired(dil_raw, dil_order)
    xd = np.arange(len(dil_order))
    ti_m = [dil[dil["condition"] == c]["TI"].mean() for c, _, _ in dil_order]
    ti_s = [dil[dil["condition"] == c]["TI"].std(ddof=1) for c, _, _ in dil_order]
    ax = axes[0, 0]
    ax.bar(xd, ti_m, width=0.56, color=[col for _, _, col in dil_order], edgecolor=C["k"], lw=0.55, alpha=0.86,
           yerr=ti_s, error_kw={"lw": 0.65, "ecolor": C["k"], "capsize": 2.2}, zorder=3)
    for i, m_v in enumerate(ti_m):
        ax.text(i, m_v + ti_s[i] + 1.2, f"{m_v:.1f}", ha="center", va="bottom", fontsize=FS - 0.6)
    ax.set_xticks(xd); ax.set_xticklabels([l for _, l, _ in dil_order], fontsize=FS_TICK - 0.4)
    ax.set_ylim(0, max(ti_m) + max(ti_s) + 12); ax.set_ylabel("Therapeutic Index (TI)")
    sublabel(ax, "(a) Decoder error replay at 25 Hz, TI")

    ax = axes[0, 1]
    sp_m = [dil[dil["condition"] == c]["peak_spast_Nm"].mean() for c, _, _ in dil_order]
    mf_m = [dil[dil["condition"] == c]["peak_fatigue"].mean() for c, _, _ in dil_order]
    w = 0.35
    ax.bar(xd - w / 2, sp_m, width=w, color=C["orange"], edgecolor=C["k"], lw=0.5, alpha=0.88, label=r"Peak $\tau_{\rm spast}$ (N·m)", zorder=3)
    ax.bar(xd + w / 2, mf_m, width=w, color=C["blue"], edgecolor=C["k"], lw=0.5, alpha=0.88, label=r"Peak $M_{\rm F}$", zorder=3)
    ax.axhline(0.14, color=C["orange"], ls="--", lw=0.75, label="0.14 N·m target")
    ax.axhline(0.36, color=C["blue"], ls=":", lw=0.85, label="0.36 target")
    ax.set_xticks(xd); ax.set_xticklabels([l for _, l, _ in dil_order], fontsize=FS_TICK - 0.4)
    ax.set_ylim(0, max(0.36, max(sp_m), max(mf_m)) * 1.42); ax.set_ylabel("Profile mean of session peaks")
    _legend(ax, loc="upper left", ncol=2, fontsize=FS_LEG - 1.0)
    sublabel(ax, "(b) Error replay, reflex and fatigue")

    dose_order = [
        ("Abl3_wo_MicroRest_14Act", "w/o Rest\n(14 act.)", C["purple"]),
        ("P4_FS_AAN_FixedTime_14Tot", "FS-AAN\n(14 total)", C["cyan"]),
        ("P4_FS_AAN_DoseMatched_14Act", "FS-AAN\n(14 act.)", C["prop"]),
        ("Abl2_MatchedSpeed_DoseMatched_14Act", "Fixed Pff/vctrl\n(14 act.)", C["green"]),
    ]
    dose = paired(dose_raw, dose_order)
    xs = np.arange(len(dose_order))
    ax = axes[1, 0]
    mf_dm = [dose[dose["condition"] == c]["peak_fatigue"].mean() for c, _, _ in dose_order]
    mf_ds = [dose[dose["condition"] == c]["peak_fatigue"].std(ddof=1) for c, _, _ in dose_order]
    ax.bar(xs, mf_dm, width=0.54, color=[col for _, _, col in dose_order], edgecolor=C["k"], lw=0.55, alpha=0.86,
           yerr=mf_ds, error_kw={"lw": 0.65, "ecolor": C["k"], "capsize": 2.2}, zorder=3)
    ax.axhline(0.36, color=C["prop"], ls="--", lw=0.8, label="0.36 target")
    for i, v in enumerate(mf_dm):
        ax.text(i, v + mf_ds[i] + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=FS - 0.6)
    ax.set_xticks(xs); ax.set_xticklabels([l for _, l, _ in dose_order], fontsize=FS_TICK - 0.3)
    ax.set_ylim(0, max(0.36, max(mf_dm) + max(mf_ds)) + 0.14); ax.set_ylabel(r"Peak fatigue $M_{\rm F}$")
    _legend(ax, loc="upper right", fontsize=FS_LEG - 0.8)
    sublabel(ax, "(c) Fixed time and matched dose, peak fatigue")

    ax = axes[1, 1]
    wk_m = [dose[dose["condition"] == c]["work_per_active_cycle_j"].mean() for c, _, _ in dose_order]
    wk_s = [dose[dose["condition"] == c]["work_per_active_cycle_j"].std(ddof=1) for c, _, _ in dose_order]
    ax.bar(xs, wk_m, width=0.54, color=[col for _, _, col in dose_order], edgecolor=C["k"], lw=0.55, alpha=0.86,
           yerr=wk_s, error_kw={"lw": 0.65, "ecolor": C["k"], "capsize": 2.2}, zorder=3)
    for i, v in enumerate(wk_m):
        ax.text(i, v + wk_s[i] + 0.03 * max(wk_m), f"{v:.2f}", ha="center", va="bottom", fontsize=FS - 0.6)
    ax.set_xticks(xs); ax.set_xticklabels([l for _, l, _ in dose_order], fontsize=FS_TICK - 0.3)
    ax.set_ylim(0, (max(wk_m) + max(wk_s)) * 1.35 + 0.01); ax.set_ylabel("Work per active cycle (J)")
    sublabel(ax, "(d) Fixed time and matched dose, work per cycle")
    _save(fig, fig_dir, "FigS6_Decoder_InLoop_and_DoseMatched", width_mm=PRINT_WIDTH_IN * 25.4)


# >>> FIG12 NEW
# ---------------------------------------------------------------------------
# Shared drawing kit for the two schematic figures (Fig 1 problem set-up, Fig 2 architecture)
# ---------------------------------------------------------------------------
SCH = {
    "ink": "#222222", "sub": "#595959", "line": "#8F8F8F", "card": "#F4F4F4", "row": "#F7F7F7", "row_e": "#C9C9C9",
    "tag": "#5B5B5B", "shape": "#F2E5D7", "shape_e": "#D9C2AA", "slab": "#ECE1DF", "slab_e": "#A3908D",
    "flx": "#E8CFCB", "ext": "#C99C96", "emg": "#E4E4E4", "joint": "#EDE3C8", "joint_e": "#A89466",
    "accent": "#9E4540", "accent_l": "#F4E9E7", "blue": "#4D6B8A", "green": "#4E6B3D", "green_l": "#EBF0E7",
    "band": "#D7DEE6",
}
EMG_CODES = ["DELPOS", "DELML", "DELANT", "TRICP", "BICEP", "FLXCRR", "FLXDIGS", "EXTCRR", "EXTDIGC",
             "ABDPOL", "FDORS", "ADDMIG"]          # channel order of the Figshare loader (EMG_NAMES)


class _Kit:
    """Unit-coordinate drawing helpers on a full-figure axes (x 0-100, square units)."""

    FT, FT_T, FT_TAG = 7.1, 7.8, 7.9

    def __init__(self, fig, ax, x_lim, y_lim):
        import matplotlib.patheffects as pe
        self.fig, self.ax, self.xl, self.yl = fig, ax, x_lim, y_lim
        self.halo = [pe.withStroke(linewidth=2.2, foreground="white")]
        self.pe = pe

    # ---- primitives ----
    def box(self, x, y, w, h, ec="none", fc="white", lw=0.6, ls="-", z=2, rad=0.3, alpha=1.0):
        self.ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rad}",
                                                  facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
                                                  alpha=alpha, zorder=z))

    def text(self, x, y, s, size=None, col=None, ha="center", va="center", weight="normal", style="normal",
             rot=0, z=7, halo=False, lsp=1.15):
        self.ax.text(x, y, s, fontsize=size or self.FT, color=col or SCH["ink"], ha=ha, va=va, fontweight=weight,
                     style=style, rotation=rot, zorder=z, linespacing=lsp,
                     path_effects=self.halo if halo else None)

    def arrow(self, p0, p1, col=None, ls="-", lw=0.8, z=6):
        self.ax.add_patch(mpatches.FancyArrowPatch(p0, p1, arrowstyle="-|>,head_length=3.4,head_width=1.9",
                                                   color=col or SCH["ink"], linewidth=lw, linestyle=ls,
                                                   shrinkA=0, shrinkB=0, zorder=z))

    def line(self, xs, ys, col=None, ls="-", lw=0.8, z=6):
        self.ax.plot(xs, ys, color=col or SCH["ink"], ls=ls, lw=lw, zorder=z, solid_joinstyle="miter",
                     solid_capstyle="butt")

    def path(self, xs, ys, col=None, ls="-", lw=0.8):
        self.line(xs[:-1], ys[:-1], col, ls, lw)
        self.arrow((xs[-2], ys[-2]), (xs[-1], ys[-1]), col, ls, lw)

    # ---- composite elements ----
    def row_panel(self, x, y, w, h, tag):
        """Light row panel with a neutral dark tag in its top-right corner (reference 'scenario' style)."""
        self.box(x, y, w, h, ec=SCH["row_e"], fc=SCH["row"], lw=0.5, z=1, rad=0.4)
        x_right = x + w - 2.5
        t = self.ax.text(x_right - 1.0, y + h - 1.9, tag, fontsize=self.FT_TAG, color="white", ha="right",
                         va="center", fontweight="bold", zorder=4)
        r = self.fig.canvas.get_renderer()
        bb = t.get_window_extent(renderer=r).transformed(self.ax.transData.inverted())
        self.box(bb.x0 - 1.0, y + h - 3.3, (x_right - bb.x0) + 1.0, 2.8, fc=SCH["tag"], z=3, rad=0.25)

    def frame(self, x, y, w, h, title, tcol=None, ls="-"):
        """White panel with a thin outline and a pale header band (as in the previous Fig 1)."""
        self.box(x, y, w, h, ec=SCH["line"], fc="white", lw=0.55, ls=ls, rad=0.25)
        self.box(x + 0.1, y + h - 3.0, w - 0.2, 2.9, fc="#EDEDED", z=3, rad=0.2)
        self.text(x + 1.0, y + h - 1.55, title, size=8.2, col=tcol or SCH["ink"], ha="left", weight="bold", z=4)

    def block(self, x, y, w, h, title, lines=(), fc="white", ec=None, tcol=None, lw=0.6, size=None):
        self.box(x, y, w, h, ec=ec or SCH["line"], fc=fc, lw=lw, z=3, rad=0.3)
        n = len(lines)
        step = 1.95
        top = y + h / 2 + (n * step) / 2
        self.text(x + w / 2, top - 0.05, title, size=self.FT_T, col=tcol, weight="bold", z=5)
        for i, s in enumerate(lines):
            self.text(x + w / 2, top - (i + 1) * step, s, size=size, col=SCH["sub"], z=5)

    def shape(self, xc, y_bottom, s):
        """Tensor-shape tag (reference 'B x 1 x n x L' style) sitting on top of a block."""
        w = 0.5 * len(s.replace("$", "").replace("\\times", "x").replace("\\prime", "")) + 1.6
        self.box(xc - w / 2, y_bottom + 0.35, w, 2.3, ec=SCH["shape_e"], fc=SCH["shape"], lw=0.45, z=4, rad=0.2)
        self.text(xc, y_bottom + 1.5, s, z=5)

    def slabs(self, x, y0, y1, w, label, off=0.42, fc=None, ec=None):
        for j in (2, 1, 0):
            self.box(x + j * off, y0 + j * off, w - 2 * off, (y1 - y0) - 2 * off, ec=ec or SCH["slab_e"],
                     fc=fc or SCH["slab"], lw=0.5, z=3 + (2 - j) * 0.1, rad=0.15)
        self.text(x + (w - 2 * off) / 2, y0 + (y1 - y0 - 2 * off) / 2, label, rot=90, z=5, lsp=1.2)

    def vbar(self, x, y0, y1, w, label, fc=None):
        self.box(x, y0, w, y1 - y0, ec=SCH["line"], fc=fc or SCH["card"], lw=0.5, z=3, rad=0.2)
        self.text(x + w / 2, (y0 + y1) / 2, label, rot=90, z=5, lsp=1.15)

    def traces(self, x0, x1, yc, n=12, h=3.6, seed=7, col="#8C8C8C"):
        rng = np.random.default_rng(seed)
        tt = np.linspace(x0, x1, 120)
        ker = np.exp(-0.5 * (np.arange(-12, 13) / 4.0) ** 2); ker /= ker.sum()
        for k in range(n):
            env = np.convolve(np.abs(rng.standard_normal(tt.size + 24)), ker, mode="same")[12:-12]
            env = (env - env.min()) / (np.ptp(env) + 1e-9)
            self.ax.plot(tt, yc + h / 2 - k * h / max(n - 1, 1) + 0.28 * env - 0.14, color=col, lw=0.35, zorder=5)

    def inset(self, x0, y0, x1, y1):
        (a, b), (c, d) = self.xl, self.yl
        return self.fig.add_axes([(x0 - a) / (b - a), (y0 - c) / (d - c), (x1 - x0) / (b - a), (y1 - y0) / (d - c)])

def _kit_figure(y_bot: float, y_top: float):
    apply_bspc_print_style()
    W_IN = 7.455
    fig = plt.figure(figsize=(W_IN, W_IN * (y_top - y_bot) / 100.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(y_bot, y_top); ax.axis("off")
    return fig, ax, _Kit(fig, ax, (0, 100), (y_bot, y_top))


def _mini_axes_style(a, size=7.0):
    a.tick_params(labelsize=size, length=2.0, width=0.5, pad=1.5)
    for s in a.spines.values():
        s.set_linewidth(0.5); s.set_color(SCH["line"])
    a.grid(False)


# ---------------------------------------------------------------------------
# Extra primitives for network / control diagrams
# ---------------------------------------------------------------------------
def _shade(fc, k):
    import matplotlib.colors as mcolors
    c = np.array(mcolors.to_rgb(fc))
    return tuple(np.clip(1.0 - (1.0 - c) * k, 0, 1)) if k < 1 else tuple(np.clip(c / k, 0, 1))


def _cuboid(K, x, y, w, h, dx=1.4, dy=1.0, fc="#ECE1DF", ec="#8F8F8F", lw=0.5, z=3.0, stripes=None):
    """Tensor cuboid (front face x, y, w, h; oblique top/side faces). `stripes`: front-face colours, top -> bottom."""
    ax = K.ax
    top = [(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)]
    side = [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)]
    ax.add_patch(mpatches.Polygon(top, closed=True, facecolor=_shade(fc, 0.55), edgecolor=ec, lw=lw, zorder=z))
    ax.add_patch(mpatches.Polygon(side, closed=True, facecolor=_shade(fc, 1.12), edgecolor=ec, lw=lw, zorder=z))
    if stripes:
        n = len(stripes)
        for i, c in enumerate(stripes):
            ax.add_patch(mpatches.Rectangle((x, y + h - (i + 1) * h / n), w, h / n, facecolor=c, edgecolor="none",
                                            zorder=z + 0.01))
        ax.add_patch(mpatches.Rectangle((x, y), w, h, facecolor="none", edgecolor=ec, lw=lw, zorder=z + 0.02))
    else:
        ax.add_patch(mpatches.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=lw, zorder=z + 0.01))


def _circle(K, x, y, r, fc="white", ec=None, lw=0.6, z=6, text=None, size=7.1):
    K.ax.add_patch(mpatches.Circle((x, y), r, facecolor=fc, edgecolor=ec or SCH["ink"], lw=lw, zorder=z))
    if text:
        K.text(x, y - 0.05, text, size=size, z=z + 1)


def _icon_axes(K, x0, y0, x1, y1, frame=False):
    a = K.inset(x0, y0, x1, y1)
    a.set_xticks([]); a.set_yticks([])
    a.patch.set_alpha(0.0)
    for s in a.spines.values():
        s.set_visible(frame); s.set_linewidth(0.4); s.set_color(SCH["line"])
    a.grid(False)
    return a


def _tcn_lattice(K, x0, x1, y0, y1, n_cols=16, dil=(1, 2, 4, 8), k=3):
    """WaveNet-style causal dilated convolution lattice; the receptive field of the last output is highlighted."""
    ax = K.ax
    xs = np.linspace(x0, x1, n_cols)
    ys = np.linspace(y0, y1, len(dil) + 1)
    hot = {(len(dil), n_cols - 1)}
    for r in range(len(dil), 0, -1):                       # back-propagate the receptive field
        d = dil[r - 1]
        for (rr, j) in list(hot):
            if rr == r:
                for m in range(k):
                    if j - m * d >= 0:
                        hot.add((r - 1, j - m * d))
    for r in range(1, len(dil) + 1):
        d = dil[r - 1]
        for j in range(n_cols):
            for m in range(k):
                i = j - m * d
                if i < 0:
                    continue
                on = (r, j) in hot and (r - 1, i) in hot
                ax.plot([xs[i], xs[j]], [ys[r - 1], ys[r]], color=SCH["accent"] if on else "#D2D2D2",
                        lw=0.75 if on else 0.3, zorder=5 if on else 4, solid_capstyle="round")
    for r in range(len(dil) + 1):
        for j in range(n_cols):
            on = (r, j) in hot
            ax.add_patch(mpatches.Circle((xs[j], ys[r]), 0.36, facecolor=SCH["accent_l"] if on else "white",
                                         edgecolor=SCH["accent"] if on else "#9A9A9A", lw=0.45, zorder=6))
    return xs, ys


def _joint_schematic(K, px, py, L=9.0, ang=24.0):
    """Lumped finger joint: grounded pivot, rotational spring K_pass, dashpot B and the torque directions."""
    ax = K.ax
    INK = SCH["ink"]
    # ground + pivot support
    ax.add_patch(mpatches.Rectangle((px - 3.0, py - 2.2), 9.2, 0.8, facecolor="white", edgecolor=INK, lw=0.5,
                                    hatch="//////", zorder=5))
    ax.add_patch(mpatches.Polygon([(px - 0.9, py - 1.4), (px + 0.9, py - 1.4), (px, py)], closed=True,
                                  facecolor="#E6E6E6", edgecolor=INK, lw=0.5, zorder=5))
    # link (finger)
    a = np.deg2rad(ang)
    u = np.array([np.cos(a), np.sin(a)]); n = np.array([-u[1], u[0]])
    p0 = np.array([px, py]); p1 = p0 + L * u
    poly = [p0 + 0.65 * n, p1 + 0.65 * n, p1 - 0.65 * n, p0 - 0.65 * n]
    ax.add_patch(mpatches.Polygon(poly, closed=True, facecolor="#EEE6D2", edgecolor="#8C7B5E", lw=0.6, zorder=6))
    ax.add_patch(mpatches.Circle(tuple(p1), 0.65, facecolor="#EEE6D2", edgecolor="#8C7B5E", lw=0.6, zorder=6))
    # glove bellows on the dorsal side of the link
    for s in np.linspace(0.25, 0.85, 5):
        c = p0 + s * L * u + 1.05 * n
        ax.add_patch(mpatches.Ellipse(tuple(c), 1.25, 0.7, angle=ang, facecolor="#9FBBD3", edgecolor=SCH["blue"],
                                      lw=0.45, zorder=7))
    ax.add_patch(mpatches.Circle((px, py), 0.45, facecolor="white", edgecolor=INK, lw=0.6, zorder=8))
    # rotational spring
    t = np.linspace(0, 4.5 * np.pi, 200)
    rr = 0.55 + 0.11 * t
    ax.plot(px + rr * np.cos(t + np.pi), py + rr * np.sin(t + np.pi) * 0.9, color="#6E6E6E", lw=0.5, zorder=7)
    K.text(px - 2.2, py + 2.0, r"$K_{\rm pass},\,B$", size=7.1, z=9, halo=True)   # visco-elastic joint
    # joint angle
    arc = mpatches.Arc((px, py), 7.6, 7.6, theta1=0, theta2=ang, color=SCH["sub"], lw=0.6, zorder=9)
    ax.add_patch(arc)
    ax.plot([px, px + 4.6], [py, py], color=SCH["sub"], lw=0.5, ls=(0, (2, 1.5)), zorder=7)
    K.text(px + 4.5, py + 0.95, r"$\theta$", size=7.3, z=9, halo=True)
    # torque directions: extension (opening) vs flexion (resisting)
    ext = mpatches.FancyArrowPatch(tuple(p0 + 5.6 * np.array([np.cos(a + 0.55), np.sin(a + 0.55)])),
                                   tuple(p0 + 5.6 * np.array([np.cos(a + 1.25), np.sin(a + 1.25)])),
                                   connectionstyle="arc3,rad=0.3", arrowstyle="-|>,head_length=3,head_width=1.7",
                                   color=SCH["blue"], lw=0.8, zorder=9)
    flx = mpatches.FancyArrowPatch(tuple(p0 + 6.6 * np.array([np.cos(a - 0.05), np.sin(a - 0.05)])),
                                   tuple(p0 + 6.6 * np.array([np.cos(a - 0.62), np.sin(a - 0.62)])),
                                   connectionstyle="arc3,rad=-0.3", arrowstyle="-|>,head_length=3,head_width=1.7",
                                   color=SCH["accent"], lw=0.8, zorder=9)
    ax.add_patch(ext); ax.add_patch(flx)
    e_lab = p0 + 6.9 * np.array([np.cos(a + 1.05), np.sin(a + 1.05)])
    f_lab = p0 + 8.0 * np.array([np.cos(a - 0.42), np.sin(a - 0.42)])
    K.text(px - 3.4, e_lab[1] + 1.6, r"$\tau_{\rm glove}+\tau_{\rm ext}$", col=SCH["blue"], z=9, halo=True,
           ha="left")
    K.text(px + 8.4, py - 2.6, r"$\tau_{\rm refl}+\tau_{\rm coact}$", col=SCH["accent"], z=9, halo=True,
           ha="left")


def _example_trace(res_dir):
    p = res_dir / "module2_example_stroke_trace.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


# ---------------------------------------------------------------------------
# Fig 2  Architecture (computer-style): Module 1 statistics | Module 2 tensors + dilated causal TCN | Module 3 loop
# ---------------------------------------------------------------------------
def plot_fig2_architecture(res_dir: Path, fig_dir: Path) -> None:
    """Dependencies follow ``scripts/run_benchmark_pipeline.py``, ``causal_kinematic_decoder.py`` and
    ``exoglove_control_sim.py``: Module 1 sets an offline design rule (dashed); Module 3 consumes only the 4D profile
    of Module 2; the decoder estimate reaching the controller is the deployment path (dotted, not simulated)."""
    from scipy.signal import butter, sosfreqz
    from .dataset_loader import buchanan_activation

    bio_p = res_dir / "module2_4d_biomarkers.csv"
    n_prof = int((pd.read_csv(bio_p)["group"] == "Stroke_Paretic").sum()) if bio_p.is_file() else 10
    tr = _example_trace(res_dir)
    fig, ax, K = _kit_figure(-0.9, 108.6)
    INK, SUB, ACC, BLUE = SCH["ink"], SCH["sub"], SCH["accent"], SCH["blue"]

    def titled(x, y, w, h, title, fc="white", ec=None, tcol=None, lw=0.6):
        K.box(x, y, w, h, ec=ec or SCH["line"], fc=fc, lw=lw, z=3, rad=0.3)
        K.text(x + w / 2, y + h - 1.25, title, size=7.4, weight="bold", col=tcol, z=5)

    # ============================ Module 1 ============================
    K.row_panel(0.5, 93.4, 99.0, 14.6, "Module 1 · Offline trait–state screen")
    yb0, yb1 = 94.6, 104.6
    titled(1.6, yb0, 17.0, yb1 - yb0, "Trial × feature matrix")
    fp = res_dir / "module1_figshare_trial_features.csv"
    if fp.is_file():
        df = pd.read_csv(fp).sort_values(["subject", "task_idx", "rep_idx"])
        cols = ["spatial_entropy", "top3_muscle_frac", "distal_prox_ratio", "ext_flex_ratio", "ext_rms_norm",
                "hand_rom_deg", "wrist_rom_deg", "elbow_rom_deg", "hand_peak_vel_dps"]
        M = df[cols].to_numpy(float)
        M = (M - np.nanmean(M, 0)) / (np.nanstd(M, 0) + 1e-9)
        idx = np.linspace(0, len(M) - 1, 48).astype(int)
        a = _icon_axes(K, 2.6, yb0 + 0.8, 17.6, yb1 - 2.4, frame=True)
        a.imshow(M[idx].T, aspect="auto", cmap=LinearSegmentedColormap.from_list("m", ["#F4F4F4", "#7A3B37"]),
                 vmin=-2, vmax=2, interpolation="nearest")
    K.shape(10.1, yb1, r"$N\times F$")
    titled(22.0, yb0, 16.6, yb1 - yb0, "Variance split")
    vp = res_dir / "module1_physiomio_variance_components.csv"
    b_pct = 73.2
    if vp.is_file():
        v = pd.read_csv(vp)
        v = v[v["analysis"] == "session_between_within"].set_index("component")
        b_pct = float(v.loc["between_patient", "pct_variance"])
    a = _icon_axes(K, 23.0, yb0 + 2.2, 37.6, yb1 - 3.2)
    a.barh([0], [b_pct], color="#8E6B67", height=0.8)
    a.barh([0], [100 - b_pct], left=[b_pct], color="#DADADA", height=0.8)
    a.set_xlim(0, 100); a.set_ylim(-0.6, 0.6)
    a.text(b_pct / 2, 0, rf"$\sigma^2_{{\rm b}}$ {b_pct:.0f}%", ha="center", va="center", fontsize=7.0, color="white")
    a.text(b_pct + (100 - b_pct) / 2, 0, rf"$\sigma^2_{{\rm w}}$", ha="center", va="center", fontsize=7.0)
    K.text(30.3, yb0 + 1.1, r"spatial $C_{\rm B}$, ICC(1,1)", col=SUB)
    titled(42.0, yb0, 16.6, yb1 - yb0, "Clinical vs. identity")
    tp = res_dir / "module1_physiomio_clinical_identity_tradeoff.csv"
    if tp.is_file():
        t_ = pd.read_csv(tp).dropna(subset=["IdScore"])
        a = _icon_axes(K, 45.2, yb0 + 2.2, 57.6, yb1 - 2.3, frame=True)
        col = [SCH["green"] if f == "rms_mean" else (ACC if f == "C_B" else "#A6A6A6") for f in t_["feature"]]
        a.scatter(t_["IdScore"], t_["ClinScore"], s=[10 if c != "#A6A6A6" else 4 for c in col], color=col, lw=0)
        a.set_xlim(0.045, 0.165); a.set_ylim(-0.06, 0.62)
        a.text(0.092, 0.532, "RMS", fontsize=7.0, color=SCH["green"], va="center")
        a.text(0.096, 0.15, r"$C_{\rm B}$", fontsize=7.0, color=ACC, va="center")
        a.set_xlabel("identity", fontsize=7.0, labelpad=0.6)
        a.set_ylabel(r"clinical $|\rho|$", fontsize=7.0, labelpad=0.6)
    titled(62.0, yb0, 23.0, yb1 - yb0, "Feature rule")
    K.box(63.0, yb0 + 4.0, 21.0, 2.5, fc=SCH["green_l"], z=4, rad=0.25)
    K.text(73.5, yb0 + 5.25, "state (RMS amplitude) → use", col=SCH["green"])
    K.box(63.0, yb0 + 0.9, 21.0, 2.5, fc=SCH["accent_l"], z=4, rad=0.25)
    K.text(73.5, yb0 + 2.15, r"trait (spatial $C_{\rm B}$) → block", col=ACC)
    for x0_, x1_ in ((18.6, 22.0), (38.6, 42.0), (58.6, 62.0)):
        K.arrow((x0_, (yb0 + yb1) / 2), (x1_, (yb0 + yb1) / 2))

    # ============================ Module 2 ============================
    K.row_panel(0.5, 45.0, 99.0, 46.4, "Module 2 · MyoManus decoder")
    # input tensor (raw sEMG)
    _cuboid(K, 2.0, 75.4, 8.6, 10.4, dx=1.8, dy=1.3, fc="#F2F2F2")
    rng = np.random.default_rng(5)
    xx = np.linspace(2.4, 10.2, 140)
    for kch in range(12):
        sig = rng.standard_normal(xx.size) * (0.18 + 0.12 * np.sin(np.linspace(0, 3, xx.size) + kch)) ** 2
        ax.plot(xx, 84.9 - kch * 0.8 + 0.9 * sig, color="#7F7F7F", lw=0.3, zorder=4)
    K.shape(6.6, 86.9, r"$B\times12\times T'$")
    K.text(6.3, 74.0, "raw sEMG (1 kHz)", col=SUB)
    K.arrow((6.3, 73.0), (6.3, 70.4))
    # causal front-end with true filter responses
    titled(1.6, 48.4, 15.8, 22.0, "Causal front-end")
    sos_bp = butter(4, [20.0, 450.0], btype="band", fs=1000.0, output="sos")
    sos_lp = butter(4, 6.0, btype="low", fs=1000.0, output="sos")
    f = np.logspace(0, np.log10(499), 300)
    icons = [("BP 20–450 Hz", lambda a_: a_.semilogx(f, np.abs(sosfreqz(sos_bp, worN=f, fs=1000.0)[1]), color=INK, lw=0.8)),
             (r"$|\cdot|$ rectify", lambda a_: a_.plot(np.linspace(0, 4 * np.pi, 200), np.abs(np.sin(np.linspace(0, 4 * np.pi, 200))), color=INK, lw=0.8)),
             ("LP 6 Hz", lambda a_: a_.semilogx(f, np.abs(sosfreqz(sos_lp, worN=f, fs=1000.0)[1]), color=INK, lw=0.8)),
             (r"$\downarrow$40 to 25 Hz", lambda a_: (a_.vlines(np.arange(8), 0, 1, color=INK, lw=0.8),
                                                      a_.plot(np.arange(8), np.ones(8), "o", ms=1.6, color=INK)))]
    for i, (lab, fn) in enumerate(icons):
        yy = 64.4 - i * 4.4
        a = _icon_axes(K, 2.6, yy, 8.4, yy + 3.2, frame=True)
        fn(a); a.set_xticks([]); a.set_yticks([])
        a.set_ylim(-0.08, 1.2)
        K.text(9.0, yy + 1.6, lab, ha="left")
        if i < 3:
            K.arrow((5.5, yy - 0.05), (5.5, yy - 1.15), lw=0.5)
    K.text(9.5, 49.5, "sosfilt, no look-ahead", col=SUB)
    # physics lane (lower)
    titled(20.6, 48.4, 11.6, 11.8, "Activation")
    if True:
        u = np.zeros(60); u[5:22] = 0.9
        a_act = buchanan_activation(u, dt=1.0 / 25.0)
        a = _icon_axes(K, 21.6, 49.4, 31.2, 57.4, frame=True)
        a.plot(u, color="#A6A6A6", lw=0.7, drawstyle="steps-mid"); a.plot(a_act, color=ACC, lw=0.9)
        a.set_ylim(-0.05, 1.05)
        a.text(0.97, 0.9, "Buchanan", transform=a.transAxes, fontsize=7.0, ha="right", va="top", color=SUB)
    titled(35.0, 48.4, 12.4, 11.8, "Physics ODE")
    if tr is not None:
        a = _icon_axes(K, 36.0, 49.4, 46.4, 57.4, frame=True)
        a.plot(np.asarray(tr["theta_true"]), color="#B5B5B5", lw=0.7)
        a.plot(np.asarray(tr["theta_phys"]), color=INK, lw=0.9)
        a.text(0.04, 0.9, r"$\theta_{\rm phys}$", transform=a.transAxes, fontsize=7.0, va="top")
    K.arrow((17.4, 54.3), (20.6, 54.3))
    K.arrow((32.2, 54.3), (35.0, 54.3))
    K.shape(26.4, 60.2, r"$B\times2\times T$")
    K.shape(41.2, 60.2, r"$B\times4\times T$")
    # neural lane (upper): concat tensor -> dilated causal TCN lattice -> 1x1 head
    stripes = ["#D9D9D9", "#E6E6E6"] * 6 + [SCH["ext"], SCH["flx"], SCH["joint"]] + ["#C9D5E2", "#D8E1EA"] * 2
    _cuboid(K, 49.2, 68.0, 3.0, 15.2, dx=1.6, dy=1.2, stripes=stripes)
    K.shape(51.4, 84.6, r"$B\times19\times T$")
    K.text(50.7, 66.6, "concat", col=SUB)
    K.path([17.4, 19.2, 19.2, 49.2], [66.6, 66.6, 80.8, 80.8])                                # u12
    K.text(33.8, 81.9, r"$u_{12}$ (12 ch)", col=INK)
    K.path([26.4, 26.4, 49.2], [62.9, 76.6, 76.6])                                             # a_ext, a_flx, theta0
    K.text(34.8, 77.7, r"$a_{\rm ext}, a_{\rm flx}, \theta_0$", col=INK)
    K.path([41.2, 41.2, 49.2], [62.9, 71.6, 71.6])                                             # physics features
    K.text(44.6, 72.7, "4 phys.", col=INK)
    xs, ys = _tcn_lattice(K, 57.6, 75.6, 68.6, 84.2)
    for r, lab in enumerate([r"$d$=1", r"$d$=2", r"$d$=4", r"$d$=8"], start=1):
        K.text(56.6, ys[r], lab, ha="right", size=7.0)
    K.arrow((52.8, ys[0]), (57.1, ys[0]), lw=0.7)
    K.shape(66.6, 84.8, r"$B\times40\times T$")
    K.text(66.6, 66.7, "4 causal residual blocks", col=SUB)
    K.text(66.6, 64.9, r"40 ch, $k$ = 3, RF 61 steps (2.44 s)", col=SUB)
    for i, (hh, lab) in enumerate([(13.0, "40"), (8.0, "20"), (2.6, "2")]):
        _cuboid(K, 77.6 + i * 2.6, 76.0 - hh / 2, 1.2, hh, dx=0.9, dy=0.7, fc="#E2E9F0")
        K.text(78.2 + i * 2.6, 76.0 + hh / 2 + 1.5, lab, size=7.0)
    K.arrow((76.0, ys[-1]), (77.6, 76.0 + 4.0), lw=0.7)
    K.text(81.0, 67.4, "1×1 Conv", col=SUB)
    K.shape(84.2, 84.6, r"$B\times2\times T$")
    # output split: mu (residual) and log-variance -> prediction
    K.path([84.6, 96.6, 96.6], [77.2, 77.2, 64.0])
    K.text(91.2, 78.3, r"$\mu_t=\Delta\hat{\theta}_t$")
    K.path([84.6, 90.6, 90.6], [74.4, 74.4, 64.0])
    K.text(89.9, 71.8, r"$\log\sigma^2_t$", ha="right")
    _circle(K, 90.6, 67.8, 1.25, fc="white", text=r"$\times q$", size=7.0, z=8)
    K.shape(86.6, 64.0, r"$B\times T$")
    titled(85.2, 48.4, 13.6, 15.6, "Prediction")
    if tr is not None:
        yh = np.asarray(tr[f"pred_{MYOMANUS_KEY}"], float); sd = np.asarray(tr[f"std_{MYOMANUS_KEY}"], float)
        a = _icon_axes(K, 86.0, 49.4, 98.0, 57.4, frame=True)
        tt_ = np.arange(yh.size)
        a.fill_between(tt_, yh - 1.645 * sd, yh + 1.645 * sd, color=SCH["band"], lw=0)
        a.plot(tt_, np.asarray(tr["theta_true"]), color="#9A9A9A", lw=0.6)
        a.plot(tt_, yh, color=INK, lw=0.8)
    K.text(92.0, 60.9, r"$\hat{\theta}=\theta_{\rm phys}+\mu$", size=7.0)
    K.text(92.0, 59.0, r"$\pm\,1.645\,q\,\sigma$ (90% PI)", size=7.0)
    K.path([47.4, 50.0, 50.0, 87.0, 87.0], [50.6, 50.6, 46.6, 46.6, 48.4])                     # theta_phys bypass
    K.text(68.0, 47.5, r"$\theta_{\rm phys}$ (bypass)")
    # residual block detail
    titled(53.2, 48.4, 30.6, 14.8, "Residual block (one of four)")
    bars = [("Conv1D k3, d", "#E6D2CE"), ("LayerNorm", "#D5DEE8"), ("GELU", "#DCE5D3"), ("Dropout", "#E8E8E8"),
            ("Conv1D k3, d", "#E6D2CE"), ("LayerNorm", "#D5DEE8"), ("GELU", "#DCE5D3"), ("Dropout", "#E8E8E8")]
    bx0, bw, bg = 56.6, 2.3, 0.55
    for i, (lab, fc) in enumerate(bars):
        x = bx0 + i * (bw + bg)
        K.box(x, 49.4, bw, 9.0, ec=SCH["line"], fc=fc, lw=0.45, z=4, rad=0.15)
        K.text(x + bw / 2, 53.9, lab, rot=90, size=7.0, z=5)
        if i:
            K.arrow((x - bg, 53.9), (x, 53.9), lw=0.45)
    xend = bx0 + len(bars) * (bw + bg) - bg
    K.arrow((54.0, 53.9), (bx0, 53.9), lw=0.6)
    _circle(K, xend + 1.5, 53.9, 0.8, fc="white", text="+", size=7.4)
    K.arrow((xend, 53.9), (xend + 0.7, 53.9), lw=0.5)
    K.line([55.0, 55.0, xend + 1.5, xend + 1.5], [53.9, 59.2, 59.2, 54.7], col=SUB, lw=0.6)
    K.text(68.6, 60.4, "skip connection (1×1 Conv when channels change)", size=7.0, col=SUB)
    K.text(2.0, 46.2, r"Loss: $\mathcal{L}_\theta+2\mathcal{L}_{\dot\theta}+0.15\mathcal{L}_{\rm NLL}$", ha="left", col=SUB)

    # ============================ Module 3 ============================
    K.row_panel(0.5, 2.6, 99.0, 39.6, "Module 3 · FS-AAN control")
    yf = 29.6                                                                                  # forward path
    titled(1.6, 25.6, 8.4, 8.6, r"$\theta_{\rm ref}$")
    a = _icon_axes(K, 2.4, 26.4, 9.2, 31.6, frame=False)
    s_ = np.linspace(0, 1, 100); a.plot(s_, 10 * s_ ** 3 - 15 * s_ ** 4 + 6 * s_ ** 5, color=INK, lw=0.9)
    a.set_ylim(-0.1, 1.1)
    K.text(5.8, 24.6, "min-jerk", col=SUB)
    _circle(K, 12.6, yf, 1.0, text=r"$\Sigma$", size=7.0)
    K.arrow((10.0, yf), (11.6, yf), lw=0.7)
    K.text(11.2, yf + 1.1, "+", size=7.0); K.text(13.6, yf - 1.6, "−", size=7.4)
    titled(15.0, yf - 2.9, 7.2, 5.8, "PI")
    K.text(18.6, yf - 1.2, r"$1.85+\frac{1.15}{s}$", size=7.0)
    K.arrow((13.6, yf), (15.0, yf), lw=0.7)
    K.text(14.3, yf + 1.0, r"$e$", size=7.0)
    _circle(K, 24.6, yf, 1.0, text=r"$\times$", size=7.4)
    K.arrow((22.2, yf), (23.6, yf), lw=0.7)
    _circle(K, 28.2, yf, 1.0, text=r"$\Sigma$", size=7.0)
    K.arrow((25.6, yf), (27.2, yf), lw=0.7)
    titled(30.6, yf - 3.4, 8.6, 6.8, "Limiter")
    a = _icon_axes(K, 31.6, yf - 2.6, 38.2, yf + 1.4)
    xs_ = np.linspace(-1, 1.6, 50); a.plot(xs_, np.clip(xs_, 0, 1), color=INK, lw=0.9)
    a.plot([-1, 1.6], [0.35, 0.35], color=ACC, lw=0.6, ls=(0, (2, 1.5)))
    a.set_ylim(-0.15, 1.15)
    K.arrow((29.2, yf), (30.6, yf), lw=0.7)
    K.text(26.4, yf - 4.7, r"$-P_{\rm brk}(\omega)$; $\max(P_{\rm fl},\cdot)$", size=7.0, ha="left")
    titled(41.4, yf - 2.9, 6.6, 5.8, "Rate")
    a = _icon_axes(K, 42.2, yf - 2.3, 47.2, yf + 1.2)
    a.plot([0, 0.25, 0.75, 1], [0, 0, 1, 1], color=INK, lw=0.9); a.set_ylim(-0.15, 1.15)
    K.arrow((39.2, yf), (41.4, yf), lw=0.7)
    K.text(44.7, yf - 3.9, "85 kPa/s", size=7.0, col=SUB)
    K.arrow((48.0, yf), (50.6, yf), col=ACC, lw=0.95)
    K.text(49.3, yf + 1.1, r"$P_{\rm cmd}$", col=ACC, size=7.0)
    titled(50.6, yf - 2.9, 7.6, 5.8, "Valve")
    K.text(54.4, yf - 1.2, r"$\frac{1}{0.14s+1}$", size=7.2)
    K.arrow((58.2, yf), (60.2, yf), lw=0.7)
    K.text(59.2, yf + 1.1, r"$P$", size=7.0)
    titled(60.2, yf - 3.6, 8.2, 7.2, "Glove")
    a = _icon_axes(K, 61.0, yf - 2.9, 67.6, yf + 1.6, frame=True)
    PP = np.linspace(0, 140, 60); a.plot(PP, 0.0122 * PP + 2e-5 * PP ** 2, color=BLUE, lw=0.9)
    K.arrow((68.4, yf), (70.0, yf), col=BLUE, lw=0.8)
    # plant (dashed, in silico) with joint mechanics + 3-compartment fatigue
    K.box(70.0, 14.0, 28.8, 24.4, ec=SCH["line"], fc="white", lw=0.6, ls=(0, (4, 2)), z=2, rad=0.3)
    K.text(70.8, 37.0, f"In-silico plant · {n_prof} profiles", ha="left", weight="bold", size=7.2)
    _joint_schematic(K, 74.6, 19.2, L=11.6, ang=30.0)
    for (lab, yy) in [(r"$M_{\rm R}$", 32.4), (r"$M_{\rm A}$", 26.6), (r"$M_{\rm F}$", 20.8)]:
        _circle(K, 93.6, yy, 1.45, fc="#F2EEE6", ec="#8C7B5E", text=lab, size=7.0)
    K.arrow((93.6, 30.95), (93.6, 28.05), lw=0.6); K.text(94.6, 29.5, r"$u$", ha="left", size=7.0)
    K.arrow((93.6, 25.15), (93.6, 22.25), lw=0.6); K.text(94.6, 23.7, r"$F$", ha="left", size=7.0)
    ax.add_patch(mpatches.FancyArrowPatch((92.2, 20.6), (92.2, 32.6), connectionstyle="arc3,rad=-0.55",
                                          arrowstyle="-|>,head_length=2.6,head_width=1.5", color=SUB, lw=0.6, zorder=6))
    K.text(89.2, 26.6, r"$R$", size=7.0, col=SUB)
    K.text(93.6, 35.4, "fatigue", size=7.0, col=SUB)
    # feedback, observer, supervisor
    K.path([80.0, 80.0, 12.6, 12.6], [14.0, 5.4, 5.4, yf - 1.0])                               # theta feedback
    K.text(46.0, 6.4, r"$\theta,\ \omega$", halo=True)
    titled(51.6, 11.2, 14.4, 8.2, "Fatigue / load-share")
    K.text(58.8, 13.9, r"sEMG $\rightarrow\hat{M}_{\rm F},\ \hat{S}$", size=7.0)
    K.path([70.0, 66.0], [16.2, 16.2])
    K.text(68.0, 17.3, "sEMG", size=7.0, halo=True)
    titled(30.6, 11.2, 17.4, 8.2, "Safety supervisor")
    K.text(39.3, 14.6, r"$\hat{M}_{\rm F}>0.28$: micro-rest", size=7.0)
    K.text(39.3, 12.6, r"$\hat{S}>0.15$: shed $P_{\rm fl}$", size=7.0)
    K.arrow((51.6, 15.3), (48.0, 15.3), lw=0.7)
    K.path([30.6, 24.6, 24.6], [15.3, 15.3, yf - 1.0])                                         # gain g
    K.text(23.9, 21.0, r"$g$", ha="right", size=7.2)
    K.arrow((38.4, 19.4), (38.4, yf - 3.4), lw=0.7)                                           # P_fl
    K.text(39.1, 21.6, r"$P_{\rm fl}$", ha="left", size=7.0)
    titled(15.6, 34.6, 24.6, 5.8, "Twin calibration")
    K.text(27.9, 35.7, r"$P_{\rm ff}(\alpha_{\rm ext},\beta_{\rm coact},K_{\rm pass})$, $v_{\rm cap}(\gamma_{\rm spast})$",
           size=7.0)
    K.arrow((28.2, 34.6), (28.2, yf + 1.0), lw=0.7)
    K.text(27.6, 32.4, r"$+P_{\rm ff}$", ha="right", size=7.0)
    K.arrow((38.0, 34.6), (38.0, yf + 3.4), lw=0.7)
    K.text(38.6, 33.8, r"$v_{\rm cap}$", ha="left", size=7.0)

    # ============================ cross-row signals ============================
    K.path([41.2, 41.2, 26.9, 26.9], [48.4, 43.6, 43.6, 40.4])                                # psi-hat -> calibration
    K.path([41.2, 72.4, 72.4], [43.6, 43.6, 38.4])                                            # psi-hat -> plant
    K.text(33.6, 44.6, r"$\hat{\psi}_i=(\alpha_{\rm ext},\beta_{\rm coact},\gamma_{\rm spast},K_{\rm pass})$",
           halo=True, z=9, size=7.0)
    K.text(71.7, 40.6, r"$\pm$ mismatch", ha="right", halo=True, z=9, size=7.0)
    K.path([85.0, 98.2, 98.2, 58.8, 58.8], [99.6, 99.6, 9.0, 9.0, 11.2], col=BLUE, ls=(0, (4, 2)))
    K.text(97.6, 92.3, "state-only rule", col=BLUE, style="italic", halo=True, ha="right", size=7.0)
    K.path([97.8, 99.2, 99.2, 81.2, 81.2], [48.4, 48.4, 3.4, 3.4, 5.0], col="#8C8C8C", ls=(0, (1.4, 1.8)))
    K.text(90.2, 4.45, r"$\hat{\theta}$: deployment path (not simulated)", col=SUB, style="italic", halo=True,
           size=7.0)

    # ============================ legend ============================
    K.text(1.6, 0.7, r"$B$: batch;  $T'$, $T$: samples at 1 kHz / 25 Hz;  $d$: dilation;  $\mu,\sigma$: residual "
           r"mean / std.;  $q$: split-conformal scale;  $F$: features", ha="left", size=7.0)
    for x0_, (col, ls, lab) in zip((68.6, 77.6, 87.2), [(INK, "-", "data flow"), (BLUE, (0, (4, 2)), "design rule"),
                                                          ("#8C8C8C", (0, (1.4, 1.8)), "deployment")]):
        K.line([x0_, x0_ + 2.6], [0.7, 0.7], col=col, ls=ls, lw=0.9)
        K.text(x0_ + 3.1, 0.7, lab, ha="left", size=7.0)

    _save(fig, fig_dir, "Fig2_Architecture")
# <<< FIG12 NEW


FIGURES = {
    "2": plot_fig2_observability, "3": plot_fig3_benchmark, "4": plot_fig4_tracking, "5": plot_fig5_biomarkers,
    "6": plot_fig6_phenotype, "7": plot_fig7_trial_outcomes, "8": plot_fig8_telemetry, "9": plot_fig9_parameter_maps,
    "10": plot_fig10_robustness, "S1": plot_figS1_tradeoff, "S2": plot_figS2_safety_plane, "S3": plot_figS3_weight_sensitivity,
    "S4": plot_figS4_loto_task_shift, "S5": plot_figS5_single_factor_decomp, "S6": plot_figS6_decoder_and_dose,
}


def generate_all_figures(res_dir: Path, fig_dir: Path, only: Sequence[str] | None = None) -> None:
    res_dir, fig_dir = Path(res_dir), Path(fig_dir)
    if only is None:
        sources = ["module2_loro_per_seed", "module2_ablation_per_seed", "module2_loto_ood_per_seed",
                   "module3_decoder_in_loop_runs", "module3_dose_matched_runs"]
        _check_fingerprints(*(pd.read_csv(res_dir / f"{name}.csv", usecols=["run_fingerprint"])
                              for name in sources))
    for key, fn in FIGURES.items():
        if only is None or key in only:
            print(f"Rendering Fig {key}", flush=True)
            try:
                fn(res_dir, fig_dir)
            finally:
                gc.collect()
    print(f"Finished requested figures in {fig_dir}", flush=True)


if __name__ == "__main__":
    _root = Path(__file__).resolve().parents[1]
    generate_all_figures(_root / "results", _root / "figures")
