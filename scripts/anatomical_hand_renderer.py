"""Procedural 3D forearm-hand musculoskeletal twin for Fig 1(a) -- pure code, no external or AI artwork.

What is drawn (a *schematic* of what the pipeline represents, not subject-specific anatomy):
  * bones: distal radius/ulna, 8 carpals, metacarpals and phalanges of digits I-V (heads, bases, tufts);
  * forearm muscles: 5 extensors (dorsal) and 4 flexors (palmar), each tapering into its tendon;
    extensor/flexor tendons to the digits and an extensor retinaculum band at the wrist;
  * thenar / hypothenar muscles; a translucent skin envelope with Fresnel edge opacity;
  * devices: bipolar sEMG sensor housings with cables on the forearm extensor/flexor bellies, and a
    soft pneumatic glove (silicone bellows actuator per digit II-V, fabric dorsal plate, wrist strap,
    air manifold, branch tubes and a valve).
Digits are flexed (MCP / PIP / DIP) so that the hand angle theta of the code is visible.

Rendering: all surfaces are shaded per vertex (key / fill / rim lights, Blinn specular), collected
into ONE Poly3DCollection (global painter's sort), drawn off-screen without polygon anti-aliasing at
2x super-sampling, downsampled with a Lanczos filter, and composited over a soft drop shadow.
Coordinates in cm: x elbow -> fingertips, y ulnar (-) -> radial (+), z palmar (-) -> dorsal (+).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image, ImageFilter

COL = {
    "bone": "#EEE6D2", "muscle_ext": "#A3302D", "muscle_flx": "#B5432F", "tendon": "#F3EFE6",
    "retinac": "#E9E2D6", "skin": "#E8B59C", "actuator": "#4FB0E6", "fabric": "#55677A",
    "strap": "#2E3946", "valve": "#7A8A9A", "sensor": "#2A2E33", "cable": "#202326", "tube": "#1F6FB0",
}
MUSCLE_EXT, MUSCLE_FLX = COL["muscle_ext"], COL["muscle_flx"]


# ============================================================================== geometry primitives
def _frame(t, up=(0.0, 0.0, 1.0)):
    t = np.asarray(t, float) / np.linalg.norm(t)
    up = np.asarray(up, float)
    a = up - np.dot(up, t) * t
    if np.linalg.norm(a) < 1e-6:
        a = np.array([0.0, 1.0, 0.0]) - t[1] * t
    n1 = a / np.linalg.norm(a)
    return n1, np.cross(t, n1)


def _cap(s, p=6.0):
    return np.clip(1.0 - np.abs(2.0 * s - 1.0) ** p, 0.0, 1.0) ** (1.0 / p)


def tube(p0, p1, radius_fn, nu=40, nv=26, flat=1.0, up=(0.0, 0.0, 1.0), width_fn=None):
    """Body of revolution along p0->p1. radius_fn(s): radius along n2; flat * radius along n1 (=up)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    t = p1 - p0
    n1, n2 = _frame(t, up)
    s = np.linspace(0.0, 1.0, nu)
    v = np.linspace(0.0, 2.0 * np.pi, nv)
    S, V = np.meshgrid(s, v, indexing="ij")
    R = radius_fn(S)
    W = R if width_fn is None else width_fn(S)
    return (p0 + S[..., None] * t + (R * flat * np.cos(V))[..., None] * n1 + (W * np.sin(V))[..., None] * n2)


def sweep(points, r_fn, up_fn=None, nv=16, n_sub=10, flat=1.0, smooth=True):
    """Tube swept along a polyline (Catmull-Rom smoothed); r_fn(s) radius, up_fn(s) cross-section up axis."""
    pts = np.asarray(points, float)
    if smooth and len(pts) > 2:
        P = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
        dense = []
        for i in range(1, len(P) - 2):
            p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
            for t in np.linspace(0, 1, n_sub, endpoint=False):
                dense.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                                    + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
        dense.append(pts[-1])
        pts = np.array(dense)
    else:
        dense = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            for k in range(1, n_sub + 1):
                dense.append(a + (b - a) * k / n_sub)
        pts = np.array(dense)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    ss = np.concatenate([[0.0], np.cumsum(seg)]) / max(seg.sum(), 1e-9)
    tang = np.gradient(pts, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    v = np.linspace(0.0, 2.0 * np.pi, nv)
    rings, n_prev = [], None
    for p, t, s in zip(pts, tang, ss):
        if up_fn is not None:
            n1, n2 = _frame(t, up_fn(s))
        else:
            if n_prev is None:
                n_prev, _ = _frame(t)
            n1 = n_prev - np.dot(n_prev, t) * t
            n1 /= np.linalg.norm(n1)
            n2 = np.cross(t, n1)
            n_prev = n1
        r = r_fn(s)
        rings.append(p + r * (flat * np.cos(v)[:, None] * n1 + np.sin(v)[:, None] * n2))
    return np.array(rings)


def superellipsoid(c, radii, axes=None, e=0.35, nu=22, nv=30):
    """Rounded box (e -> 0 boxy, e = 1 ellipsoid)."""
    c = np.asarray(c, float)
    R = np.eye(3) if axes is None else np.asarray(axes, float)
    u = np.linspace(-np.pi / 2, np.pi / 2, nu)
    v = np.linspace(-np.pi, np.pi, nv)
    U, V = np.meshgrid(u, v, indexing="ij")
    f = lambda w, m: np.sign(w) * np.abs(w) ** m
    loc = np.stack([radii[0] * f(np.cos(U), e) * f(np.cos(V), e),
                    radii[1] * f(np.cos(U), e) * f(np.sin(V), e),
                    radii[2] * f(np.sin(U), e)], axis=-1)
    return c + loc @ R


def ellipsoid(c, radii, axes=None, nu=18, nv=24):
    return superellipsoid(c, radii, axes, e=1.0, nu=nu, nv=nv)


def bone_profile(r, head0=0.45, head1=0.45, w=0.12):
    return lambda s: r * (1.0 + head0 * np.exp(-(s / w) ** 2) + head1 * np.exp(-((1.0 - s) / w) ** 2)) * _cap(s, 5.0)


def muscle_profile(rmax, s_peak=0.42, tendon_r=0.07, s0=0.04, s1=0.78):
    """Belly between s0..s1 peaking at s_peak, then a tendon of radius tendon_r up to s = 1."""
    def f(s):
        s = np.asarray(s, float)
        x = np.clip((s - s0) / (s1 - s0), 0.0, 1.0)
        a = np.where(x < s_peak, (x / s_peak), (1.0 - x) / (1.0 - s_peak))
        belly = rmax * np.sin(0.5 * np.pi * np.clip(a, 0, 1)) ** 0.9
        r = np.maximum(belly, tendon_r * (s > s0 * 0.5))
        return r * _cap(s, 10.0)
    return f


# ============================================================================== anatomy
DIGITS = {  # metacarpal base, metacarpal head, phalanx lengths (prox, mid, dist), bone radii
    "II": ((25.9, 1.30, 0.05), (32.0, 2.05, 0.10), (3.9, 2.3, 1.7), (0.28, 0.24, 0.21)),
    "III": ((26.0, 0.45, 0.10), (32.4, 0.60, 0.15), (4.3, 2.7, 1.8), (0.29, 0.25, 0.21)),
    "IV": ((25.9, -0.40, 0.05), (31.8, -0.85, 0.10), (4.0, 2.5, 1.75), (0.27, 0.23, 0.20)),
    "V": ((25.6, -1.20, 0.00), (30.9, -2.15, 0.00), (3.2, 1.9, 1.6), (0.24, 0.21, 0.19)),
}
FLEX = (32.0, 70.0, 94.0)        # cumulative flexion (deg) of proximal / middle / distal phalanx
SKIN_R = (0.66, 0.58, 0.52)      # finger skin radii (prox, mid, dist)


def _digit_chain(name):
    base, head, lens, _ = DIGITS[name]
    head = np.asarray(head, float)
    ax_xy = head - np.asarray(base, float)
    ax_xy[2] = 0.0
    ax_xy /= np.linalg.norm(ax_xy)
    z = np.array([0.0, 0.0, 1.0])
    pts, dorsal = [head], []
    for phi, ln in zip(FLEX, lens):
        ph = np.deg2rad(phi)
        pts.append(pts[-1] + ln * (np.cos(ph) * ax_xy - np.sin(ph) * z))
        dorsal.append(np.sin(ph) * ax_xy + np.cos(ph) * z)
    return ax_xy, pts, dorsal


def _forearm_skin_ab(x):
    """Half-width (y) and half-height (z) of the forearm skin at position x (cm)."""
    s = np.clip((x - 4.0) / (23.6 - 4.0), 0, 1)
    return 2.85 - 0.75 * s, 2.45 - 1.20 * s ** 1.3


def build_surfaces(mirror: bool = True):
    """Return list of surface dicts and the 3D label anchors."""
    S: List[dict] = []
    A: Dict[str, np.ndarray] = {}

    def add(P, color, alpha=1.0, spec=0.25, shin=18.0, striate=0, fresnel=0.0, fade=None):
        S.append(dict(P=P, color=color, alpha=alpha, spec=spec, shin=shin, striate=striate, fresnel=fresnel, fade=fade))

    # ---------------------------------------------------------------- bones
    add(tube((4.6, 1.05, -0.07), (21.9, 1.55, -0.15), bone_profile(0.44, 0.05, 1.15), nu=48), COL["bone"])
    add(tube((4.6, -1.00, 0.06), (21.5, -1.30, -0.10), bone_profile(0.40, 0.05, 0.45), nu=48), COL["bone"])
    add(ellipsoid((21.9, 2.05, -0.25), (0.35, 0.28, 0.28)), COL["bone"])                 # radial styloid
    add(ellipsoid((21.75, -1.62, -0.05), (0.30, 0.24, 0.24)), COL["bone"])               # ulnar styloid
    carpals = [((23.0, 1.45, -0.05), (0.75, 0.52, 0.45)), ((23.2, 0.45, 0.0), (0.62, 0.50, 0.48)),
               ((23.1, -0.55, 0.0), (0.58, 0.48, 0.45)), ((23.0, -1.25, -0.55), (0.40, 0.34, 0.34)),
               ((24.7, 1.75, -0.25), (0.60, 0.50, 0.45)), ((24.8, 0.95, 0.05), (0.52, 0.42, 0.42)),
               ((24.9, 0.05, 0.0), (0.78, 0.50, 0.50)), ((24.7, -0.95, 0.0), (0.66, 0.50, 0.46))]
    for c, r in carpals:
        add(ellipsoid(c, r), COL["bone"], spec=0.18)
    for name, (base, head, lens, radii) in DIGITS.items():
        base, head = np.asarray(base, float), np.asarray(head, float)
        add(tube(base, head, bone_profile(radii[0] * 1.02, 0.55, 0.30), nu=40), COL["bone"])
        add(ellipsoid(head, (0.42, 0.40, 0.46)), COL["bone"], spec=0.3)                  # metacarpal head
        ax_xy, pts, dorsal = _digit_chain(name)
        for k in range(3):
            prof = bone_profile(radii[k], 0.50, 0.40 if k < 2 else 0.05)
            add(tube(pts[k], pts[k + 1], prof, nu=30, nv=20), COL["bone"])
            if k < 2:
                add(ellipsoid(pts[k + 1], (radii[k] * 1.25,) * 3, nu=12, nv=16), COL["bone"], spec=0.3)
        add(ellipsoid(pts[3] - 0.15 * (pts[3] - pts[2]) / np.linalg.norm(pts[3] - pts[2]), (0.24, 0.24, 0.20)),
            COL["bone"])                                                                     # distal tuft
        A[f"mcp_{name}"], A[f"pip_{name}"], A[f"tip_{name}"] = pts[0], pts[1], pts[3]

        # finger skin (translucent)
        sk = sweep(np.array([head - 0.8 * ax_xy, pts[0], pts[1], pts[2], pts[3]]),
                   lambda s: (SKIN_R[0] - 0.16 * s) * _cap(s, 6.0) + 0.02, nv=26, n_sub=10)
        add(sk, COL["skin"], alpha=0.07, spec=0.15, fresnel=0.42)

        # soft pneumatic bellows actuator on the dorsum (MC head -> DIP), outside the skin
        off = [SKIN_R[0] + 0.30, SKIN_R[0] + 0.30, SKIN_R[1] + 0.28, SKIN_R[2] + 0.26]
        g_path = [head - 0.9 * ax_xy + np.array([0, 0, 0.95 + 0.25]),
                  pts[0] + dorsal[0] * off[1],
                  pts[1] + 0.5 * (dorsal[0] + dorsal[1]) * off[2],
                  pts[2] + 0.5 * (dorsal[1] + dorsal[2]) * off[3]]
        dors = [np.array([0, 0, 1.0]), dorsal[0], 0.5 * (dorsal[0] + dorsal[1]), dorsal[1]]
        n_rib = 11
        add(sweep(np.array(g_path), lambda s: 0.36 * (1.0 + 0.20 * np.cos(2 * np.pi * n_rib * s) ** 2) * _cap(s, 8.0),
                  up_fn=lambda s, d=dors: d[min(int(s * 3.0), 3)], nv=22, n_sub=24, flat=0.70, smooth=False),
            COL["actuator"], alpha=0.92, spec=0.75, shin=45)
        A[f"glove_{name}"] = pts[0] + dorsal[0] * (off[1] + 0.25)
        A[f"glove_base_{name}"] = g_path[0]

        # extensor (dorsal) and flexor (palmar) tendons
        ext_path = [(17.5, 0.2 + 0.35 * base[1], 1.55), (22.6, base[1] * 0.85, 0.95), base + (0, 0, 0.42),
                    head + (0, 0, 0.46), pts[1] + dorsal[0] * (radii[0] + 0.12), pts[2] + dorsal[1] * (radii[1] + 0.10)]
        add(sweep(np.array(ext_path, float), lambda s: 0.085, nv=10, n_sub=8), COL["tendon"], spec=0.6, shin=40)
        flx_path = [(17.0, 0.15 + 0.3 * base[1], -1.45), (23.0, base[1] * 0.85, -0.95), base - (0, 0, 0.42),
                    head - (0, 0, 0.46), pts[1] - dorsal[0] * (radii[0] + 0.10), pts[2] - dorsal[1] * (radii[1] + 0.08),
                    pts[3] - dorsal[2] * (radii[2] + 0.04)]
        add(sweep(np.array(flx_path, float), lambda s: 0.08, nv=10, n_sub=8), COL["tendon"], spec=0.6, shin=40)

    # thumb (digit I) bones, skin, thenar/hypothenar muscles
    th = [np.array(p) for p in [(24.8, 1.75, -0.45), (28.2, 2.95, -1.15), (30.3, 3.45, -1.85), (31.7, 3.60, -2.45)]]
    for k, r in enumerate((0.32, 0.27, 0.23)):
        add(tube(th[k], th[k + 1], bone_profile(r, 0.50, 0.40 if k < 2 else 0.05), nu=30, nv=20), COL["bone"])
        if k < 2:
            add(ellipsoid(th[k + 1], (r * 1.25,) * 3, nu=12, nv=16), COL["bone"], spec=0.3)
    add(sweep(np.array([th[0] + (-0.6, -0.4, 0.2), th[1], th[2], th[3]]), lambda s: (0.78 - 0.22 * s) * _cap(s, 6.0) + 0.02,
              nv=26, n_sub=10), COL["skin"], alpha=0.07, spec=0.15, fresnel=0.42)
    add(tube((24.9, 1.55, -0.95), (28.6, 2.55, -1.35), muscle_profile(0.95, 0.45, 0.2, 0.02, 0.98), nu=30, nv=28, flat=0.8),
        MUSCLE_FLX, spec=0.3, shin=14, striate=12)
    add(tube((25.0, -1.35, -0.75), (29.8, -1.95, -0.85), muscle_profile(0.70, 0.45, 0.2, 0.02, 0.98), nu=30, nv=28, flat=0.8),
        MUSCLE_FLX, spec=0.3, shin=14, striate=12)

    # ---------------------------------------------------------------- forearm muscles (belly -> tendon)
    ext = [("ECRL", (4.3, 2.05, 0.85), (21.6, 1.90, 0.60), 0.95), ("ECRB", (4.6, 1.20, 1.35), (21.8, 1.25, 0.90), 0.85),
           ("ED", (4.4, 0.15, 1.55), (19.0, 0.25, 1.20), 1.05), ("EDM", (5.0, -0.85, 1.35), (19.5, -0.95, 1.00), 0.62),
           ("ECU", (4.8, -1.75, 0.75), (21.4, -1.55, 0.45), 0.80)]
    flx = [("FCR", (4.4, 1.40, -1.15), (21.8, 1.35, -0.85), 0.80), ("PL", (5.2, 0.45, -1.65), (21.0, 0.35, -1.10), 0.55),
           ("FDS", (4.2, -0.10, -1.20), (18.6, 0.05, -1.10), 1.15), ("FCU", (4.5, -1.55, -1.00), (22.6, -1.30, -0.75), 0.85)]
    for nm, p0, p1, rm in ext:
        add(tube(p0, p1, muscle_profile(rm, 0.40, 0.07, 0.02, 0.74), nu=60, nv=34, flat=0.78), MUSCLE_EXT,
            spec=0.32, shin=14, striate=18)
    for nm, p0, p1, rm in flx:
        add(tube(p0, p1, muscle_profile(rm, 0.40, 0.07, 0.02, 0.74), nu=60, nv=34, flat=0.78), MUSCLE_FLX,
            spec=0.32, shin=14, striate=18)
    A["extensor"] = np.array([10.5, 0.20, 1.55 + 0.78 * 1.05])
    A["flexor"] = np.array([10.5, 1.40, -1.10 - 0.78 * 0.80])
    # extensor retinaculum (dorsal band at the wrist)
    a_w, b_w = _forearm_skin_ab(21.9)
    add(tube((21.4, 0.15, 0.0), (22.4, 0.15, 0.0), lambda s: (b_w - 0.15) * _cap(s, 12.0),
             width_fn=lambda s: (a_w - 0.15) * _cap(s, 12.0), nu=8, nv=48), COL["retinac"], alpha=0.55, spec=0.2)

    # ---------------------------------------------------------------- skin envelopes (forearm + palm)
    xs = np.linspace(3.6, 23.8, 60)
    v = np.linspace(0, 2 * np.pi, 56)
    ab = np.array([_forearm_skin_ab(x) for x in xs])
    P = np.stack([np.repeat(xs[:, None], len(v), 1),
                  0.15 + ab[:, 0:1] * np.sin(v)[None, :],
                  -0.05 + ab[:, 1:2] * np.cos(v)[None, :]], axis=-1)
    add(P, COL["skin"], alpha=0.06, spec=0.12, fresnel=0.40, fade=(0.0, 0.10))
    palm = tube((23.4, 0.05, -0.05), (33.3, 0.05, 0.05), lambda s: (1.25 - 0.25 * s) * _cap(s, 4.0),
                width_fn=lambda s: (2.15 + 0.6 * np.sin(np.pi * np.clip(s * 0.85, 0, 1))) * _cap(s, 4.0), nu=44, nv=56)
    add(palm, COL["skin"], alpha=0.06, spec=0.12, fresnel=0.40)

    # ---------------------------------------------------------------- glove: plate, strap, manifold, valve
    plate = superellipsoid((28.4, 0.05, 1.32), (4.3, 2.75, 0.16), e=0.30, nu=18, nv=40)
    add(plate, COL["fabric"], alpha=0.55, spec=0.25)
    add(tube((22.6, 0.15, -0.05), (24.0, 0.15, -0.05), lambda s: (b_w + 0.22) * _cap(s, 14.0),
             width_fn=lambda s: (a_w + 0.22) * _cap(s, 14.0), nu=10, nv=56), COL["strap"], alpha=0.95, spec=0.35)
    manifold = np.array([25.2, 0.1, 1.60])
    add(superellipsoid(manifold, (0.9, 1.3, 0.28), e=0.35), COL["valve"], spec=0.6, shin=30)
    for name in DIGITS:
        add(sweep(np.array([manifold + (0.6, 0, 0.05), (manifold + A[f"glove_base_{name}"]) / 2 + (0, 0, 0.35),
                            A[f"glove_base_{name}"]]), lambda s: 0.07, nv=10, n_sub=10), COL["tube"], spec=0.5)
    air = np.array([manifold - (0.6, 0, -0.1), (22.0, 0.6, 2.9), (18.5, 1.3, 3.8), (16.2, 1.6, 4.05)])
    add(sweep(air, lambda s: 0.14, nv=14, n_sub=12), COL["tube"], spec=0.5, shin=30)
    valve = np.array([15.0, 1.65, 4.15])
    add(superellipsoid(valve, (1.25, 0.75, 0.6), e=0.3), COL["valve"], spec=0.7, shin=35)
    add(tube(valve + (1.15, 0, 0), valve + (1.6, 0, 0), lambda s: 0.22 * _cap(s, 8.0), nu=6, nv=18), "#9AA8B6", spec=0.8)
    A["valve"] = valve + (0, 0, 0.6)
    A["manifold"] = manifold + (0, 0, 0.28)

    # ---------------------------------------------------------------- bipolar sEMG sensors (on the skin)
    for i, x in enumerate((9.0, 13.5)):
        a, b = _forearm_skin_ab(x)
        top = np.array([x, 0.25, -0.05 + b + 0.16])
        add(superellipsoid(top, (0.85, 0.55, 0.17), e=0.35, nu=14, nv=26), COL["sensor"], spec=0.55, shin=30)
        add(superellipsoid(top + (0, 0, 0.14), (0.55, 0.32, 0.05), e=0.4, nu=8, nv=18), "#8C969F", spec=0.5)
        add(sweep(np.array([top - (0.85, 0, -0.05), top - (2.2, -0.2, -0.45), top - (4.2, -0.6, -0.55)]),
                  lambda s: 0.06, nv=8, n_sub=10), COL["cable"], spec=0.4)
        bot = np.array([x, 0.85, -0.05 - b - 0.16])
        add(superellipsoid(bot, (0.85, 0.55, 0.17), e=0.35, nu=14, nv=26), COL["sensor"], spec=0.55, shin=30)
        if i == 0:
            A["electrode_top"] = top + (0, 0, 0.2)
            A["electrode_bottom"] = bot - (0, 0, 0.2)

    if mirror:
        flip = np.array([1.0, -1.0, 1.0])
        for s in S:
            s["P"] = s["P"] * flip
        A = {k: v * flip for k, v in A.items()}
    return S, A


# ============================================================================== shading + rendering
def _camera(elev, azim):
    el, az = np.deg2rad(elev), np.deg2rad(azim)
    view = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])      # towards the camera
    fwd = -view
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return view, right, up


def _shade(surf, view, lights):
    P = surf["P"]
    du, dv = np.gradient(P, axis=0), np.gradient(P, axis=1)
    n = np.cross(du, dv)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    ndv = np.sum(n * view, axis=-1)
    n = n * np.sign(ndv + 1e-12)[..., None]
    ndv = np.abs(ndv)
    base = np.array(to_rgb(surf["color"]))
    (lk, ik), (lf, if_), (lr, ir) = lights
    diff = 0.30 + ik * np.clip(n @ lk, 0, 1) + if_ * np.clip(n @ lf, 0, 1)
    h = (lk + view) / np.linalg.norm(lk + view)
    spec = surf["spec"] * np.clip(n @ h, 0, 1) ** surf["shin"]
    rim = ir * (1.0 - ndv) ** 3 * np.clip(n @ lr + 0.4, 0, 1)
    rgb = base * diff[..., None] + (spec + 0.35 * rim)[..., None]
    if surf["striate"]:
        nv = P.shape[1]
        rgb *= (1.0 + 0.07 * np.cos(surf["striate"] * np.linspace(0, 2 * np.pi, nv)))[None, :, None]
    rgb = np.clip(rgb, 0, 1)
    alpha = np.full(P.shape[:2], surf["alpha"])
    if surf["fresnel"]:
        alpha = np.clip(alpha + surf["fresnel"] * (1.0 - ndv) ** 2.2, 0, 1)
    if surf["fade"] is not None:                       # fade the proximal cut of the skin envelope
        s = np.linspace(0, 1, P.shape[0])[:, None]
        alpha = alpha * np.clip((s - surf["fade"][0]) / (surf["fade"][1] - surf["fade"][0]), 0, 1)
    rgba = np.concatenate([rgb, alpha[..., None]], axis=-1)
    quad_c = 0.25 * (rgba[:-1, :-1] + rgba[1:, :-1] + rgba[1:, 1:] + rgba[:-1, 1:])
    a, b, c, d = P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]
    quads = np.stack([a, b, c, d], axis=2).reshape(-1, 4, 3)
    return quads, quad_c.reshape(-1, 4)


def _setup_axes(ax, bb, elev, azim, zoom, focal, shift):
    ctr = bb.mean(axis=0) + np.asarray(shift, float)
    half = (bb[1] - bb[0]).max() / 2.0
    ax.set_xlim(ctr[0] - half, ctr[0] + half)
    ax.set_ylim(ctr[1] - half, ctr[1] + half)
    ax.set_zlim(ctr[2] - half, ctr[2] + half)
    ax.set_box_aspect((1, 1, 1), zoom=zoom)
    ax.set_proj_type("persp", focal_length=focal)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.patch.set_alpha(0.0)


def render_hand_image(width_px: int, height_px: int, elev: float = 20.0, azim: float = -34.0, zoom: float = 1.0,
                      focal: float = 0.5, shift=(0.0, 0.0, 0.0), ss: int = 2, mirror: bool = True,
                      shadow: float = 0.30) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Render the model off-screen; returns an RGB uint8 image (white background) and anchor pixels (x, y_from_top)."""
    surfs, anchors = build_surfaces(mirror)
    view, right, up = _camera(elev, azim)
    lk = 0.55 * view + 0.60 * up - 0.45 * right
    lk /= np.linalg.norm(lk)
    lf = 0.65 * view - 0.10 * up + 0.60 * right
    lf /= np.linalg.norm(lf)
    lr = -0.70 * view + 0.55 * up + 0.30 * right
    lr /= np.linalg.norm(lr)
    lights = ((lk, 0.72), (lf, 0.22), (lr, 0.55))
    quads, cols = zip(*[_shade(s, view, lights) for s in surfs])
    quads, cols = np.concatenate(quads), np.concatenate(cols)
    allp = quads.reshape(-1, 3)
    bb = np.vstack([allp.min(axis=0), allp.max(axis=0)])

    def _draw(polys, fc, scale):
        W, H = int(round(width_px * scale)), int(round(height_px * scale))
        fig = Figure(figsize=(W / 100.0, H / 100.0), dpi=100)
        FigureCanvasAgg(fig)
        fig.patch.set_alpha(0.0)
        ax = fig.add_axes([0, 0, 1, 1], projection="3d")
        _setup_axes(ax, bb, elev, azim, zoom, focal, shift)
        ax.add_collection3d(Poly3DCollection(polys, facecolors=fc, edgecolors="none", linewidths=0.0, antialiased=False))
        fig.canvas.draw()
        return fig, ax, np.asarray(fig.canvas.buffer_rgba()).copy()

    fig, ax, rgba = _draw(quads, cols, ss)
    anchors_px = {}
    for k, p in anchors.items():
        x2, y2, _ = proj3d.proj_transform(p[0], p[1], p[2], ax.get_proj())
        dx, dy = ax.transData.transform((x2, y2))
        anchors_px[k] = np.array([dx / ss, height_px - dy / ss])
    model = Image.fromarray(rgba, "RGBA").convert("RGBa").resize((width_px, height_px), Image.LANCZOS).convert("RGBA")

    out = Image.new("RGBA", (width_px, height_px), (255, 255, 255, 255))
    if shadow > 0:
        z0 = bb[0, 2] - 0.9
        d = np.array([0.18, 0.10, -1.0])
        d /= np.linalg.norm(d)
        t = (z0 - quads[..., 2]) / d[2]
        sh = quads + t[..., None] * d
        _, _, mask = _draw(sh, np.array([[0, 0, 0, 1.0]]), 0.5)
        m = Image.fromarray(mask[..., 3]).resize((width_px, height_px), Image.BILINEAR)
        m = m.filter(ImageFilter.GaussianBlur(radius=max(4, width_px // 90)))
        dark = Image.new("RGBA", (width_px, height_px), (40, 45, 55, 255))
        out = Image.composite(dark, out, m.point(lambda a: int(a * shadow)))
    out = Image.alpha_composite(out, model)
    return np.asarray(out.convert("RGB")), anchors_px
