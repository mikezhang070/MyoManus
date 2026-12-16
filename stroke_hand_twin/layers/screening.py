"""Screening layer: Module 1 trait–state tables and the 4D biomarker anchor."""
from __future__ import annotations

import json
import time
from pathlib import Path

from stroke_hand_twin.dataset_loader import download_figshare_lucchetti2025, fit_apply_train_only_scaling
from stroke_hand_twin.layers.data import load_or_build_cache
from stroke_hand_twin.neuromechanical_model import (
    anchor_4d_biomarkers,
    extract_raw_limb_physiology,
    fit_physics_core_convex,
    validate_4d_biomarker_construct_validity,
)
from stroke_hand_twin.trait_state_observability import run_figshare_cross_cohort_observability, stage_verified_physiomio_tables


def run_stage1(figshare_dir: Path, physiomio_dir: Path, res_dir: Path, causal_cache_path: Path, offline_cache_path: Path) -> None:
    t0 = time.perf_counter()
    res_dir.mkdir(parents=True, exist_ok=True)
    download_figshare_lucchetti2025(figshare_dir)
    stage_verified_physiomio_tables(physiomio_dir, res_dir)
    m1_meta = run_figshare_cross_cohort_observability(figshare_dir, res_dir)

    # Build BOTH online causal sosfilt cache (MAINLINE) and offline filtfilt cache (sensitivity)
    load_or_build_cache(figshare_dir, offline_cache_path, causal_emg=False)
    bundle = load_or_build_cache(figshare_dir, causal_cache_path, causal_emg=True)
    all_raw, all_meta = bundle["raw_data"], bundle["meta"]

    counts_by_group: dict[str, int] = {}
    for sid, trs in all_raw.items():
        grp = str(all_meta[sid]["group"])
        counts_by_group[grp] = counts_by_group.get(grp, 0) + len(trs)
    m1_path = res_dir / "module1_summary.json"
    m1_meta["figshare_trial_counts_by_group"] = counts_by_group
    m1_path.write_text(json.dumps(m1_meta, indent=2), encoding="utf-8")
    print("Module 1 Summary:", json.dumps(m1_meta, indent=2), flush=True)

    raw_rows = []
    for sid in sorted(all_raw.keys()):
        tr_raw = [t for t in all_raw[sid] if t["rep_idx"] <= 3]
        tr_s, _, _ = fit_apply_train_only_scaling(tr_raw, tr_raw)
        phys_p = fit_physics_core_convex(tr_s)
        raw_rows.append(extract_raw_limb_physiology(tr_s, phys_p, all_meta[sid]))
    bio_df = anchor_4d_biomarkers(raw_rows)
    bio_df.to_csv(res_dir / "module2_4d_biomarkers.csv", index=False)

    val_df = validate_4d_biomarker_construct_validity(all_raw, all_meta, bio_df)
    val_df.to_csv(res_dir / "module2_4d_construct_validity.csv", index=False)
    print("\n4D Surrogate Biomarker Construct Validity (Within-Group & Pooled ICC):")
    print(val_df[["biomarker", "split_half_ICC1_healthy", "split_half_ICC1_stroke", "split_half_ICC1", "cliffs_delta", "mannwhitney_p", "spearman_rho_L_CA", "spearman_rho_L_CA_stroke"]].to_string(index=False))
    print(f"Stage 1 completed in {time.perf_counter() - t0:.1f}s")
