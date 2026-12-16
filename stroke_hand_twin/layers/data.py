"""Data layer: Figshare trial cache used by screening and decoding."""
from __future__ import annotations

from pathlib import Path

import torch

from stroke_hand_twin.dataset_loader import load_subject_trials_raw


CACHE_VERSION = 2  # repetition-local zero-phase preprocessing and causal missing-value handling


def read_cache(cache_path: Path, causal_emg: bool):
    bundle = torch.load(cache_path, weights_only=False, map_location="cpu")
    if bundle.get("version") != CACHE_VERSION or bundle.get("causal_emg") != causal_emg or not bundle.get("raw_data"):
        raise ValueError(f"Incompatible cache {cache_path}. Rebuild with stage1.")
    return bundle


def load_or_build_cache(figshare_dir: Path, cache_path: Path, causal_emg: bool = True):
    if cache_path.is_file():
        try:
            return read_cache(cache_path, causal_emg)
        except ValueError:
            print(f"Rebuilding incompatible cache {cache_path}", flush=True)
    all_raw, all_meta = {}, {}
    for p in sorted(figshare_dir.glob("*.mat")):
        trs, meta = load_subject_trials_raw(p, use_nonpleg=False, causal_emg=causal_emg)
        all_raw[meta["subject"]] = trs
        all_meta[meta["subject"]] = meta
        if p.stem.startswith("ST"):
            trs_i, meta_i = load_subject_trials_raw(p, use_nonpleg=True, causal_emg=causal_emg)
            all_raw[meta_i["subject"]] = trs_i
            all_meta[meta_i["subject"]] = meta_i
    if not all_raw or not all(all_raw.values()):
        raise ValueError(f"Missing Figshare data or empty subjects in {figshare_dir}. Run stage1.")
    bundle = {"version": CACHE_VERSION, "causal_emg": causal_emg, "raw_data": all_raw, "meta": all_meta}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
    torch.save(bundle, tmp)
    tmp.replace(cache_path)
    return bundle
