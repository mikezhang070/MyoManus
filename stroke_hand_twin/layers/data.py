"""Data layer: Figshare trial cache used by screening and decoding."""
from __future__ import annotations

from pathlib import Path

import torch

from stroke_hand_twin.dataset_loader import load_subject_trials_raw


def load_or_build_cache(figshare_dir: Path, cache_path: Path, causal_emg: bool = True):
    if cache_path.is_file():
        return torch.load(cache_path, weights_only=False)
    all_raw, all_meta = {}, {}
    for p in sorted(figshare_dir.glob("*.mat")):
        trs, meta = load_subject_trials_raw(p, use_nonpleg=False, causal_emg=causal_emg)
        all_raw[meta["subject"]] = trs
        all_meta[meta["subject"]] = meta
        if p.stem.startswith("ST"):
            trs_i, meta_i = load_subject_trials_raw(p, use_nonpleg=True, causal_emg=causal_emg)
            all_raw[meta_i["subject"]] = trs_i
            all_meta[meta_i["subject"]] = meta_i
    bundle = {"raw_data": all_raw, "meta": all_meta}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, cache_path)
    return bundle
