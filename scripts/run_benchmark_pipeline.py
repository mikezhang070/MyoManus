"""Thin command-line runner. Scientific work lives in stroke_hand_twin.layers.

Stages and output files match the previous single-file runner:
  --stage stage1     : screening layer (PhysioMio, Figshare observability, 4D biomarkers, both EMG caches)
  --stage stage2a    : decoding layer, fixed temporal hold-out
  --stage stage2b    : decoding layer, ablation
  --stage stage2c_p1 : decoding layer, LOTO part 1
  --stage stage2c_p2 : decoding layer, LOTO part 2
  --stage stage2d    : decoding layer, offline / blind / latency sensitivities
  --stage stage3     : control layer (matched protocols, mismatch, slacking)
  --stage stage4     : figures Fig 2-10 and Fig S1-S6
"""
from __future__ import annotations

import argparse
import gc
import torch
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from stroke_hand_twin.layers import (
    run_stage1,
    run_stage2a,
    run_stage2b,
    run_stage2c_part1,
    run_stage2c_part2,
    run_stage2d_sensitivity,
    run_stage3,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["stage1", "stage2a", "stage2b", "stage2c_p1", "stage2c_p2", "stage2d", "stage3", "stage4", "all"])
    ap.add_argument("--figshare-dir", default=str(ROOT / "data" / "figshare_lucchetti2025"))
    ap.add_argument("--physiomio-dir", default=str(ROOT / "data" / "physiomio"))
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    ap.add_argument("--figures-dir", default=str(ROOT / "figures"))
    ap.add_argument("--causal-cache-path", default=str(ROOT / "cache" / "cache_figshare_causal_sosfilt_25hz.pt"))
    ap.add_argument("--offline-cache-path", default=str(ROOT / "cache" / "cache_figshare_offline_filtfilt_25hz.pt"))
    args = ap.parse_args()

    fdir, pdir, rdir, figdir, ccpath, ocpath = (
        Path(args.figshare_dir), Path(args.physiomio_dir), Path(args.results_dir),
        Path(args.figures_dir), Path(args.causal_cache_path), Path(args.offline_cache_path),
    )
    rdir.mkdir(parents=True, exist_ok=True); figdir.mkdir(parents=True, exist_ok=True)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if ccpath.resolve() == ocpath.resolve():
        ap.error("Causal and offline caches must have different paths")

    def figures():
        from generate_figures import generate_all_figures
        generate_all_figures(rdir, figdir)

    stages = {
        "stage1": (run_stage1, (fdir, pdir, rdir, ccpath, ocpath)),
        "stage2a": (run_stage2a, (ccpath, rdir)),
        "stage2b": (run_stage2b, (ccpath, rdir)),
        "stage2c_p1": (run_stage2c_part1, (ccpath, rdir)),
        "stage2c_p2": (run_stage2c_part2, (ccpath, rdir)),
        "stage2d": (run_stage2d_sensitivity, (fdir, rdir, ccpath, ocpath)),
        "stage3": (run_stage3, (rdir,)),
        "stage4": (figures, ()),
    }
    for name, (run, params) in stages.items():
        if args.stage not in (name, "all"):
            continue
        print(f"Starting {name}", flush=True)
        try:
            run(*params)
        finally:
            gc.collect()
            if torch.cuda.is_initialized():
                print(f"{name} CUDA peak allocated {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB", flush=True)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            sys.stdout.flush()


if __name__ == "__main__":
    main()
