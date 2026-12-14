"""Recompute statistics that do not require retraining the neural decoders."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stroke_hand_twin.layers.decoding import stratified_hybrid_contrasts
from stroke_hand_twin.neuromechanical_model import _exact_spearman_p, _holm_values
from stroke_hand_twin.trait_state_observability import summarize_figshare_subject_level

RES = ROOT / "results"


def main() -> None:
    trials = pd.read_csv(RES / "module1_figshare_trial_features.csv")
    summary, _ = summarize_figshare_subject_level(trials)
    summary.to_csv(RES / "module1_figshare_cross_cohort.csv", index=False)

    meta_path = RES / "module1_summary.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["physiomio_rho_p_treats_sessions_as_independent"] = True
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    biomarkers = ["alpha_ext", "beta_coact", "gamma_spast", "K_pass"]
    bio = pd.read_csv(RES / "module2_4d_biomarkers.csv")
    stroke = bio[bio["group"] == "Stroke_Paretic"]
    validity = pd.read_csv(RES / "module2_4d_construct_validity.csv")
    exact = [_exact_spearman_p(stroke[name].to_numpy(), stroke["L_CA"].to_numpy()) for name in biomarkers]
    validity["spearman_p_L_CA_stroke_exact"] = exact
    validity["spearman_p_L_CA_stroke_holm"] = _holm_values(exact)
    validity.to_csv(RES / "module2_4d_construct_validity.csv", index=False)

    loro = pd.read_csv(RES / "module2_loro_per_seed.csv")
    stratified_hybrid_contrasts(loro).to_csv(RES / "module2_loro_stratified.csv", index=False)

    coverage = {}
    for stem in ("module2_offline_filtfilt", "module2_blind_no_theta0"):
        summary_models = set(pd.read_csv(RES / f"{stem}_summary.csv")["model"])
        seed_models = set(pd.read_csv(RES / f"{stem}_per_seed.csv")["model"])
        coverage[stem] = {
            "summary_models": sorted(summary_models),
            "per_seed_models": sorted(seed_models),
            "missing_per_seed_models": sorted(summary_models - seed_models),
        }
    (RES / "module2_sensitivity_coverage.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")
    print("Refreshed recorded statistics")


if __name__ == "__main__":
    main()
