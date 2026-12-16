"""MyoManus post-stroke hand digital twin."""

__version__ = "1.0.0"

# Stable artifact key for existing CSV and JSON consumers.
MYOMANUS_KEY = "Hybrid_PINN_NMS"

from .dataset_loader import (
    ANGLE_NAMES,
    EMG_NAMES,
    FS_SIM,
    buchanan_activation,
    download_figshare_lucchetti2025,
    fit_apply_train_only_scaling,
    load_subject_trials_raw,
)
from .neuromechanical_model import (
    anchor_4d_biomarkers,
    extract_raw_limb_physiology,
    fit_physics_core_convex,
    simulate_physics_batch,
    validate_4d_biomarker_construct_validity,
)

__all__ = [
    "ANGLE_NAMES",
    "EMG_NAMES",
    "FS_SIM",
    "buchanan_activation",
    "download_figshare_lucchetti2025",
    "fit_apply_train_only_scaling",
    "load_subject_trials_raw",
    "anchor_4d_biomarkers",
    "extract_raw_limb_physiology",
    "fit_physics_core_convex",
    "simulate_physics_batch",
    "validate_4d_biomarker_construct_validity",
]
