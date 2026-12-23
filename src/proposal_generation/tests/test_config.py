from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from wato_proposal_generation.config import (
    LiftedConfig,
    ScanRefinementConfig,
    VerificationConfig,
    load_config,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def test_shipped_configs_load():
    for path in CONFIG_DIR.glob("*.yaml"):
        load_config(str(path))


def test_wato_profile_is_the_default_with_the_rigs_canonical_lidar():
    """WATO uses the centre LiDAR, enables supplemental BEVFusion proposals and
    verifies on CPD's multi-frame clustering (n = 5)."""
    default = load_config(str(CONFIG_DIR / "proposal_generation.yaml")).model_dump()
    wato = load_config(str(CONFIG_DIR / "proposal_generation.wato.yaml")).model_dump()
    assert wato["frames"]["canonical_lidar"] == "lidar_cc"
    assert default["frames"]["canonical_lidar"] is None
    wato["frames"]["canonical_lidar"] = None
    assert wato["fusion_detector"]["enabled"] is True
    assert default["fusion_detector"]["enabled"] is False
    wato["fusion_detector"]["enabled"] = False
    assert wato["lifted"]["verification"]["aggregate_frames"] == 5
    assert default["lifted"]["verification"]["aggregate_frames"] == 0
    wato["lifted"]["verification"]["aggregate_frames"] = 0
    assert wato["size_gate"]["max_ratio"] == 1.5
    assert wato == default


@pytest.mark.parametrize(
    "changes",
    [
        {"radii_m": ()},
        {"radii_m": (0,)},
        {"radii_m": (-1,)},
        {"radii_m": (float("nan"),)},
        {"radii_m": (float("inf"),)},
        {"min_samples": 0},
        {"min_iou": -0.1},
        {"min_iou": 1.1},
    ],
)
def test_invalid_refinement_settings_fail(changes):
    with pytest.raises(ValidationError):
        ScanRefinementConfig(**changes)


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_coverage_thresholds_fail(threshold):
    with pytest.raises(ValidationError):
        LiftedConfig(max_support_iom=threshold)


@pytest.mark.parametrize("field", ["min_iou", "min_containment"])
@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan")])
def test_invalid_verification_thresholds_fail(field, value):
    with pytest.raises(ValidationError):
        VerificationConfig(**{field: value})


def test_verification_ships_on_with_sal_and_fgr_thresholds():
    cfg = VerificationConfig()
    assert (cfg.enabled, cfg.min_iou, cfg.min_containment) == (True, 0.5, 0.8)


def test_masks_are_asked_by_default_in_every_config():
    for path in sorted(CONFIG_DIR.glob("*.yaml")):
        assert load_config(str(path)).lifted.verification.min_mask_iou == 0.5


def test_multi_frame_verification_defaults_off_and_combines_with_any_support():
    assert VerificationConfig().aggregate_frames == 0
    # CPD's voxel sampling of the pooled frames
    assert VerificationConfig().aggregate_voxel_m == 0.1
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            VerificationConfig(aggregate_voxel_m=bad)
    with pytest.raises(ValidationError):
        VerificationConfig(aggregate_frames=-1)
    # SAL refines on a one-scan bank of its own beside the pooled one.
    for method in ("scan_clusters", "verified_clusters", "largest_group"):
        ok = LiftedConfig(support_method=method, verification={"aggregate_frames": 5})
        assert ok.verification.aggregate_frames == 5
