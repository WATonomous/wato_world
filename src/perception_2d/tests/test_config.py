"""The shipped configs: perception_2d.wato.yaml is perception_2d.yaml plus the
WATO rig's ego mask."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from wato_perception_2d.config import (
    ComponentConfig,
    MaskRefinementConfig,
    SegmentationConfig,
    load_config,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def test_wato_config_is_the_default_plus_the_ego_mask_and_sam3():
    base = load_config(str(CONFIG_DIR / "perception_2d.yaml")).model_dump()
    wato = load_config(str(CONFIG_DIR / "perception_2d.wato.yaml")).model_dump()
    assert not base["ego_mask"]["polygons"]
    assert wato["ego_mask"]["polygons"]
    assert (base["detection"]["backend"], wato["detection"]["backend"]) == (
        "yolo",
        "sam3",
    )
    del base["ego_mask"], wato["ego_mask"]
    del base["detection"]["backend"], wato["detection"]["backend"]
    assert wato == base


def test_descriptors_are_opt_in():
    # Only tracking's appearance reads them, and it is off by default.
    for cfg in (
        ComponentConfig(),
        load_config(str(CONFIG_DIR / "perception_2d.yaml")),
        load_config(str(CONFIG_DIR / "perception_2d.wato.yaml")),
    ):
        assert not cfg.embeddings.enabled
        assert cfg.embeddings.every_k_frames == 1  # what `embed` runs with


def test_invalid_correction_range_is_rejected():
    with pytest.raises(ValidationError, match="must be below"):
        MaskRefinementConfig(correction_min_mask_iou=0.9, correction_below_mask_iou=0.5)


def test_mask_backend_is_explicit_and_validated():
    assert SegmentationConfig().backend == "dam4sam"
    assert SegmentationConfig(backend="sam2").backend == "sam2"
    with pytest.raises(ValidationError):
        SegmentationConfig(backend="dam4san")


@pytest.mark.parametrize(
    "path", sorted(CONFIG_DIR.glob("*.yaml")), ids=lambda p: p.name
)
def test_shipped_configs_load(path):
    load_config(str(path))


@pytest.mark.parametrize(
    "block",
    [
        None,
        "discovery",
        "detection",
        "segmentation",
        "tracking",
        "depth",
        "embeddings",
    ],
)
def test_a_misspelled_setting_stops_with_its_name(tmp_path, block):
    setting = {"modle": 1}
    path = tmp_path / "perception_2d.yaml"
    path.write_text(yaml.safe_dump({block: setting} if block else setting))
    with pytest.raises(ValidationError, match="modle"):
        load_config(str(path))
