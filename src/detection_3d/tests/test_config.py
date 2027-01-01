from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from wato_common import made_from
from wato_detection_3d.config import MODEL_FILES, ComponentConfig, load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
POINTS = {"sensor_model": {"profile": "hdl32e"}}


def test_shipped_configs_load():
    for path in CONFIG_DIR.glob("*.yaml"):
        load_config(str(path))


def test_wato_profile_is_the_default_with_the_rigs_lidar_frame_and_cameras():
    """lidar_preprocessing.wato.yaml groups frames on lidar_cc; WATO has no
    LIDAR_TOP, so the model's frame is rebuilt and the shared encoder is
    specialized for all eight top cameras."""
    default = load_config(str(CONFIG_DIR / "detection_3d.yaml")).model_dump()
    wato = load_config(str(CONFIG_DIR / "detection_3d.wato.yaml")).model_dump()
    assert wato["frames"]["canonical_lidar"] == "lidar_cc"
    assert wato["input_frame"]["kind"] == "nuscenes_lidar"
    assert default["input_frame"]["kind"] == "sensor"
    assert wato["cameras"] == [
        "PANO_NN",
        "PANO_NE",
        "PANO_EE",
        "PANO_SE",
        "PANO_SS",
        "PANO_SW",
        "PANO_WW",
        "PANO_NW",
    ]
    assert wato["model"]["num_cameras"] == 8
    assert wato["points"]["lidars"] == ["lidar_cc"]
    for key in ("frames", "input_frame", "cameras", "model", "points"):
        wato[key] = default[key]
    assert wato == default


def test_wato_vls128_profile_is_the_wato_profile_with_five_thinned_sweeps():
    """Its scanner is another, and two whole sweeps of it pass the engine's 300k
    point budget: every 4th ring is the training scanner's 32."""
    wato = load_config(str(CONFIG_DIR / "detection_3d.wato.yaml")).model_dump()
    vls = load_config(str(CONFIG_DIR / "detection_3d.wato_vls128.yaml")).model_dump()
    assert wato["points"]["past_sweeps"] == 9
    assert vls["points"]["past_sweeps"] == 4
    assert vls["points"]["every_nth_ring"] == 4
    assert vls["points"]["past_every_nth_ring"] is None
    wato["points"]["past_sweeps"] = 4
    wato["points"]["every_nth_ring"] = 4
    assert wato["points"]["sensor_model"]["profile"] == "vlp32c"
    assert vls["points"]["sensor_model"]["profile"] == "vls128"
    wato["points"]["sensor_model"] = vls["points"]["sensor_model"]
    assert vls == wato


@pytest.mark.parametrize("name", ["detection_3d.wato", "detection_3d.wato_6cam"])
def test_the_vlp32c_profiles_feed_ten_whole_sweeps(name):
    """They fit the budget (~180k points), so nothing is thinned."""
    points = load_config(str(CONFIG_DIR / f"{name}.yaml")).points
    assert points.sensor_model.profile == "vlp32c"
    assert points.past_sweeps == 9
    assert points.max_time_lag_s == 0.5
    assert points.every_nth_ring == 1
    assert points.past_every_nth_ring is None


def test_vls128_detections_of_one_whole_sweep_are_remade():
    now = made_from.Recipe.of(
        load_config(str(CONFIG_DIR / "detection_3d.wato_vls128.yaml")), {}
    )
    before = {k: v for k, v in now.settings.items() if "nth_ring" not in k}
    before["points.past_sweeps"] = 0
    changed = made_from._differences({"settings": before, "inputs": {}}, now)
    assert len(changed) == 2
    assert any("past_sweeps" in c for c in changed)
    assert any("every_nth_ring" in c for c in changed)


def test_only_the_vls128_profile_thins_its_sweeps():
    """And the others' detections made before the setting existed are not remade
    for it."""
    others = set(CONFIG_DIR.glob("*.yaml")) - {
        CONFIG_DIR / "detection_3d.wato_vls128.yaml"
    }
    assert len(others) == 3
    for path in others:
        cfg = load_config(str(path))
        assert cfg.points.every_nth_ring == 1
        assert cfg.points.past_every_nth_ring is None
        now = made_from.Recipe.of(cfg, {})
        before = {k: v for k, v in now.settings.items() if "nth_ring" not in k}
        assert len(before) < len(now.settings)
        assert made_from._differences({"settings": before, "inputs": {}}, now) == []


def test_every_model_file_is_pinned():
    with pytest.raises(ValidationError, match="must pin"):
        ComponentConfig.model_validate(
            {
                "model": {"sha256": {MODEL_FILES[0]: "0" * 64}},
                "points": POINTS,
                "cameras": list("abcdef"),
            }
        )


def test_the_model_takes_six_distinct_cameras():
    model = {"sha256": {f: "0" * 64 for f in MODEL_FILES}}
    for cameras in (list("abcde"), list("abcdea")):
        with pytest.raises(ValidationError, match="distinct cameras"):
            ComponentConfig.model_validate(
                {"model": model, "points": POINTS, "cameras": cameras}
            )


def test_a_config_has_to_name_its_scanner():
    """Left out, WATO's brightness would reach the model on the wrong scale and
    every score would drop without an error."""
    model = {"sha256": {f: "0" * 64 for f in MODEL_FILES}}
    with pytest.raises(ValidationError, match="points"):
        ComponentConfig.model_validate({"model": model, "cameras": list("abcdef")})
    scanner = {
        p.name: load_config(str(p)).points.sensor_model.profile
        for p in CONFIG_DIR.glob("*.yaml")
    }
    assert scanner == {
        "detection_3d.yaml": "hdl32e",
        "detection_3d.wato.yaml": "vlp32c",
        "detection_3d.wato_6cam.yaml": "vlp32c",
        "detection_3d.wato_vls128.yaml": "vls128",
    }


@pytest.mark.parametrize(
    "name, stale", [("detection_3d", False), ("detection_3d.wato", True)]
)
def test_detections_made_before_the_brightness_curve_are_remade(name, stale):
    """Their record doesn't know the setting. WATO's were read on the wrong
    scale; nuScenes' come out the same."""
    now = made_from.Recipe.of(load_config(str(CONFIG_DIR / f"{name}.yaml")), {})
    before = {k: v for k, v in now.settings.items() if "sensor_model" not in k}
    changed = made_from._differences({"settings": before, "inputs": {}}, now)
    assert changed == (
        ["points.sensor_model.profile was unset, is now 'vlp32c'"] if stale else []
    )
