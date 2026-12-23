"""Tests for the sensor model — the single source of every derived constant.

These guard the property the whole config reduction rests on: picking a
scanner is enough. If a profile can be selected but yields nonsense geometry,
or if two profiles disagree on the decision rule, then the YAML would have to
compensate — which is exactly the situation this replaced.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from wato_lidar_preprocessing.config import ComponentConfig, load_config
from wato_lidar_preprocessing.iwu import image_geometry
from wato_lidar_preprocessing.sensor_model import (
    available_profiles,
    get_sensor_model,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


@pytest.mark.parametrize("profile", available_profiles())
def test_profile_datasheet_fields_are_physical(profile):
    """Every profile states a usable scanner, not a placeholder."""
    sm = get_sensor_model(profile)
    assert sm.beams > 0
    assert sm.fov_up_deg > sm.fov_down_deg
    assert sm.range_sigma_m > 0
    assert sm.beam_divergence_rad > 0
    assert sm.max_range_m > 0
    assert sm.sweep_duration_ms > 0
    assert sm.intensity_scale > 0
    assert sm.rotation_dir in ("cw", "ccw")


@pytest.mark.parametrize("profile", available_profiles())
def test_derived_log_odds_constants_are_ordered(profile):
    """An endpoint hit must outweigh a single pass-through, and the decision
    thresholds must sit either side of 0.5, symmetric about it."""
    sm = get_sensor_model(profile)
    assert sm.l_occ > sm.l_free > 0
    assert 0 < sm.p_dynamic_threshold < 0.5 < sm.p_static_threshold < 1
    assert sm.p_static_threshold + sm.p_dynamic_threshold == pytest.approx(1.0)


def test_decision_rule_is_the_same_across_profiles():
    """Profiles differ in geometry, never in what counts as static or dynamic.

    classify reads the chunk-level thresholds from the rig's default profile,
    so a mixed rig must not end up judging one scanner's returns by a
    different rule than another's.
    """
    models = [get_sensor_model(p) for p in available_profiles()]
    assert len({m.p_static_threshold for m in models}) == 1
    assert len({m.p_dynamic_threshold for m in models}) == 1
    assert len({m.l_occ for m in models}) == 1
    assert len({m.l_free for m in models}) == 1


def test_unknown_profile_names_the_valid_ones():
    with pytest.raises(ValueError, match="valid:"):
        get_sensor_model("velodyne_vlp")  # the pre-split name


def test_per_lidar_profiles_resolve_and_fall_back():
    cfg = ComponentConfig(
        sensor_model={
            "profile": "vlp32c",
            "per_lidar": {"lidar_ne": "vlp16", "lidar_nw": "vlp16"},
        }
    )
    assert cfg.build_sensor_model("lidar_ne").beams == 16
    assert cfg.build_sensor_model("lidar_nw").beams == 16
    # Unlisted lidars — and the chunk-level call with no lidar at all — take
    # the rig default.
    assert cfg.build_sensor_model("lidar_cc").beams == 32
    assert cfg.build_sensor_model().name == "vlp32c"


def test_per_lidar_unknown_profile_is_rejected_by_name():
    with pytest.raises(ValidationError, match="lidar_ne"):
        ComponentConfig(sensor_model={"per_lidar": {"lidar_ne": "vlp99"}})


# ---------------------------------------------------------------------------
# VLS-128 (WATO centre scanner from 2026-11-24)
# ---------------------------------------------------------------------------
def test_vls128_follows_the_datasheet_and_the_measured_cloud():
    """Alpha Prime datasheet 63-9679 Rev-1, and pano_lidar_cc_20261124_124947_2:
    clouds of 1878 firings every 103.81 ms, 600 rpm, 0.2 deg azimuth at 10 Hz."""
    sm = get_sensor_model("vls128")
    assert (sm.beams, sm.fov_up_deg, sm.fov_down_deg) == (128, 15.0, -25.0)
    assert sm.range_sigma_m == pytest.approx(0.03)  # +/- 3 cm typical
    assert sm.sweep_rate_hz == pytest.approx(10.0)  # 600 rpm
    # Datasheet: 0.1-0.4 deg across 5-20 Hz, so 0.2 deg at 10 Hz.
    assert sm.azimuth_res_deg == pytest.approx(0.2, abs=0.005)
    assert sm.azimuth_columns == 1808
    # The measured firing cycle: 103.81 ms between clouds / 1878 firings.
    assert sm.firing_cycle_us == pytest.approx(103.81e3 / 1878, rel=1e-3)
    assert sm.rotation_dir == "cw"


def test_vls128_leaves_the_decision_rule_to_the_shared_constants():
    """A scanner switch is geometry only (also covered for every profile above)."""
    vlp, vls = get_sensor_model("vlp32c"), get_sensor_model("vls128")
    assert (vls.l_occ, vls.l_free) == (vlp.l_occ, vlp.l_free)
    assert vls.max_range_m == vlp.max_range_m  # the usable guard, not the 245 m spec
    assert vls.beam_divergence_rad == vlp.beam_divergence_rad  # none on the datasheet


def test_vls128_iwu_range_image_is_the_scanners_native_step():
    # 40 deg over 127 steps is 0.315 deg (the channels near the horizon are
    # closer, 0.11 deg, as the VLP-32C's are); the width is the 0.2 deg step.
    assert image_geometry(get_sensor_model("vls128")) == (572, 1808)


@pytest.mark.parametrize(
    "name", ["lidar_preprocessing.wato_vls128.yaml", "lidar_preprocessing.wato.yaml"]
)
def test_wato_profiles_name_their_scanner(name):
    cfg = load_config(str(CONFIG_DIR / name))
    expected = "vls128" if "vls128" in name else "vlp32c"
    assert cfg.build_sensor_model().name == expected
    assert cfg.build_sensor_model("lidar_cc").name == expected
    assert cfg.frame_sync.canonical_lidar == "lidar_cc"


def test_wato_vls128_profile_is_the_wato_profile_with_the_other_scanner():
    wato = load_config(str(CONFIG_DIR / "lidar_preprocessing.wato.yaml")).model_dump()
    vls = load_config(
        str(CONFIG_DIR / "lidar_preprocessing.wato_vls128.yaml")
    ).model_dump()
    assert wato["sensor_model"]["profile"] == "vlp32c"
    # Patchwork's 128-beam config (ouster128.yaml) where Patchwork++ has the
    # parameter, Patchwork++ v1.0.4's defaults for its vertical-plane pass,
    # and the rig's mount height.
    assert vls["patchwork"] == {
        "sensor_height": 2.11,
        "num_iter": 3,
        "num_lpr": 20,
        "num_min_pts": 10,
        "th_seeds": 0.3,
        "th_dist": 0.125,
        "th_seeds_v": 0.25,
        "th_dist_v": 0.1,
        "max_range": 80.0,
        "min_range": 2.7,
        "uprightness_thr": 0.707,
        "adaptive_seed_selection_margin": -1.1,
        "enable_RNR": False,
        "verbose": False,
        "ground_cell_size_m": 0.25,
    }
    for d in (wato, vls):
        del d["sensor_model"]
        del d["patchwork"]
    assert vls == wato
