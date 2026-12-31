"""The shipped configs load, and the WATO one differs only where the rig does."""

from __future__ import annotations

from pathlib import Path

from wato_label_refinement import noise
from wato_label_refinement.config import ComponentConfig, load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def test_shipped_configs_load():
    for name in ("label_refinement.yaml", "label_refinement.wato.yaml"):
        load_config(str(CONFIG_DIR / name))


def test_wato_profile_is_the_default_with_the_rigs_canonical_lidar():
    default = load_config(str(CONFIG_DIR / "label_refinement.yaml"))
    wato = load_config(str(CONFIG_DIR / "label_refinement.wato.yaml"))
    assert wato.frames.canonical_lidar == "lidar_cc"
    assert wato.estimate.enabled and not default.estimate.enabled
    same = {"frames": default.frames, "estimate": default.estimate}
    assert wato.model_copy(update=same) == default
    assert default == ComponentConfig()


def test_slf_is_off_until_its_acceptance_test_ranks_true_boxes_first():
    for name in ("label_refinement.yaml", "label_refinement.wato.yaml"):
        assert not load_config(str(CONFIG_DIR / name)).slf.enabled
    on = ComponentConfig.model_validate({"slf": {"enabled": True}})
    assert on.slf.enabled and on.slf.classes


def test_the_wato_profile_ships_its_noise():
    noise.load(
        load_config(str(CONFIG_DIR / "label_refinement.wato.yaml")).estimate.noise
    )
