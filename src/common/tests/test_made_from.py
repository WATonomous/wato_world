"""Outputs are reused only when a run would make them from the same settings
and inputs (wato_common.made_from)."""

from __future__ import annotations

import json
import os

import pytest
from pydantic import BaseModel, Field

from wato_common import made_from, manifest
from wato_common.artifact_store import chunk_root, local_path

BAG, CHUNK = "b", "0000"


class Extra(BaseModel):
    enabled: bool = False
    strength: float = 1.0


class Config(BaseModel):
    radius: float = 2.0
    workers: int = 1
    classes: tuple[str, ...] = ("car",)
    extra: Extra = Field(default_factory=Extra)


@pytest.fixture(autouse=True)
def artifact_root(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT_URI", f"file://{tmp_path}")
    return tmp_path


def _recipe(cfg=None, **inputs):
    return made_from.Recipe.of(cfg or Config(), inputs, ignore=("workers",))


def _write(component="tracking", made=None, inputs=None, keep=(), **extra):
    record = {} if made is None else made_from.record(component, BAG, CHUNK, made, keep)
    manifest.write(
        component=component,
        bag_id=BAG,
        chunk_id=CHUNK,
        inputs=inputs,
        extra={**record, **extra},
        filename=manifest.component_manifest_name(component),
    )


def _made(recipe, component="tracking"):
    _write(component, {made_from.OUTPUTS: recipe})


def _check(recipe, component="tracking"):
    made_from.check(component, BAG, CHUNK, {made_from.OUTPUTS: recipe})


def _file(name, text):
    path = os.path.join(local_path(chunk_root(BAG, CHUNK)), name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return f"file://{path}"


def test_the_same_settings_and_inputs_pass():
    _made(_recipe(lidar="run1"))
    _check(_recipe(lidar="run1"))


def test_a_changed_setting_is_named_with_the_command_that_remakes_it():
    _made(_recipe())
    with pytest.raises(made_from.OutdatedOutputsError) as err:
        _check(_recipe(Config(radius=3.0)))
    said = str(err.value)
    assert "radius was 2.0, is now 3.0" in said and f"chunk {CHUNK}" in said
    assert f"--bag {BAG}" in said and "--force tracking" in said


@pytest.mark.parametrize(
    "cfg", [Config(workers=8), Config(extra=Extra(strength=9.0)), Config(radius=2)]
)
def test_a_setting_that_cannot_change_the_output_is_not_a_difference(cfg):
    """An ignored one, one inside a block that is off, one spelled otherwise."""
    _made(_recipe())
    _check(_recipe(cfg))


def test_switching_a_block_on_or_off_is_a_difference():
    _made(_recipe())
    on = _recipe(Config(extra=Extra(enabled=True)))
    with pytest.raises(made_from.OutdatedOutputsError, match="extra.enabled"):
        _check(on)
    _made(on)
    with pytest.raises(made_from.OutdatedOutputsError, match="extra.enabled"):
        _check(_recipe())


def test_a_setting_added_since_counts_only_off_its_default():
    class Older(BaseModel):
        workers: int = 1
        classes: tuple[str, ...] = ("car",)
        extra: Extra = Field(default_factory=Extra)

    _made(_recipe(Older()))
    _check(_recipe())
    with pytest.raises(made_from.OutdatedOutputsError, match="radius was unset"):
        _check(_recipe(Config(radius=3.0)))


def test_a_changed_input_is_named():
    uri = _file("in.json", "1")
    _made(_recipe(poses=made_from.file_id(uri)))
    os.utime(local_path(uri), (0, 0))
    _check(_recipe(poses=made_from.file_id(uri)))  # content, not time
    _file("in.json", "2")
    with pytest.raises(made_from.OutdatedOutputsError, match="input poses has changed"):
        _check(_recipe(poses=made_from.file_id(uri)))


def test_an_upstream_rerun_changes_its_run_but_a_rewritten_manifest_does_not():
    """Step F rewrites lidar_preprocessing's manifest after its readers ran."""
    up = "lidar_preprocessing"
    _write(up, {made_from.OUTPUTS: _recipe()})
    run = made_from.run_of(up, BAG, CHUNK)
    _write(up, {"proposals": _recipe()}, keep=[made_from.OUTPUTS])
    assert made_from.run_of(up, BAG, CHUNK) == run
    proposals = made_from.run_of(up, BAG, CHUNK, "proposals")
    assert proposals != run
    _write(up, {made_from.OUTPUTS: _recipe()})
    assert made_from.run_of(up, BAG, CHUNK) != run


def test_an_interrupted_remake_belongs_to_no_run():
    _made(_recipe())
    made_from.begin("tracking", BAG, CHUNK)
    with pytest.raises(made_from.OutdatedOutputsError, match="mixes two runs"):
        _check(_recipe())
    with pytest.raises(made_from.OutdatedOutputsError, match="mixes two runs"):
        made_from.run_of("tracking", BAG, CHUNK)
    with pytest.raises(made_from.OutdatedOutputsError, match="mixes two runs"):
        made_from.accept("tracking", BAG, CHUNK, {made_from.OUTPUTS: _recipe()})


def test_outputs_older_than_the_record_are_kept_once_accepted():
    _write(inputs={"poses": _file("poses", "1")})
    with pytest.raises(made_from.OutdatedOutputsError, match="--accept-existing"):
        _check(_recipe())
    before = made_from.run_of("tracking", BAG, CHUNK)
    made_from.accept("tracking", BAG, CHUNK, {made_from.OUTPUTS: _recipe()})
    _check(_recipe())
    # What was made from them meanwhile stays valid.
    assert made_from.run_of("tracking", BAG, CHUNK) == before
    # And from then on a change is a change, which accepting doesn't wave through.
    other = _recipe(Config(radius=3.0))
    with pytest.raises(made_from.OutdatedOutputsError, match="radius"):
        _check(other)
    with pytest.raises(made_from.OutdatedOutputsError, match="radius"):
        made_from.accept("tracking", BAG, CHUNK, {made_from.OUTPUTS: other})


def test_accepting_refuses_what_the_old_manifest_contradicts():
    _write(inputs={"poses": _file("poses", "1")})
    _file("poses", "2")
    with pytest.raises(made_from.OutdatedOutputsError, match="poses has changed"):
        made_from.accept("tracking", BAG, CHUNK, {made_from.OUTPUTS: _recipe()})
    _write()
    with pytest.raises(made_from.OutdatedOutputsError, match="radius was 9.0"):
        made_from.accept(
            "tracking",
            BAG,
            CHUNK,
            {made_from.OUTPUTS: _recipe()},
            recorded_settings={
                made_from.OUTPUTS: made_from.settings_of(
                    Config(radius=9.0), ignore=("workers",)
                )
            },
        )


def test_accepting_ignores_another_stages_rewritten_manifest():
    """The 26 mismatches on the bags on disk: Step F rewrote its manifest."""
    up = "manifest_lidar_preprocessing"
    _write(inputs={up: _file(f"{up}.json", "1")})
    _file(f"{up}.json", "2")
    made_from.accept("tracking", BAG, CHUNK, {made_from.OUTPUTS: _recipe()})


def test_accepting_needs_a_manifest():
    with pytest.raises(made_from.OutdatedOutputsError, match="left no manifest"):
        made_from.accept("tracking", BAG, CHUNK, {made_from.OUTPUTS: _recipe()})


def test_accepting_after_the_config_was_edited_says_so(tmp_path):
    config = tmp_path / "tracking.yaml"
    config.write_text("radius: 2.0\n")
    manifest.write(
        component="tracking",
        bag_id=BAG,
        chunk_id=CHUNK,
        config_path=str(config),
        filename=manifest.component_manifest_name("tracking"),
    )
    config.write_text("radius: 2.0  # metres\n")
    (note,) = made_from.accept(
        "tracking",
        BAG,
        CHUNK,
        {made_from.OUTPUTS: _recipe()},
        config_path=str(config),
    )
    assert "tracking.yaml has been edited" in note


def test_a_camera_calibration_leaves_the_lidars_alone():
    path = os.path.join(local_path(chunk_root(BAG, CHUNK)), "..", "..")
    os.makedirs(path, exist_ok=True)

    def write(k):
        with open(os.path.join(path, "calibration.json"), "w", encoding="utf-8") as fh:
            json.dump({"ego_frame": "e", "cameras": {"c": k}, "lidars": {"l": 1}}, fh)
        return [made_from.calibration_id(BAG, [s]) for s in ("cameras", "lidars")]

    (cam, lidar), (cam2, lidar2) = write(1), write(2)
    assert cam != cam2 and lidar == lidar2


def test_a_damaged_manifest_names_itself():
    _made(_recipe())
    _file("manifest_tracking.json", '{"made_fr')
    with pytest.raises(
        made_from.OutdatedOutputsError, match="manifest_tracking.json is damaged"
    ):
        _check(_recipe())
