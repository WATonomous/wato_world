"""noise.py's file: what a scanner's measurements are off by."""

from __future__ import annotations

from dataclasses import replace

import pytest
import yaml

from wato_label_refinement import estimate, noise

VALUES = replace(noise.START, returns_seen=0.12)


def _write(path):
    noise.write(str(path), VALUES, "vlp32c", dict(tracks=3, recordings=[]))
    return yaml.safe_load(path.read_text())


def test_the_file_gives_back_what_was_measured(tmp_path):
    path = tmp_path / "noise.yaml"
    data = _write(path)
    assert noise.load(str(path), "vlp32c") == VALUES
    assert data["measured"]["tracks"] == 3
    # What is set in the code is no measurement.
    assert not set(estimate.GIVEN) & set(data["values"]["sigma"])


def test_another_scanners_file_is_refused(tmp_path):
    path = tmp_path / "noise.yaml"
    _write(path)
    with pytest.raises(noise.NoiseValuesError, match="vlp32c, not a vls128"):
        noise.load(str(path), "vls128")


@pytest.mark.parametrize("lost", ["detector_top", "memory_s"])
def test_a_file_without_a_value_is_refused(tmp_path, lost):
    path = tmp_path / "noise.yaml"
    data = _write(path)
    del data["values"][lost]
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(noise.NoiseValuesError, match=lost):
        noise.load(str(path), "vlp32c")
