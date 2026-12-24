"""Tests for duplicates.py: one camera's masks that repeat another's."""

from __future__ import annotations

import numpy as np
import pytest

from wato_common.artifacts import ArtifactFormatError, masklets
from wato_semantic_lifting.duplicates import find_duplicates

BAG, CHUNK, CAM = "b", "0000", "CAM_FRONT"


@pytest.fixture(autouse=True)
def artifact_root(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT_URI", f"file://{tmp_path}")


def _find(*tracks, cam=CAM):
    """tracks: (class, {camera_seq: (first column, width)}), each a 10 px high
    mask. Labels are their positions."""
    records = []
    for i, (cls, boxes) in enumerate(tracks):
        for seq, (x, w) in boxes.items():
            mask = np.zeros((20, 200), bool)
            mask[5:15, x : x + w] = True
            masklets.write_mask(BAG, CHUNK, f"m{i}", seq, mask)
        records.append(masklets.MaskletRecord(f"m{i}", cam, cls, 0.5, tuple(boxes)))
    masklets.write(BAG, CHUNK, records)
    return find_duplicates(masklets.MaskletIndex.load(BAG, CHUNK))


def _dropped(found):
    return {seq: set(labels) for (_, seq), labels in found.dropped.items()}


def test_a_car_tracked_twice_by_one_camera_keeps_its_first_mask():
    found = _find(
        ("car", {s: (20 + s, 40) for s in range(1, 6)}),
        ("car", {s: (22 + s, 40) for s in range(3, 6)}),
    )
    assert _dropped(found) == {3: {1}, 4: {1}, 5: {1}}
    assert found.pairs == {(0, 1)}
    assert [c.label for c in found.masks[CAM, 4].claims] == [0]


def test_a_mask_that_slides_onto_a_neighbour_is_dropped_only_while_there():
    # Track 0 is the longer-lived one, sits at 100 and visits the car at 20.
    visit = {4: (30, 40), 5: (20, 40), 6: (22, 40)}
    found = _find(
        ("car", {s: visit.get(s, (100, 40)) for s in range(1, 9)}),
        ("car", {s: (20, 40) for s in range(2, 9)}),
    )
    assert _dropped(found) == {4: {0}, 5: {0}, 6: {0}}
    assert found.pairs == frozenset()  # two cars, whatever the overlap


def test_a_visitor_stays_the_visitor_when_the_match_breaks_for_an_image():
    """In image 5 both masks shrink to different parts of the object, and in
    image 6 the visitor's happens to have changed less."""
    found = _find(
        ("person", {1: (20, 40), 2: (20, 40), 3: (20, 40), 5: (20, 16), 6: (20, 40)}),
        ("person", {1: (100, 40), 2: (60, 40), 3: (24, 40), 5: (30, 30), 6: (22, 40)}),
    )
    assert _dropped(found) == {3: {1}, 6: {1}}


def test_a_visitor_that_went_home_can_be_visited_itself():
    found = _find(
        ("car", {1: (20, 40), 2: (20, 40), 3: (20, 40), 4: (100, 40)}),
        ("car", {1: (100, 40), 2: (22, 40), 3: (100, 40), 4: (100, 40)}),
    )
    assert _dropped(found) == {2: {1}, 4: {0}}


def test_a_rider_and_the_bicycle_keep_both_masks():
    found = _find(
        ("pedestrian", {s: (20, 40) for s in (1, 2)}),
        ("bicycle", {s: (20, 40) for s in (1, 2)}),
        ("motorcycle", {s: (21, 40) for s in (1, 2)}),  # the bicycle again
    )
    assert _dropped(found) == {1: {2}, 2: {2}}
    assert found.pairs == {(1, 2)}


def test_two_cars_that_hide_each_other_in_part_keep_both_masks():
    found = _find(
        ("car", {s: (20, 40) for s in (1, 2)}),
        ("truck", {s: (40, 60) for s in (1, 2)}),
    )
    assert not found.dropped and not found.pairs


@pytest.mark.parametrize("wrong", ["m0", "m1", "m2"])
def test_masks_of_one_image_that_differ_in_shape_are_refused(wrong):
    records = []
    for m in ("m0", "m1", "m2"):
        shape = (10, 100) if m == wrong else (20, 200)
        masklets.write_mask(BAG, CHUNK, m, 1, np.ones(shape, bool))
        records.append(masklets.MaskletRecord(m, CAM, "car", 0.5, (1,)))
    masklets.write(BAG, CHUNK, records)
    with pytest.raises(ArtifactFormatError, match=f"{CAM} frame 1 differ in shape"):
        find_duplicates(masklets.MaskletIndex.load(BAG, CHUNK))
