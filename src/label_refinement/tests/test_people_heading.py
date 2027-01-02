"""Which way a person faces: the way they walk, else the detector's where it is right
about the recording's people who walk."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from wato_common.schemas import Box3D
from wato_label_refinement import refine
from wato_label_refinement.config import MovingConfig
from wato_label_refinement.pipeline import PERCENTILE, Phase3, with_facing


def _off(a, b) -> np.ndarray:
    return np.abs((np.asarray(a) - b + np.pi) % (2 * np.pi) - np.pi)


def _moving(xy: np.ndarray, detected: np.ndarray, cls: str) -> refine.Refined:
    n = len(xy)
    rng = np.random.default_rng(0)
    boxes = [
        Box3D(cx=x, cy=y, cz=0.9, w=0.7, l=0.7, h=1.8, heading=h)
        for (x, y), h in zip(xy, rng.uniform(-1.5, 1.5, n))
    ]
    return refine.refine_moving(
        (np.arange(n) * 1e8).astype(np.int64),
        boxes,
        np.full(n, 20),
        np.tile([20.0, 0.0], (n, 1)),
        [None] * n,
        MovingConfig(),
        cls=cls,
        detected=detected,
    )


def _refine(
    xy: np.ndarray, detected: np.ndarray, cls: str = "pedestrian", off: float = 0.1
):
    """The track refined beside someone who walks along x and whose detector boxes
    are `off` their way (None: nobody else, no boxes)."""
    tracks = {"it": (xy, detected, cls)}
    if off is not None:
        way = np.column_stack([0.14 * np.arange(200), np.zeros(200)])
        tracks["walker"] = (way, _seen(200, off), "pedestrian")
    p3, line = {}, {}
    for name, (path, seen, kind) in tracks.items():
        r = _moving(path, seen, kind)
        p3[name] = Phase3(
            r.boxes,
            r.heading_directed,
            r.residual_smoothness,
            PERCENTILE,
            r.velocity,
            path,
            moves=r.moves,
        )
        line[name] = [
            SimpleNamespace(
                reference_timestamp_ns=int(k * 1e8),
                detector=None if np.isnan(h) else SimpleNamespace(heading=h, score=s),
            )
            for k, (h, s) in enumerate(seen)
        ]
    kinds = {t: SimpleNamespace(cls=c) for t, (_, _, c) in tracks.items()}
    p = with_facing(line, kinds, p3, MovingConfig().smooth_window_s)["it"]
    return SimpleNamespace(boxes=p.boxes, heading_directed=p.directed)


def _seen(n: int, heading: float, score: float = 0.8) -> np.ndarray:
    return np.tile([heading, score], (n, 1))


def test_a_standing_person_faces_where_the_detector_says() -> None:
    n, none = 30, np.full((30, 2), np.nan)
    seen = _seen(n, 2.9)
    seen[::3, 0] = -2.9  # either side of the turn: no plain mean
    r = _refine(np.zeros((n, 2)), seen)
    assert _off([b.heading for b in r.boxes], np.pi).max() < 0.3
    assert all(r.heading_directed)
    before = _refine(np.zeros((n, 2)), none)
    assert not any(before.heading_directed)
    for a, b in zip(r.boxes, before.boxes):  # only the direction
        assert replace(a, heading=b.heading) == b


def test_a_sure_detection_outweighs_unsure_ones() -> None:
    seen = _seen(30, 0.5, 0.05)
    seen[::4] = (-2.0, 0.9)
    r = _refine(np.zeros((30, 2)), seen)
    assert _off([b.heading for b in r.boxes], -2.0).max() < 0.5


def test_a_walking_person_faces_their_way_and_turns_gradually() -> None:
    n = 60
    xy = np.zeros((n, 2))
    xy[:30, 0] = 0.14 * np.arange(30)
    xy[30:, 0] = xy[29, 0]
    r = _refine(xy, _seen(n, 1.5))
    h = np.array([b.heading for b in r.boxes])
    assert _off(h[:28], 0).max() < 0.05  # the detector says otherwise
    assert _off(h[45:], 1.5).max() < 0.05
    assert np.abs(np.diff(h)).max() < 0.6


def test_a_frame_without_a_detection_near_takes_its_neighbours() -> None:
    seen = _seen(40, 1.0)
    seen[10:30] = np.nan
    r = _refine(np.zeros((40, 2)), seen)
    assert _off([b.heading for b in r.boxes], 1.0).max() < 1e-6


def test_other_classes_are_left_alone() -> None:
    xy, none = np.zeros((30, 2)), np.full((30, 2), np.nan)
    for cls in ("bicycle", "motorcycle"):  # a vehicle: test_vehicle_heading.py
        assert _refine(xy, _seen(30, 2.0), cls).boxes == _refine(xy, none, cls).boxes


@pytest.mark.parametrize("off", [2.0, None])
def test_a_detector_wrong_about_walkers_says_nothing_about_those_who_stand(off) -> None:
    """Nor does one that no walker can vouch for."""
    xy, none = np.zeros((30, 2)), np.full((30, 2), np.nan)
    r, before = _refine(xy, _seen(30, 2.0), off=off), _refine(xy, none, off=off)
    assert r.boxes == before.boxes
    assert not any(r.heading_directed)


def test_who_stops_keeps_their_way_but_it_is_not_known_for_long() -> None:
    n = 60
    xy = np.zeros((n, 2))
    xy[:30, 0] = 0.14 * np.arange(30)
    xy[30:, 0] = xy[29, 0]
    r = _refine(xy, _seen(n, 1.5), off=2.0)
    assert _off([b.heading for b in r.boxes], 0).max() < 0.05
    assert all(r.heading_directed[:28]) and not any(r.heading_directed[42:])


def test_the_detector_is_judged_by_the_boxes_of_people_who_walk() -> None:
    way = np.zeros(8)
    seen = np.array([0.1, -0.7, 2 * np.pi, 0.9, np.pi, 0.0, 0.0, 0.0])
    assert refine.knows_people([(way[:3], seen[:3]), (way[3:], seen[3:])]) == (0.75, 8)
    assert refine.knows_people([]) == (0.0, 0)
