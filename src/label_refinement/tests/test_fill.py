"""fill.py: frames without a measurement between a track's own."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from wato_label_refinement import estimate, fill


def _noise() -> estimate.Noise:
    return estimate.Noise(
        sigma=dict(
            seen=0.05, end=0.25, side=0.05, top=0.1, bottom=0.07, yaw=0.03, width=0.02,
            bearing=0.06, acc=0.4, turn=0.03, climb=0.1, size=0.1, **estimate.GIVEN,
        ),
        memory_s={g: 0.3 for g in estimate.MEASURED},
        reach=dict(end=(1.5, -0.33), side=(0.0, -0.37)),
        returns_seen=0.09,
        detector_top=(0.0, 0.0),
        detector_bottom=(0.0, 0.0),
    )  # fmt: skip


def _drive(n: int = 60, turn: float = 0.0, still: bool = False) -> estimate.Track:
    """A 4.6 m car at 8 m/s, its detector box every 0.1 s."""
    t = 0.1 * np.arange(n)
    psi = turn * t
    step = np.column_stack([np.cos(psi), np.sin(psi)]) * (0.0 if still else 0.8)
    xy = np.cumsum(step, axis=0) - step[0]
    det = np.column_stack([xy, np.zeros(n), psi, np.tile([4.6, 1.9, 1.6], (n, 1))])
    return estimate.Track(
        t=t,
        seen_dt=np.zeros(n),
        ego=np.tile([10.0, -20.0], (n, 1)),
        det=det,
        hulls=[None] * n,
        n_returns=np.zeros(n),
        ground_z=np.full(n, np.nan),
        size_mean=np.array([4.6, 1.9, 1.7]),
        slips=False,
        still=still,
    )


def _without(trk: estimate.Track, gone: slice) -> estimate.Track:
    keep = np.ones(len(trk.t), bool)
    keep[gone] = False
    return replace(
        trk,
        **{
            f: getattr(trk, f)[keep]
            for f in ("t", "seen_dt", "ego", "det", "n_returns", "ground_z")
        },
        hulls=[h for h, k in zip(trk.hulls, keep) if k],
    )


def _start(trk: estimate.Track) -> np.ndarray:
    return trk.det[:, [0, 1, 3, 2]]


def _filled(whole: estimate.Track, gone: slice):
    """(the gap's states, their covariance, the solution around it)."""
    trk, noise = _without(whole, gone), _noise()
    sol = estimate.settle(trk, _start(trk), np.array([4.6, 1.9, 1.6]), noise)
    full, own = fill.with_empty_frames(
        trk, whole.t[gone], whole.seen_dt[gone], whole.ego[gone]
    )
    assert np.array_equal(full.t, whole.t)
    return *fill.between(full, own, sol, noise), sol, full, own


@pytest.mark.parametrize("turn", [0.0, 0.2])
def test_an_empty_frame_lands_on_the_path(turn: float) -> None:
    whole, gone = _drive(turn=turn), slice(25, 35)
    state, *_ = _filled(whole, gone)
    seen = estimate.settle(whole, _start(whole), np.array([4.6, 1.9, 1.6]), _noise())
    assert np.abs(state[:, :3] - seen.state[gone, :3]).max() < 0.01


@pytest.mark.parametrize("turn", [0.0, 0.2])
def test_solving_them_all_at_once_says_the_same(turn: float) -> None:
    """Empty frames pull on none of the others: the gap alone is enough."""
    whole, gone = _drive(turn=turn), slice(25, 35)
    state, _, sol, full, own = _filled(whole, gone)
    at_once = estimate.settle(full, _start(whole), sol.size, _noise())
    assert np.abs(at_once.state[own, :3] - sol.state[:, :3]).max() < 0.01
    assert np.abs(at_once.state[gone, :3] - state[:, :3]).max() < 0.01


def test_the_middle_of_a_gap_is_the_least_certain() -> None:
    _, short, *_ = _filled(_drive(), slice(28, 32))
    _, cov, *_ = _filled(_drive(), slice(20, 41))
    sd = np.sqrt(cov[:, 0, 0])
    assert np.argmax(sd) in range(8, 13) and (np.diff(sd[:9]) > 0).all()
    assert sd.max() > 2 * np.sqrt(short[:, 0, 0]).max()


def test_a_parked_vehicle_keeps_its_one_place() -> None:
    state, cov, sol, _, _ = _filled(_drive(still=True), slice(10, 30))
    assert (state[:, :3] == sol.state[0, :3]).all()
    assert np.ptp(cov[:, 0, 0]) < 1e-12


def test_outlines_and_beams_stay_with_their_frames() -> None:
    trk = _drive(6)
    trk = replace(
        trk,
        roof=estimate.Roof(
            np.array([1, 4]), np.zeros(2), np.array([True, False]), np.ones(2)
        ),
    )
    full, own = fill.with_empty_frames(
        trk,
        np.array([0.15, 0.36, 0.35]),
        np.array([1.0, 2, 3]),
        np.zeros((3, 2)),
    )
    assert np.allclose(full.t[full.roof.frame], trk.t[trk.roof.frame])
    assert full.seen_dt[~own].tolist() == [1, 3, 2]
    assert np.isnan(full.det[~own]).all() and np.array_equal(full.det[own], trk.det)


@pytest.mark.parametrize("t", [-0.1, 0.0, 0.1 * 3, 9.0])
def test_a_time_it_cannot_fill_raises(t: float) -> None:
    trk = _drive(6)
    with pytest.raises(ValueError):
        fill.with_empty_frames(trk, np.array([t]), np.zeros(1), np.zeros((1, 2)))


def _seen_by_a_camera(trk: estimate.Track) -> estimate.Track:
    """Every frame's outline from the sensor, its right edge covered in every third
    frame; and in every other frame the end nearer the sensor hidden."""
    n = len(trk.t)
    at = trk.det[:, :2] - trk.ego
    left = np.arctan2(at[:, 1], at[:, 0])[:, None] + [0.12, -0.12]
    normals = np.stack([-np.sin(left), np.cos(left), np.zeros((n, 2))], axis=2)
    normals[:, 1] *= -1
    covered = np.zeros((n, 2), bool)
    covered[::3, 1] = True
    hidden = np.zeros((n, 2))
    hidden[::2] = [-1.0, 0.0]
    return replace(
        trk,
        outlines=estimate.Outlines(
            frame=np.arange(n),
            camera=np.zeros(n, int),
            dt=np.zeros(n),
            origin=np.column_stack([trk.ego, np.full(n, 1.5)]),
            normals=normals,
            covered=covered,
        ),
        hidden=hidden,
        hulls=[np.column_stack([b, np.zeros(4)]) for b in _corners(trk.det)],
        n_returns=np.full(n, 40.0),
    )


def _corners(det: np.ndarray) -> np.ndarray:
    unit = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) / 2
    c, s = np.cos(det[:, 3]), np.sin(det[:, 3])
    turn = np.moveaxis(np.array([[c, s], [-s, c]]), 2, 0)
    return det[:, None, :2] + (unit * det[:, None, 4:6]) @ turn


def test_hidden_ends_and_covered_edges_stay_with_their_frames() -> None:
    noise = _noise()
    trk = _seen_by_a_camera(_drive(30))
    sol = estimate.settle(trk, _start(trk), np.array([4.6, 1.9, 1.6]), noise)
    full, own = fill.with_empty_frames(
        trk, np.array([0.55, 0.57, 1.23]), np.zeros(3), np.tile(trk.ego[0], (3, 1))
    )
    assert full.hidden.shape == (33, 2)
    assert np.array_equal(full.hidden[own], trk.hidden)
    assert not full.hidden[~own].any()
    # An outline is a frame's, so an empty frame has none and none is lost.
    assert len(full.outlines.covered) == len(full.outlines.frame) == 30
    assert np.array_equal(full.outlines.covered, trk.outlines.covered)
    assert np.array_equal(np.flatnonzero(own)[:30], full.outlines.frame)
    # What each of the track's own frames says is the same with empty ones between.
    at = np.empty((33, 6))
    at[own] = sol.state
    at[~own], cov = fill.between(full, own, sol, noise)
    was = estimate.view(trk, sol.state[:, :4], sol.size)
    now = estimate.view(full, at[:, :4], sol.size)
    assert was.bound.any() and np.array_equal(now.bound[own], was.bound)
    assert not now.bound[~own].any()
    for g in ("seen", "end", "side", "width", "bearing"):
        a, b = (
            np.sort(r.r[r.group == estimate.GROUPS.index(g)])
            for r in (
                estimate.residuals(trk, sol.state, np.log(sol.size), was, noise),
                estimate.residuals(full, at, np.log(sol.size), now, noise),
            )
        )
        assert len(a) and np.allclose(a, b), g
    assert np.isfinite(cov).all()


def test_empty_frames_leave_a_slipping_car_its_cost() -> None:
    """Going sideways between two measured frames costs as much with empty frames in
    between as without them."""
    noise = _noise()
    noise = replace(noise, sigma={**noise.sigma, "turn": 1e-6})
    trk, size = _drive(3), np.array([4.6, 1.9, 1.6])
    full, own = fill.with_empty_frames(
        trk, np.array([0.02, 0.05, 0.15]), np.zeros(3), np.zeros((3, 2))
    )

    def slip(track: estimate.Track) -> float:
        xy = track.t[:, None] * [8.0, 0.5]  # its heading stays along x
        state = np.column_stack(
            [xy, np.zeros((len(xy), 2)), np.tile([8, 0.5], (len(xy), 1))]
        )
        view = estimate.view(track, state[:, :4], size)
        res = estimate.residuals(track, state, np.log(size), view, noise)
        return float((res.r[res.group == estimate.GROUPS.index("slip")] ** 2).sum())

    assert slip(trk) > 0.1
    assert slip(full) == pytest.approx(slip(trk), rel=1e-3)
