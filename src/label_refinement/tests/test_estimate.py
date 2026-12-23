"""estimate.py's one box and path per track, and noise.py's error scales, on
simulated cars whose errors are known."""

from __future__ import annotations

import numpy as np
import pytest

from wato_label_refinement import estimate, noise

SIZE = np.array([4.5, 1.9, 1.6])
MEAN = np.array([4.63, 1.97, 1.74])


def _car(
    seed=0,
    t=None,
    speed=8.0,
    det_every=1,
    n_returns=200,
    det_sigma=0.1,
    size=SIZE,
    returns=True,
    ego=(0.0, 0.0),
):
    """(track, true (N, 4) x / y / heading / bottom) of a car driving +x past
    an ego 6 m to its right: the detector's box jitters by det_sigma, the
    returns are the faces the ego sees."""
    rng = np.random.default_rng(seed)
    t = np.arange(40) * 0.1 if t is None else np.asarray(t, float)
    n = len(t)
    truth = np.column_stack(
        [-12 + speed * t, np.full(n, 6.0), np.zeros(n), np.zeros(n)]
    )
    det = np.full((n, 7), np.nan)
    k = np.arange(0, n, det_every) if det_every else np.empty(0, int)
    m = len(k)
    if m:
        e = rng.normal(0, det_sigma, (m, 7)) * [1, 1, 0.5, 0.2, 1, 0.5, 0.5]
        det[k] = np.column_stack([truth[k][:, [0, 1, 3, 2]], np.tile(size, (m, 1))]) + e
    hulls = [None] * n
    top, own = np.full(n, np.nan), np.full(n, np.nan)
    if returns:
        for i in range(n):
            x, y = truth[i, :2]
            hl, hw = size[0] / 2, size[1] / 2
            side = [[x - hl, y - hw], [x + hl, y - hw], [x, y - hw + 0.3]]
            # In front of or behind the ego the far corner of that end shows.
            if abs(x - ego[0]) > hl:
                side.append([x - np.sign(x - ego[0]) * hl, y + hw])
            side = np.array(side)
            hulls[i] = side + rng.normal(0, 0.03, side.shape)
            top[i], own[i] = size[2] + rng.normal(0, 0.03), rng.normal(0, 0.03)
    trk = estimate.Track(
        t=t,
        ego=np.tile(np.asarray(ego, float), (n, 1)),
        det=det,
        hulls=hulls,
        n_returns=np.full(n, float(n_returns)),
        top=top,
        own_z=own,
        ground_z=np.full(n, np.nan),
        size_mean=MEAN,
        slips=False,
    )
    return trk, truth


def _solve(trk, truth, offset=(0.4, -0.3, 0.05, 0.2), size=(3.5, 1.5, 1.4)):
    return estimate.solve(trk, truth + np.array(offset), np.array(size), noise.START)


def test_the_jacobian_is_the_residuals_derivative():
    trk, truth = _car()
    y = np.zeros((len(truth), 6))
    y[:, :4] = truth + [0.3, 0.2, 0.1, 0.1]
    y[:, 4:] = [7.0, 0.5]
    ls = np.log(SIZE * 1.1)
    seen = estimate.facing(trk, y, np.exp(ls))
    v = np.r_[y.ravel(), ls]

    def r(v):
        return estimate.residuals(trk, v[:-3].reshape(-1, 6), v[-3:], seen, noise.START)

    J = r(v).J.toarray()
    rng = np.random.default_rng(0)
    for _ in range(5):
        d = rng.normal(size=v.size)
        got = (r(v + 1e-6 * d).r - r(v - 1e-6 * d).r) / 2e-6
        np.testing.assert_allclose(J @ d, got, atol=1e-5)


def test_detector_and_returns_together_recover_the_box_and_the_path():
    trk, truth = _car()
    sol = _solve(trk, truth)
    assert sol.converged
    np.testing.assert_allclose(sol.size, SIZE, atol=0.12)
    np.testing.assert_allclose(sol.state[:, :2], truth[:, :2], atol=0.15)
    np.testing.assert_allclose(sol.state[:, 2], 0, atol=0.03)
    np.testing.assert_allclose(sol.state[:, 4], 8.0, atol=0.5)


def test_without_a_detector_the_hidden_side_falls_to_the_class_mean():
    trk, truth = _car(det_every=0)
    sol = _solve(trk, truth)
    assert sol.converged
    # Its length and near side were seen; the returns stop at half its width.
    assert sol.size[0] == pytest.approx(SIZE[0], abs=0.25)
    assert sol.size[1] > 1.4
    near = sol.state[:, 1] - sol.size[1] / 2
    np.testing.assert_allclose(near, truth[:, 1] - SIZE[1] / 2, atol=0.12)


def test_a_track_of_detector_boxes_alone_is_estimated():
    trk, truth = _car(returns=False)
    sol = _solve(trk, truth)
    assert sol.converged
    np.testing.assert_allclose(sol.state[:, :2], truth[:, :2], atol=0.3)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_a_track_of_a_few_frames_is_estimated(n):
    trk, truth = _car(t=np.arange(n) * 0.1)
    sol = _solve(trk, truth)
    assert np.isfinite(sol.state).all()
    np.testing.assert_allclose(sol.state[:, :2], truth[:, :2], atol=0.4)


def test_a_long_gap_is_crossed_at_the_tracks_speed():
    t = np.r_[np.arange(20) * 0.1, 7.0 + np.arange(20) * 0.1]
    trk, truth = _car(t=t, ego=(20.0, 0.0))
    sol = _solve(trk, truth)
    assert sol.converged
    np.testing.assert_allclose(sol.state[:, :2], truth[:, :2], atol=0.2)
    np.testing.assert_allclose(sol.state[:, 4], 8.0, atol=0.5)


def test_a_stationary_car_keeps_its_heading_and_place():
    trk, truth = _car(speed=0.0)
    sol = _solve(trk, truth)
    np.testing.assert_allclose(sol.state[:, 2], 0, atol=0.05)
    assert np.ptp(sol.state[:, 0]) < 0.15 and np.ptp(sol.state[:, 1]) < 0.15


def test_frames_nothing_measured_are_carried_by_the_path():
    trk, truth = _car()
    trk.det[10:20] = np.nan
    trk.top[10:20] = trk.own_z[10:20] = np.nan
    for i in range(10, 20):
        trk.hulls[i] = None
    sol = _solve(trk, truth)
    np.testing.assert_allclose(sol.state[10:20, :2], truth[10:20, :2], atol=0.25)


def test_a_detector_box_on_another_car_is_an_outlier():
    trk, truth = _car()
    trk.det[15:18, 1] += 4.0
    sol = _solve(trk, truth)
    np.testing.assert_allclose(sol.state[:, :2], truth[:, :2], atol=0.25)


def _correlated(rng, n, scale, rho):
    e = np.empty(n)
    e[0] = rng.normal()
    for i in range(1, n):
        e[i] = rho * e[i - 1] + np.sqrt(1 - rho**2) * rng.normal()
    return scale * e


def test_an_error_that_stays_counts_once_not_once_per_frame():
    """A 0.5 m error the detector makes in all 40 frames is one surprise."""
    trk, truth = _car(returns=False, det_sigma=0.0)
    trk.det[:, 0] += 0.5
    y = np.zeros((40, 6))
    y[:, :4] = truth
    seen = estimate.facing(trk, y, SIZE)
    seen[:] = True
    raw = estimate.residuals(trk, y, np.log(SIZE), seen, noise.START)

    def surprise(memory_s):
        n = estimate.Noise(
            noise.START.sigma,
            {g: memory_s for g in estimate.MEASURED},
            noise.START.reach,
            noise.START.returns_seen,
            {},
        )
        r = raw.innovations(trk.t, n)
        return float((r.r[r.group == estimate.GROUPS.index("seen")] ** 2).sum())

    # Front and rear faces, each off by 0.5 m.
    assert surprise(1e-3) == pytest.approx(40 * 2 * 0.25)
    assert surprise(1e4) == pytest.approx(2 * 0.25, rel=0.01)


def test_the_noise_is_what_the_sources_disagree_by():
    """The detector's box is off by 0.15 m for about a second at a time,
    the returns' hardly at all: each is given half of the difference."""
    tracks = []
    for seed in range(12):
        trk, truth = _car(seed, t=np.arange(150) * 0.05, speed=2.0, det_sigma=0.0)
        rng = np.random.default_rng(100 + seed)
        for k in (0, 1):
            trk.det[:, k] += _correlated(rng, 150, 0.15, np.exp(-0.05 / 1.0))
        tracks.append((trk, truth, SIZE))
    found = [noise.disagreements(t, y[:, :3], s) for t, y, s in tracks]
    d = np.concatenate([x[1] for f in found for x in f["seen"]])
    assert np.std(d) == pytest.approx(0.15, abs=0.05)
    got, _ = noise.measure(tracks, rounds=1)
    assert got.sigma["seen"] == pytest.approx(0.15 / np.sqrt(2), rel=0.35)
    assert 0.4 < got.memory_s["seen"] < 2.5


def test_too_few_frames_keep_the_starting_noise():
    trk, truth = _car(t=np.arange(3) * 0.1)
    got, sols = noise.measure([(trk, truth, SIZE)], rounds=1)
    assert got.sigma["seen"] == noise.START.sigma["seen"]
    assert got.reach == noise.START.reach
    assert len(sols) == 1
