"""estimate.py's one box and path per track, and noise.py's error scales, on
simulated cars whose errors are known."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from wato_label_refinement import estimate, noise

SIZE = np.array([4.5, 1.9, 1.6])
MEAN = np.array([4.63, 1.97, 1.74])
# Error scales like the simulated cars': their detector boxes jitter by 0.1 m,
# which noise.START's drive's don't.
NOISE = estimate.Noise(
    sigma=dict(
        seen=0.08, end=0.33, side=0.08, top=0.19, bottom=0.10, yaw=0.05,
        width=0.2, bearing=0.2, acc=1.1, slip=estimate.SLIP, turn=0.075, climb=0.10,
        sink=estimate.SINK, size=0.29,
    ),
    memory_s=dict(seen=0.2, end=0.5, side=0.2, top=0.8, bottom=0.4, yaw=1.6, width=0.5, bearing=1.0),
    far_end=(0.08, 0.8),
    far_side=(-0.33, -0.31),
    returns_seen=0.08,
    detector_top=(0.0, 0.0),
    detector_bottom=(0.0, 0.0),
)  # fmt: skip


def _beams(rng, bottom, height, apart=0.3):
    """A scanner's rings `apart` m from one another at the car, over its middle
    in every frame, wherever they fall: up to the roof they come back from the
    car, above it from behind."""
    z = [b + rng.uniform(0, apart) + np.arange(0.3, 3.0, apart) for b in bottom]
    frame = np.repeat(np.arange(len(z)), [len(x) for x in z])
    z = np.concatenate(z)
    return estimate.Roof(
        frame, z, z < np.asarray(bottom)[frame] + height, np.full(len(z), 0.03)
    )


def _at_once(xy):
    """Returns the laser took the moment it passed the car."""
    xy = np.asarray(xy, float)
    return np.column_stack([xy, np.zeros(len(xy))])


STEP = np.radians(0.4)


def _short(at, ego, size=SIZE):
    """How far the returns stop before the front and the rear of a car heading +x,
    test_the_far_end_lies_where_geometry_says; nothing where no side shows."""
    trk = SimpleNamespace(ego=np.array([ego], float), step_rad=np.array([STEP]))
    beyond = estimate.far_ends(trk, np.array([[*at, 0.0]]), np.asarray(size))[1]
    return np.where(np.isfinite(beyond), beyond, 0.0)[0, :2]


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
    ground = np.full(n, np.nan)
    if returns:
        for i in range(n):
            x, y = truth[i, :2]
            hl, hw = size[0] / 2, size[1] / 2
            front, rear = np.array([hl, -hl]) + [-1, 1] * _short((x, y), ego, size)
            side = [[x + rear, y - hw], [x + front, y - hw], [x, y - hw + 0.3]]
            # In front of or behind the ego the far corner of that end shows.
            if abs(x - ego[0]) > hl:
                side.append([x - np.sign(x - ego[0]) * hl, y + hw])
            side = np.array(side)
            hulls[i] = _at_once(side + rng.normal(0, 0.03, side.shape))
            ground[i] = rng.normal(0, 0.03)
    trk = estimate.Track(
        t=t,
        seen_dt=np.zeros(n),
        ego=np.tile(np.asarray(ego, float), (n, 1)),
        det=det,
        hulls=hulls,
        n_returns=np.full(n, float(n_returns)),
        step_rad=np.full(n, STEP),
        ground_z=ground,
        size_mean=MEAN,
        slips=False,
        roof=_beams(rng, truth[:, 3], size[2]) if returns else estimate.Roof.none(),
    )
    return trk, truth


def _solve(trk, truth, offset=(0.4, -0.3, 0.05, 0.2), size=(3.5, 1.5, 1.4)):
    return estimate.solve(trk, truth + np.array(offset), np.array(size), NOISE)


def test_the_jacobian_is_the_residuals_derivative():
    trk, truth = _car()
    # Every measurement at a time of its own. The beams' rows are no residuals:
    # test_the_beams_rows_are_the_objectives_slope.
    trk = replace(
        trk,
        seen_dt=np.linspace(-0.03, 0.02, len(truth)),
        roof=estimate.Roof.none(),
    )
    for hull in trk.hulls:
        hull[:, 2] = np.linspace(0.01, 0.05, len(hull))
    y = np.zeros((len(truth), 6))
    y[:, :4] = truth + [0.3, 0.2, 0.1, 0.1]
    y[:, 2] += np.linspace(0, 0.8, len(y))
    y[:, 4:] = [7.0, 0.5]
    ls = np.log(SIZE * 1.1)
    at = estimate.view(trk, y, np.exp(ls))
    v = np.r_[y.ravel(), ls]

    def r(v):
        return estimate.residuals(trk, v[:-3].reshape(-1, 6), v[-3:], at, NOISE)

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


@pytest.mark.parametrize("speed", [6.0, -3.0])
@pytest.mark.parametrize("flipped", [False, True])
def test_in_a_turn_the_rear_axle_keeps_to_the_heading(speed, flipped):
    """Forwards and reversing, whichever way the state's heading points: with
    the rule at the middle the boxes turned into the turn by the angle of `course`."""
    rng = np.random.default_rng(3)
    n, rate = 40, 0.3
    t = np.arange(n) * 0.1
    psi = rate * t
    axle = speed / rate * np.column_stack([np.sin(psi), 1 - np.cos(psi)])
    h = np.column_stack([np.cos(psi), np.sin(psi)])
    xy = axle + estimate.REAR_AXLE * SIZE[0] * h
    det = np.column_stack([xy, np.zeros(n), psi, np.tile(SIZE, (n, 1))])
    # Headings too poor to say it themselves.
    det[:, :3] += rng.normal(0, 0.05, (n, 3))
    det[:, 3] += rng.normal(0, 0.15, n)
    trk, _ = _car(t=t, returns=False)
    trk = replace(trk, t=t, det=det)
    values = replace(NOISE, sigma={**NOISE.sigma, "yaw": 0.15})
    start = np.column_stack([xy, psi + (np.pi if flipped else 0), np.zeros(n)])
    sol = estimate.solve(trk, start, SIZE, values)
    off = np.degrees(sol.state[:, 2] - start[:, 2])
    course = np.degrees(estimate.REAR_AXLE * SIZE[0] * rate / speed)
    assert abs(course) > 3.5  # what the middle's course is off the heading by
    assert np.median(np.abs(off)) < 1


def test_a_stationary_car_keeps_its_heading_and_place():
    trk, truth = _car(speed=0.0)
    sol = _solve(trk, truth)
    np.testing.assert_allclose(sol.state[:, 2], 0, atol=0.05)
    assert np.ptp(sol.state[:, 0]) < 0.15 and np.ptp(sol.state[:, 1]) < 0.15


def test_a_parked_car_is_one_pose_whatever_side_is_seen():
    # The ego drives past at 8 m/s: first the car's rear shows, then its side,
    # then its front, so the boxes fit to the returns alone drift 2 m.
    t = np.arange(40) * 0.1
    trk, truth = _car(t=t, speed=0.0)
    ego = np.column_stack([-28 + 8 * t, np.zeros(40)])
    hulls = []
    for e in ego:
        side = [[-12 - 2.25, 5.05], [-12 + 2.25, 5.05], [-12, 5.35]]
        if abs(e[0] + 12) > 2.25:
            side.append([-12 + np.sign(e[0] + 12) * 2.25, 6.95])
        hulls.append(_at_once(side))
    trk = replace(trk, ego=ego, hulls=hulls, still=True)
    start = np.tile(estimate.detector_median(trk)[0], (40, 1))
    sol = estimate.solve(trk, start, np.array([3.0, 1.2, 1.4]), NOISE)
    pose = sol.state[:, [0, 1, 2, 4, 5]]
    assert sol.converged and (pose == pose[0]).all()
    np.testing.assert_allclose(sol.state[:, :4], truth, atol=0.06)
    np.testing.assert_allclose(sol.size, SIZE, atol=0.1)
    # The noise is measured on parked tracks like on any other.
    _, sols, _ = noise.scales([(trk, start, SIZE), (*_car(seed=1), SIZE)])
    np.testing.assert_allclose(sols[0].size, SIZE, atol=0.1)


@pytest.mark.parametrize("sinks", [0.0, 0.1])  # m/s
def test_a_parked_car_follows_a_world_that_sinks(sinks):
    """The poses sink 1 m in the 10 s it is passed, and all that is measured of
    the car with them; the road grid is of the last sweeps."""
    t = np.arange(100) * 0.1
    trk, truth = _car(t=t, speed=0.0)
    down = -sinks * t
    trk.det[:, 2] += down
    trk.ground_z[:] = np.nan
    trk.ground_z[80:] = down[80:]
    b = trk.roof
    trk = replace(trk, still=True, roof=replace(b, z=b.z + down[b.frame]))
    start = truth.copy()
    start[:, 3] = trk.det[:, 2]
    sol = estimate.solve(trk, start, SIZE, NOISE)
    assert sol.converged
    assert sol.size[2] == pytest.approx(SIZE[2], abs=0.05)
    np.testing.assert_allclose(sol.state[:, 3], down, atol=0.08)
    assert (sol.state[:, :3] == sol.state[0, :3]).all()


def test_a_parked_cars_jacobian_is_the_residuals_derivative():
    trk, truth = _car(n_returns=50, speed=0.0)
    trk = replace(trk, still=True, roof=estimate.Roof.none())
    Y = np.zeros((40, 6))
    Y[:, :4] = truth[0] + [0.1, 0.1, 0.03, 0.05]
    ls = np.log(SIZE)
    seen = estimate.view(trk, Y, SIZE)
    base = estimate.residuals(trk, Y, ls, seen, NOISE)
    # A bottom per frame, one state for them all, the sizes.
    assert base.J.shape[1] == 40 + 6 + 3
    groups = {estimate.GROUPS[g] for g in np.unique(base.group)}
    assert "sink" in groups and not {"slip", "acc", "turn", "climb"} & groups
    for c in (0, 7, 39, 40, 41, 42, 46, 47, 48):
        d = np.zeros((40, 6))
        size = np.zeros(3)
        if c < 40:
            d[c, 3] = 1e-6
        elif c < 46:
            d[:, c - 40] = 1e-6
        else:
            size[c - 46] = 1e-6
        up = estimate.residuals(trk, Y + d, ls + size, seen, NOISE)
        np.testing.assert_allclose(
            (up.r - base.r) / 1e-6, base.J[:, [c]].toarray()[:, 0], atol=1e-3
        )


def test_a_car_followed_from_behind_keeps_its_length():
    # Only its rear shows: 30 returns, 1.9 m wide and a few centimetres deep.
    trk, truth = _car(speed=9.0, det_sigma=0.05)
    rng = np.random.default_rng(3)
    y = np.linspace(-0.95, 0.95, 30)
    hulls = [
        _at_once(
            np.column_stack([np.full(30, x - 2.25), 6 + y])
            + rng.normal(0, 0.02, (30, 2))
        )
        for x in truth[:, 0]
    ]
    trk = replace(
        trk,
        ego=truth[:, :2] - [20.0, 0.0],
        hulls=hulls,
        n_returns=np.full(40, 30.0),
    )
    # Its detector is off by 0.05 m, front and back.
    exact = replace(NOISE, sigma={**NOISE.sigma, "seen": 0.05, "end": 0.05})
    start = truth - [2.2, 0.0, 0.0, 0.0]
    sol = estimate.solve(trk, start, np.array([1.0, 1.9, 1.6]), exact)
    assert np.abs(sol.state[:, :2] - truth[:, :2]).max() < 0.1
    np.testing.assert_allclose(sol.size, SIZE, atol=0.1)


def _last_returns(centre, heading, step, phase, size=SIZE):
    """How far the last return of a laser at the origin lies before the front and
    the rear of a car with round corners and bowed ends."""
    r = estimate.ROUNDED_M
    half = np.array([size[0] - estimate.BOWED_M, size[1]]) / 2 - r
    bend = np.linspace(0, np.pi / 2, 400)
    arc = np.column_stack([np.cos(bend), np.sin(bend)]) * r + half
    outline = np.vstack(
        [arc, (arc * [-1, 1])[::-1], arc * [-1, -1], (arc * [1, -1])[::-1], arc[:1]]
    )
    c, s = np.cos(heading), np.sin(heading)
    a = np.asarray(centre) + outline @ np.array([[c, s], [-s, c]])
    b = np.roll(a, -1, axis=0)
    way = phase * step + np.arange(-np.pi, np.pi, step)
    way = np.column_stack([np.cos(way), np.sin(way)])
    on = []
    for u in way:
        p, q = a @ [-u[1], u[0]], b @ [-u[1], u[0]]
        m = (p <= 0) != (q <= 0)
        if m.any():
            f = (p / (p - q + 1e-300))[m, None]
            hit = a[m] + f * (b[m] - a[m])
            far = hit @ u
            if (far > 0).any():
                on.append(hit[far > 0][np.argmin(far[far > 0])])
    along = (np.array(on) - centre) @ [c, s]
    return np.array([size[0] / 2 - along.max(), size[0] / 2 + along.min()])


@pytest.mark.parametrize(
    "centre, heading, far",
    [
        ((20.0, 6.0), 0.0, [0]),  # its rear and a side
        ((20.0, 6.0), np.pi, [1]),  # the same, its heading the other way
        ((1.0, 8.0), 0.0, [0, 1]),  # beside it, between its ends
        ((12.0, -9.0), 0.4, [0]),
    ],
)
def test_the_far_end_lies_where_geometry_says(centre, heading, far):
    short = np.array(
        [_last_returns(centre, heading, STEP, p) for p in np.arange(0, 1, 0.05)]
    )
    trk, _ = _car(t=[0.0])
    trk = replace(trk, ego=np.zeros((1, 2)), step_rad=np.array([STEP]))
    gap, beyond = estimate.far_ends(trk, np.array([[*centre, heading]]), SIZE)
    assert np.flatnonzero(gap[0]).tolist() == far
    for f in far:
        # The last beam lands on the round corner, not on a straight side: up to a
        # decimetre further back.
        assert short[:, f].mean() == pytest.approx(beyond[0, f], abs=0.12)
        assert np.ptp(short[:, f]) < 2 * gap[0, f] + 0.02
    assert (beyond[0, [f for f in range(4) if f not in far]] == 0).all()


@pytest.mark.parametrize("n_returns", [30, 4000])
def test_a_car_seen_from_its_end_is_as_long_as_the_detector_has_it(n_returns):
    """However many returns its rear gives, none says where its front is."""
    trk, truth = _car(speed=9.0, det_sigma=0.05)
    y = np.linspace(-0.95, 0.95, 30)
    rear = np.column_stack([np.full(30, -SIZE[0] / 2), y])
    trk = replace(
        trk,
        ego=truth[:, :2] - [20.0, 0.0],
        hulls=[_at_once(rear + x[:2]) for x in truth],
        n_returns=np.full(40, float(n_returns)),
    )
    sol = _solve(trk, truth, size=(1.0, 1.9, 1.6))
    assert sol.size[0] == pytest.approx(SIZE[0], abs=0.15)
    assert estimate.view(trk, truth, SIZE).bound[:, 0].all()


def test_beams_further_apart_say_less_about_the_far_end():
    rng = np.random.default_rng(0)
    gap = rng.uniform(0.02, 2.0, 20000)
    d = rng.standard_t(estimate.NU, len(gap)) * np.hypot(0.2, 0.6 * gap)
    np.testing.assert_allclose(noise._widening(d, gap), [0.2, 0.6], rtol=0.05)


def _lasting(rng, tau, new, n=400, dt=0.05):
    """(times, errors) of a unit error that lasts tau s, `new` of it new in every
    frame."""
    keep = np.exp(-dt / tau)
    e = np.empty(n)
    e[0] = rng.normal()
    for i in range(1, n):
        e[i] = keep * e[i - 1] + np.sqrt(1 - keep**2) * rng.normal()
    return np.arange(n) * dt, np.sqrt(1 - new) * e + np.sqrt(new) * rng.normal(size=n)


def test_what_is_new_in_every_frame_hides_no_lasting_error_at_a_far_end():
    rng = np.random.default_rng(0)
    series = [_lasting(rng, 1.0, 0.25) for _ in range(150)]
    assert noise._memory(series) < 0.25
    assert noise._lasting_memory(series) == pytest.approx(1.0, rel=0.25)
    clean = [_lasting(rng, 1.0, 0.0) for _ in range(150)]
    assert noise._lasting_memory(clean) == pytest.approx(noise._memory(clean), rel=0.1)


@pytest.mark.parametrize(
    "errors",
    [
        np.ones(200),  # falls by nothing
        np.tile([1.0, -1.0], 100),  # one apart they disagree
        np.array([1.0, 0.9]),  # no three frames
    ],
)
def test_a_lasting_error_that_cant_be_told_is_the_lag_one_measures(errors):
    series = [(np.arange(len(errors)) * 0.05, errors)]
    assert noise._lasting_memory(series) == noise._memory(series)


def test_frames_nothing_measured_are_carried_by_the_path():
    trk, truth = _car()
    trk.det[10:20] = np.nan
    trk.ground_z[10:20] = np.nan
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
    at = estimate.view(trk, y, SIZE)
    at.seen[:] = True
    raw = estimate.residuals(trk, y, np.log(SIZE), at, NOISE)

    def surprise(memory_s):
        n = estimate.Noise(
            NOISE.sigma,
            {g: memory_s for g in estimate.MEASURED},
            NOISE.far_end,
            NOISE.far_side,
            NOISE.returns_seen,
            NOISE.detector_top,
            NOISE.detector_bottom,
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
    got, _, _ = noise.scales(tracks, rounds=1)
    assert got.sigma["seen"] == pytest.approx(0.15 / np.sqrt(2), rel=0.35)
    assert 0.4 < got.memory_s["seen"] < 2.5


def test_too_few_frames_keep_the_starting_noise():
    """...and are named, so that no file is written from them."""
    trk, truth = _car(t=np.arange(3) * 0.1)
    got, sols, unseen = noise.scales([(trk, truth, SIZE)], rounds=1)
    assert {"seen", "end", "side", "bottom", "width", "bearing", "acc"} <= set(unseen)
    assert got.sigma["seen"] == noise.START.sigma["seen"]
    assert got.far_end == noise.START.far_end
    assert got.far_side == noise.START.far_side
    assert len(sols) == 1


def _swept(speed=14.0, sweep=0.05, n=60):
    """A car driving +x past an ego, scanned by a laser that takes a sweep to
    come round and whose sweeps, stamped at their end, start a little later on
    the circle each time: (track, true x at the frames' times). The seam
    crosses the car half way; there a frame holds the car's front from the
    sweep's start and its rear from its end."""
    trk, truth = _car(t=np.arange(n) * sweep, speed=speed, det_sigma=0.02)
    # From 0 (at the stamp) to a sweep before it, and round again.
    phase = (np.arange(n) - n / 2) / n * 1.2 + 0.5
    stamps = trk.t
    hulls, passed = [], []
    corners = np.array([[-1, -1], [1, -1], [1, 1], [0, -0.7]]) * np.array(SIZE[:2]) / 2
    for i in range(n):
        lag = -sweep * np.full(4, phase[i] % 1)
        if i in (n * 11 // 12 - 1, n * 11 // 12, n * 11 // 12 + 1):
            lag = np.array([0.0, -sweep, -sweep, 0.0])
        x = -12 + speed * (stamps[i] + lag)
        at = corners + np.column_stack([x, np.full(4, 6.0)])
        front, rear = _short((x.mean(), 6.0), (0.0, 0.0))
        at[:, 0] += np.where(corners[:, 0] > 0, -front, rear) * (corners[:, 0] != 0)
        hulls.append(np.column_stack([at, lag]))
        passed.append(lag.mean())
    passed = np.array(passed)
    t = estimate.frame_times(stamps + passed, stamps)
    for i, h in enumerate(hulls):
        h[:, 2] += stamps[i] - t[i]
    det = trk.det.copy()
    det[:, 0] += speed * passed
    return replace(
        trk, t=t, seen_dt=stamps + passed - t, det=det, hulls=hulls
    ), -12 + speed * t


def test_a_car_the_sweeps_seam_crosses_drives_straight_on():
    trk, x = _swept()
    truth = np.column_stack([x, np.full(len(x), 6.0), np.zeros((len(x), 2))])
    sol = _solve(trk, truth)
    assert np.abs(sol.state[:, 0] - x).max() < 0.06
    assert sol.size[:2] == pytest.approx(SIZE[:2], abs=0.06)
    # Every return taken for one of its sweep's stamp, the car jumps by the way
    # it drives in a sweep, 0.7 m.
    stamps = np.arange(len(x)) * 0.05
    late = replace(
        trk, t=stamps, seen_dt=0 * stamps, hulls=[_at_once(h[:, :2]) for h in trk.hulls]
    )
    was = _solve(late, truth).state[:, 0]
    assert np.abs(was - np.polyval(np.polyfit(stamps, was, 1), stamps)).max() > 0.15


def test_frames_that_hold_one_pass_of_the_laser_stay_in_order():
    stamps = np.arange(4) * 0.1
    # The second frame ends on the car, the third starts on it.
    passed = np.array([0.0, 0.1, 0.1, 0.29])
    t = estimate.frame_times(passed, stamps)
    np.testing.assert_allclose(t, [0.0, 0.1, 0.15, 0.29])


def _height(trk, truth, values=NOISE, start=1.4):
    sol = estimate.solve(trk, truth, np.array([*SIZE[:2], start]), values)
    assert sol.converged
    return sol


@pytest.mark.parametrize("start", [1.0, 2.6])
def test_the_beams_say_how_high_it_is_whatever_the_detector_says(start):
    trk, truth = _car()
    trk.det[:, 6] += 0.3
    # Windows: a fifth of the beams below the roof come back from behind.
    rng = np.random.default_rng(1)
    b = trk.roof
    trk = replace(trk, roof=replace(b, hit=b.hit & (rng.random(len(b.z)) > 0.2)))
    assert _height(trk, truth, start=start).size[2] == pytest.approx(SIZE[2], abs=0.03)


def test_the_beams_say_where_the_top_is_not_how_high_the_box():
    """Every measured bottom is 0.4 m too low: the top stays, on the height a
    car has."""
    trk, truth = _car()
    trk.det[:, 2] += -0.4
    trk.det[:, 6] += 0.4
    trk.ground_z[:] -= 0.4
    sol = _height(trk, truth)
    np.testing.assert_allclose(sol.state[:, 3] + sol.size[2], SIZE[2], atol=0.05)


def test_a_pickup_called_a_truck_is_as_high_as_its_beams_say():
    trk, truth = _car()
    trk = replace(trk, size_mean=np.array([6.94, 2.51, 2.84]))
    values = replace(NOISE, sigma={**NOISE.sigma, "size": 0.1})
    sol = _height(trk, truth, values, start=2.84)
    assert sol.size[2] == pytest.approx(SIZE[2], abs=0.05)


def test_a_vehicle_no_beam_passes_over_is_at_least_as_high_as_its_hits():
    trk, truth = _car(det_every=0)
    z = np.tile([1.0, 2.0, 2.5], len(truth))
    trk = replace(
        trk,
        roof=estimate.Roof(
            np.repeat(np.arange(len(truth)), 3),
            z,
            np.ones(len(z), bool),
            np.full(len(z), 0.03),
        ),
    )
    assert _height(trk, truth).size[2] > 2.45


def test_a_car_without_beams_has_the_detectors_top_less_its_offset():
    trk, truth = _car(det_sigma=0.0)
    trk.det[:, 6] += 0.1 + 0.02 * trk.range_m
    trk = replace(trk, roof=estimate.Roof.none())
    values = replace(
        NOISE, detector_top=(0.1, 0.02), sigma={**NOISE.sigma, "size": 1.0}
    )
    assert _height(trk, truth, values).size[2] == pytest.approx(SIZE[2], abs=0.03)


def test_the_beams_rows_are_the_objectives_slope():
    trk, truth = _car(det_every=0)
    y = np.zeros((len(truth), 6))
    y[:, :4] = truth
    y[:, 3] += np.linspace(-0.1, 0.1, len(y))
    ls = np.log(SIZE * [1, 1, 1.03])
    at = estimate.view(trk, y, np.exp(ls))
    v = np.r_[y.ravel(), ls]
    roofs = estimate.GROUPS.index(estimate.ROOF)

    def rows(v):
        r = estimate.residuals(trk, v[:-3].reshape(-1, 6), v[-3:], at, NOISE)
        return r, r.group == roofs

    r, m = rows(v)
    slope = 2 * (r.J.toarray()[m].T @ r.r[m])
    rng = np.random.default_rng(0)
    for _ in range(5):
        d = rng.normal(size=v.size)
        up, down = (rows(v + e * d)[0].cost[m].sum() for e in (1e-6, -1e-6))
        assert slope @ d == pytest.approx((up - down) / 2e-6, rel=1e-4)


def test_how_far_the_detectors_top_is_too_high_is_measured():
    rng = np.random.default_rng(5)
    tracks = []
    for seed in range(12):
        height = 1.4 + 0.05 * seed
        size = np.array([*SIZE[:2], height])
        trk, truth = _car(seed, size=size, ego=(0.0, -3.0 * seed))
        trk.det[:, 6] += 0.1 + 0.006 * trk.range_m + rng.normal(0, 0.05, len(trk.t))
        if seed % 4 == 3:  # no beam crossed these
            trk = replace(trk, roof=estimate.Roof.none())
        tracks.append((trk, truth, size))
    got, sols, _ = noise.scales(tracks)
    a, b = got.detector_top
    for range_m in (10.0, 35.0):
        assert a + b * range_m == pytest.approx(0.1 + 0.006 * range_m, abs=0.03)
    for (_, _, size), sol in zip(tracks, sols):
        assert sol.size[2] == pytest.approx(size[2], abs=0.08)


def test_a_car_on_unmeasured_ground_stands_where_the_measured_ones_do():
    """The detector's box starts too high, by more the further off it is, and
    says so only over measured ground."""
    rng = np.random.default_rng(6)
    tracks = []
    for seed in range(12):
        trk, truth = _car(seed, ego=(0.0, -3.0 * seed))
        off = 0.03 + 0.003 * trk.range_m
        trk.det[:, 2] += off + rng.normal(0, 0.03, len(off))
        trk.det[:, 6] -= off
        if seed % 4 == 3:
            trk.ground_z[:] = np.nan
        tracks.append((trk, truth, SIZE))
    got, sols, _ = noise.scales(tracks)
    a, b = got.detector_bottom
    for range_m in (10.0, 35.0):
        assert a + b * range_m == pytest.approx(0.03 + 0.003 * range_m, abs=0.02)
    for (trk, _, _), sol in zip(tracks, sols):
        assert np.median(sol.state[:, 3]) == pytest.approx(0.0, abs=0.03)
        assert sol.size[2] == pytest.approx(SIZE[2], abs=0.05)


def test_beams_that_move_the_bottom_leave_the_path_smooth():
    trk, truth = _car()
    blind = _height(replace(trk, roof=estimate.Roof.none()), truth)
    sighted = _height(trk, truth)
    step = [np.abs(np.diff(s.state[:, 3])).mean() for s in (blind, sighted)]
    assert step[1] < 1.2 * step[0]


def _seen_short(cut, ahead):
    """A car 15 m in front, its returns stopping `cut` m inside the end that
    faces the sensor and reaching the other along its side; ahead: the sensor
    behind it, else in front."""
    trk, truth = _car(speed=9.0, det_sigma=0.03)
    way = 1.0 if ahead else -1.0
    far = 2.25 - _short((0, 0), (-way * 15.0, -3.0))[0 if ahead else 1]
    across, along = np.linspace(-0.95, 0.95, 20), np.linspace(cut - 2.25, far, 20)
    near = np.column_stack([np.full(20, way * (cut - 2.25)), across])
    side = np.column_stack([way * along, np.full(20, -0.95)])
    hulls = [_at_once(np.vstack([near, side]) + [x, 6]) for x in truth[:, 0]]
    trk = replace(
        trk,
        ego=truth[:, :2] - [way * 15.0, 3.0],
        hulls=hulls,
        n_returns=np.full(40, 100.0),
    )
    return trk, truth, np.tile([[-way, 0.0], [0.0, 0.0]], (40, 1, 1))


@pytest.mark.parametrize("ahead", [True, False])
def test_a_car_behind_a_nearer_one_is_as_long_as_the_detector_has_it(ahead):
    trk, truth, near = _seen_short(0.7, ahead)
    open_ = _solve(trk, truth)
    assert open_.size[0] < 4.25  # in the open the returns say where it ends
    hidden = _solve(replace(trk, hidden=near), truth)
    assert hidden.size[0] == pytest.approx(4.5, abs=0.1)
    # The state's heading may be turned round: the end is the same one.
    turned = _solve(replace(trk, hidden=near), truth + [0, 0, np.pi, 0])
    assert turned.size[0] == pytest.approx(4.5, abs=0.1)


def test_a_hidden_end_reaches_at_least_as_far_as_its_returns():
    trk, truth, near = _seen_short(-0.6, True)  # past the detector's box
    held = _solve(replace(trk, hidden=near), truth)
    assert held.size[0] > 4.6


def test_a_hidden_end_is_in_no_noise():
    trk, truth, near = _seen_short(1.5, True)
    whole = noise.disagreements(trk, truth[:, :3], SIZE)
    cut = noise.disagreements(replace(trk, hidden=near), truth[:, :3], SIZE)
    assert [len(t) for t, _, _ in whole["seen"]] == [40, 40]  # its end and a side
    assert [len(t) for t, _, _ in cut["seen"]] == [40]
