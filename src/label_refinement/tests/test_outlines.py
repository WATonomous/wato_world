"""The outlines of an object's masks (outlines.py), and what estimate.py and
noise.py make of them, on simulated cars whose shape and errors are known."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from wato_common.artifacts.calibration import Calibration, CameraCalibration
from wato_common.artifacts.frame_index import CameraFrame, FrameIndex
from wato_common.artifacts.masklets import MaskletIndex, MaskletRecord, write_mask
from wato_common.artifacts.tracks import TrackFrame
from wato_common.geometry import CameraModel
from wato_common.schemas import Box3D
from wato_common.sensor_model import get_sensor_model
from wato_label_refinement import estimate, noise, outlines
from wato_label_refinement.views import Chunk

SIZE = np.array([4.5, 1.9, 1.6])
CORNER = estimate.ROUNDED_M
ORIGIN = np.array([0.0, 0.0, 1.5])


def _mask(x0=100, x1=200, shape=(240, 320)):
    m = np.zeros(shape, bool)
    m[80:140, x0:x1] = True
    return m


def test_a_whole_mask_shows_both_edges():
    assert outlines.edges(_mask(), []) == (99.5, 199.5, 109.5)


def test_specks_do_not_move_the_edges():
    m = _mask()
    m[10:12, 300:302] = True
    assert outlines.edges(m, [])[:2] == (99.5, 199.5)


@pytest.mark.parametrize(
    "mask, others",
    [
        (_mask(x0=0), []),  # cut by the image
        (_mask(x1=320), []),
        (_mask(), [_mask(x0=202, x1=260)]),  # a neighbour's mask against it
        (_mask() & ~_mask(x0=140, x1=150), []),  # a pole across it
        (np.zeros((240, 320), bool), []),
    ],
)
def test_a_mask_that_may_hide_an_edge_is_no_outline(mask, others):
    assert outlines.edges(mask, others) is None


def test_a_mask_well_apart_hides_nothing():
    assert outlines.edges(_mask(), [_mask(x0=220, x1=260)]) is not None


def test_a_box_touches_the_planes_of_the_columns_it_projects_to():
    model = CameraModel(np.array([[900.0, 0, 640], [0, 900.0, 400], [0, 0, 1]]))
    # Camera at ORIGIN looking along world x, pitched 5 degrees down.
    a = np.radians(5)
    R = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]) @ R
    at, psi = np.array([20.0, 3.0, 0.0]), 0.6
    c, s = np.cos(psi), np.sin(psi)
    corners = np.array(
        [
            at + [c * u - s * v, s * u + c * v, z]
            for u in (-SIZE[0] / 2, SIZE[0] / 2)
            for v in (-SIZE[1] / 2, SIZE[1] / 2)
            for z in (0, SIZE[2])
        ]
    )
    p = (corners - ORIGIN) @ R
    uv = p[:, :2] / p[:, 2:] * 900 + [640, 400]
    n = outlines.tangents(model, uv[:, 0].min(), uv[:, 0].max(), 400, R)
    past = ((corners - ORIGIN) @ n.T).max(0)
    np.testing.assert_allclose(past, 0, atol=1e-9)  # every corner within
    o = estimate.Outlines(
        np.zeros(1, int),
        np.zeros(1, int),
        np.zeros(1),
        ORIGIN[None],
        n[None],
        np.zeros((1, 2), bool),
    )
    long = SIZE + [estimate.BOWED_M, 0, 0]
    h, _, _ = o.past(at[None], np.zeros((1, 2)), np.array([psi]), long, 0.0)
    np.testing.assert_allclose(h, 0, atol=1e-6)


def _outline(at, psi, size, shift=0.0, wider=0.0):
    """Unit normals of the lines from ORIGIN touching a rounded footprint."""
    a = np.linspace(-np.pi, np.pi, 721)
    half = size[:2] / 2 - CORNER
    d = np.column_stack([np.cos(a), np.sin(a)])
    p = np.sign(np.round(d, 9)) * half + CORNER * d
    c, s = np.cos(psi), np.sin(psi)
    p = at[:2] + p @ np.array([[c, s], [-s, c]]) - ORIGIN[:2]
    r = np.hypot(*(at[:2] - ORIGIN[:2]))
    mid = np.arctan2(*(at[:2] - ORIGIN[:2])[::-1])
    off = (np.arctan2(p[:, 1], p[:, 0]) - mid + np.pi) % (2 * np.pi) - np.pi
    left = mid + off.max() + (wider / 2 + shift) / r
    right = mid + off.min() - (wider / 2 - shift) / r
    return np.array(
        [[-np.sin(left), np.cos(left), 0], [np.sin(right), -np.cos(right), 0]]
    )


def _car(seed=0, n=60, det_sigma=0.1, short=0.0, width_sigma=0.0, turning=True):
    """A car circling (so it is seen from all round) or passing: the
    detector's size is off by det_sigma, the returns stop `short` of its
    ends, outlines are off by width_sigma."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * 0.1
    psi = 0.25 * t * turning + seed
    v = np.column_stack([np.cos(psi), np.sin(psi)]) * 4
    xy = [18.0, 4.0] + np.vstack([[0, 0], np.cumsum(v[:-1] * 0.1, 0)])
    xy += estimate.REAR_AXLE * SIZE[0] * v / 4  # the rear axle drives along the heading
    truth = np.column_stack([xy, psi, np.zeros(n)])
    size = SIZE + rng.normal(0, det_sigma, (n, 3)) * [1, 1, 0]
    det = np.column_stack([xy, np.zeros(n), psi, size])
    hulls, normals = [], []
    for i in range(n):
        half = SIZE[:2] / 2 - [short / 2, short / 2]
        q = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
        c, s = np.cos(psi[i]), np.sin(psi[i])
        q += rng.normal(0, 0.02, q.shape)
        corners = xy[i] + q @ np.array([[c, s], [-s, c]])
        hulls.append(np.column_stack([corners, np.zeros(4)]))
        normals.append(
            _outline(truth[i], psi[i], SIZE, 0.0, rng.normal(0, width_sigma))
        )
    trk = estimate.Track(
        t=t,
        seen_dt=np.zeros(n),
        ego=np.zeros((n, 2)),
        det=det,
        hulls=hulls,
        n_returns=np.full(n, 100.0),
        ground_z=rng.normal(0, 0.03, n),
        size_mean=np.array([4.63, 1.97, 1.74]),
        slips=False,
        cls="car",
        outlines=estimate.Outlines(
            np.arange(n),
            np.zeros(n, int),
            np.zeros(n),
            np.tile(ORIGIN, (n, 1)),
            np.array(normals),
            np.zeros((n, 2), bool),
        ),
    )
    return trk, truth


def _widths(trk, truth):
    return noise.widths(trk, truth[:, :3], SIZE)


def test_the_jacobian_covers_the_outlines():
    trk, truth = _car(n=6)
    covered = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0, 0], [1, 0]], bool)
    trk = replace(
        trk, outlines=replace(trk.outlines, dt=np.full(6, 0.03), covered=covered)
    )
    trk.outlines.normals[:, :, 2] = [0.05, -0.04]
    start = noise.START
    y = np.column_stack([truth + [0.3, 0.2, 0.1, 0.1], np.full((6, 2), 3.0)])
    ls = np.log(SIZE * 1.1)
    at = estimate.view(trk, y, np.exp(ls))
    v = np.r_[y.ravel(), ls]

    def r(v):
        return estimate.residuals(trk, v[:-3].reshape(-1, 6), v[-3:], at, start)

    # An outline with a covered end has no width, only its two edges.
    assert (r(v).group == estimate.GROUPS.index("width")).sum() == 2
    d = np.random.default_rng(0).normal(size=v.size)
    got = (r(v + 1e-6 * d).r - r(v - 1e-6 * d).r) / 2e-6
    np.testing.assert_allclose(r(v).J.toarray() @ d, got, atol=1e-5)


@pytest.mark.parametrize("who", ["detector", "returns"])
def test_the_outlines_say_whose_error_a_disagreement_is(who):
    """The same disagreement, about 0.4 m, once the detector's doing and once
    the returns'."""
    found = []
    for seed in range(8):
        trk, truth = _car(
            seed,
            det_sigma=0.4 if who == "detector" else 0.02,
            short=0.4 if who == "returns" else 0.0,
            width_sigma=0.05,
        )
        # The returns, too, are of the car, whose corners are round.
        w = _widths(trk, truth)
        found.append(replace(w, returns=w.returns - CORNER * w.rounding))
    share = noise.shares(found).detector
    for g in ("seen", "end", "side"):
        assert (share[g] > 0.8) if who == "detector" else (share[g] < 0.2)


def _judged(rng, side_detector, side_returns):
    """30 tracks of 20 images of each kind of face: both sources off by 0.3 m on
    the seen faces and the ends, by these many metres on the sides."""
    out = []
    for _ in range(30):
        detector, returns = rng.normal(0, 0.3, (2, 60))
        detector[40:] = rng.normal(0, 1, 20) * side_detector
        returns[40:] = rng.normal(0, 1, 20) * side_returns
        out.append(
            noise.Widths(
                np.arange(60.0),
                np.zeros(60, int),
                detector,
                returns,
                rng.normal(0, 0.1, (60, 2)),
                np.ones((60, 2)),
                np.repeat(np.eye(3), 20, axis=0),
            )
        )
    return out


def test_a_source_without_error_is_measured():
    found = _judged(np.random.default_rng(0), 0.0, 0.3)
    assert noise.undecided(found) == []
    assert noise.shares(found).detector["side"] == pytest.approx(0.02)


def test_recordings_that_cannot_say_whose_error_it_is_give_no_values(monkeypatch):
    """Both sources agree on the sides but not with the outlines, cut by what
    stands in front: nothing there tells the two apart."""
    rng = np.random.default_rng(0)
    found = _judged(rng, 0.0, 0.0)
    for w in found:
        cut = rng.normal(0.3, 0.2, 20)
        w.detector[40:] += cut + rng.normal(0, 0.02, 20)
        w.returns[40:] += cut + rng.normal(0, 0.02, 20)
    (unsure,) = noise.undecided(found)
    assert unsure.startswith("side (")
    monkeypatch.setattr(noise, "_compared", lambda tracks: found)
    with pytest.raises(noise.TooFewTracksError, match="side"):
        noise.measure([])


def test_outlines_size_a_car_the_returns_and_the_detector_get_wrong():
    trk, truth = _car(short=0.8)
    trk.det[:, 4] += 0.1  # by as much as the returns, they would cancel
    # Boxes and returns this wrong need a drive whose noise says they can be.
    start = estimate.Noise(
        sigma=dict(
            seen=0.08, end=0.33, side=0.08, top=0.19, bottom=0.10, yaw=0.05,
            width=0.2, bearing=0.2, acc=1.1, slip=estimate.SLIP, turn=0.075, climb=0.10,
            sink=estimate.SINK, size=0.29,
        ),
        memory_s=dict(seen=0.2, end=0.5, side=0.2, top=0.8, bottom=0.4, yaw=1.6, width=0.5, bearing=1.0),
        reach=dict(end=(1.9, -0.45), side=(-0.33, -0.31)),
        returns_seen=0.08,
        detector_top=(0.0, 0.0),
        detector_bottom=(0.0, 0.0),
    )  # fmt: skip
    size = np.array([3.7, 1.5, 1.5])
    blind = estimate.solve(
        replace(trk, outlines=estimate.Outlines.none()), truth, size, start
    )
    sighted = estimate.solve(trk, truth, size, start)
    assert abs(sighted.size[0] - SIZE[0]) < 0.6 * abs(blind.size[0] - SIZE[0])


def test_without_outlines_a_disagreement_is_split_evenly():
    tracks = []
    for seed in range(3):
        trk, truth = _car(seed)
        trk = replace(trk, outlines=estimate.Outlines.none())
        tracks.append((trk, truth, SIZE))
    got, _, unseen = noise.scales(tracks, rounds=1)
    assert got.sigma["seen"] == pytest.approx(got.returns_seen)
    assert {"width", "bearing"} <= set(unseen)
    with pytest.raises(noise.TooFewTracksError, match="width, bearing"):
        noise.measure(tracks)


def _length(trk, truth, covered):
    # The outlines lead: the detector and the returns are far less sure.
    dull = {g: 0.4 for g in ("seen", "end", "side")}
    sharp = replace(
        noise.START,
        sigma={**noise.START.sigma, **dull, "width": 0.05, "bearing": 0.05},
        returns_seen=0.4,
    )
    trk = replace(trk, outlines=replace(trk.outlines, covered=covered))
    return estimate.solve(trk, truth, SIZE, sharp).size[0]


def _cut(trk, edges, by):
    """The outlines with these edges `by` metres further in (out: below 0)."""
    normals = trk.outlines.normals.copy()
    for e in edges:
        a = (by if e else -by) / 18
        c, s = np.cos(a), np.sin(a)
        normals[:, e, :2] = normals[:, e, :2] @ np.array([[c, s], [-s, c]])
    return replace(trk, outlines=replace(trk.outlines, normals=normals))


@pytest.mark.parametrize("edges", [(0,), (1,), (0, 1)])
def test_a_covered_end_shortens_nothing_and_a_free_one_does(edges):
    whole, truth = _car(turning=False)
    n = len(truth)
    none, covered = np.zeros((n, 2), bool), np.zeros((n, 2), bool)
    covered[:, list(edges)] = True
    right = _length(whole, truth, none)
    # Something stands before 0.8 m of the car.
    trk = _cut(whole, edges, 0.8)
    assert _length(trk, truth, none) < right - 0.15
    assert _length(trk, truth, covered) > right - 0.05


def test_an_outline_covered_at_both_ends_still_says_at_least_this_wide():
    whole, truth = _car(turning=False)
    both = np.ones((len(truth), 2), bool)
    right = _length(whole, truth, ~both)
    assert _length(_cut(whole, (0, 1), -0.8), truth, both) > right + 0.15


def test_only_returns_nearer_than_the_vehicle_cover_its_end():
    """A pole a metre before a car's left end; a wall ten behind it."""
    scanner = get_sensor_model("vlp32c")
    at, psi = np.array([0.0, 20.0, 0.8]), 0.0  # side-on, 20 m ahead of the camera
    normals = _outline(at, psi, SIZE)
    o = outlines.Outline("CAM", 0.0, ORIGIN, normals)
    box = Box3D(cx=0.0, cy=20.0, cz=0.8, w=1.9, l=4.5, h=1.6, heading=0.0)
    x = np.linspace(-2.25, 2.25, 60)
    own = np.column_stack([x, np.full(60, 19.05), np.zeros(60)])

    def beyond(range_m, z, step=0.5):
        """Eight returns `step` azimuth steps outside the left edge."""
        way = np.array([normals[0, 1], -normals[0, 0]])
        way *= np.sign(way[1])
        way = way + np.radians(scanner.azimuth_res_deg) * step * normals[0, :2]
        return np.column_stack([np.tile(ORIGIN[:2] + range_m * way, (8, 1)), z])

    def covered(*returns):
        seen = outlines.beside(o, np.concatenate(returns), box, scanner)
        looked = replace(o, beside=(seen,))
        return outlines.covered(looked, own, box, np.zeros(2)).tolist()

    low = np.linspace(0.3, 1.3, 8)
    pole, wall = beyond(18.0, low), beyond(30.0, np.linspace(0.0, 1.0, 8))
    assert covered(pole) == [True, False]
    assert covered(wall) == [False, False]
    assert covered(pole, wall) == [True, False]  # it hides half of what is there
    assert covered(pole[:2], wall) == [False, False]
    assert covered(beyond(18.0, low, step=1.5)) == [False, False]  # well beside it
    assert covered(beyond(18.0, low + 3)) == [False, False]  # over its roof
    assert not outlines.covered(o, own, box, np.zeros(2)).any()  # nobody looked


def test_the_vehicles_own_returns_are_moved_to_the_images_time():
    scanner = get_sensor_model("vlp32c")
    own = np.array([[-2.0, 19.05, -0.05], [2.0, 19.05, -0.05]])
    normals = _outline(np.array([0.0, 20.0, 0.8]), 0.0, SIZE)
    box = Box3D(cx=0.0, cy=20.0, cz=0.8, w=1.9, l=4.5, h=1.6, heading=0.0)
    beside = outlines.Beside(
        np.array([0]), np.array([19.0]), np.array([-0.03]), scanner
    )
    o = outlines.Outline("CAM", 0.05, ORIGIN, normals, (beside,))
    # 1 m further away by the time of the image: the return is before it.
    assert outlines.covered(o, own, box, np.array([0.0, 10.0]))[0]
    assert not outlines.covered(o, own, box, np.array([0.0, -10.0]))[0]


def test_an_image_with_a_covered_end_is_in_no_noise():
    trk, truth = _car()
    covered = np.zeros((len(truth), 2), bool)
    covered[:10, 0] = True
    got = _widths(replace(trk, outlines=replace(trk.outlines, covered=covered)), truth)
    assert len(got.t) == len(truth) - 10


def test_find_reads_a_tracks_outlines_from_its_masks(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT_URI", tmp_path.as_uri())
    ego_T_cam = np.eye(4)
    ego_T_cam[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    ego_T_cam[:3, 3] = [0.2, 0.0, 1.5]
    camera = CameraCalibration(
        "CAM",
        np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]]),
        ego_T_cam,
        width=640,
        height=480,
    )
    # 80 columns wide, right of the optical axis; the image 20 ms late.
    mask = np.zeros((480, 640), bool)
    mask[200:280, 360:440] = True
    records = [MaskletRecord(m, "CAM", "car", 1, (0,)) for m in ("m", "far")]
    write_mask("bag", "0000", "m", 0, mask)
    write_mask("bag", "0000", "far", 0, np.roll(mask, 150, axis=1))
    image = CameraFrame("CAM", 0, 1_020_000_000, "unused.jpg", (7,), np.eye(4))
    chunk = Chunk(
        FrameIndex([image]),
        MaskletIndex("bag", "0000", records),
        {r.masklet_id: r for r in records},
        {},
    )
    frame = TrackFrame(
        "t", "0000", 7, 1_000_000_000, "p", 10, 0, 1, 2, 4, 1.5, 0, "car", 1, True,
        True, supporting_masklet_ids=("m",),
    )  # fmt: skip
    found = outlines.find(
        "bag", {"t": [frame]}, {"0000": chunk}, Calibration({"CAM": camera}, {})
    )
    ((k, o),) = found["t"]
    assert (k, o.cam_id, o.dt) == (0, "CAM", pytest.approx(0.02))
    # At 10 m ahead the mask spans y = -(39.5..119.5) / 500 * 10.
    for y, inside in ((-0.78, False), (-0.80, True), (-2.38, True), (-2.40, False)):
        p = ego_T_cam[:3, 3] + [10.0, y, 0.0]
        assert ((o.normals @ (p - o.origin)) <= 0).all() == inside
