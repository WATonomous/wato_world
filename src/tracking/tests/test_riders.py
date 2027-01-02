"""riders.py: a person and the two-wheeler they ride are one object."""

from __future__ import annotations

from dataclasses import replace

import pytest

from wato_common.artifacts.detector_box import DetectorBox
from wato_common.artifacts.proposals import Proposal
from wato_tracking import places, riders
from wato_tracking.detections import DetFrame, Detection
from wato_tracking.tracker import Observation

MS = 1_000_000


def _obs(
    k, cls, x, y=0.0, size=None, velocity=(0.0, 0.0, 0.0), detector=None, mask="m"
):
    length, width, height = size or (
        (0.73, 0.67, 1.77) if cls == "pedestrian" else (1.7, 0.6, 1.28)
    )
    p = Proposal(
        proposal_id=f"{cls}-{k}",
        sweep_id=k,
        frame_id=k,
        sweep_ids=(k,),
        reference_timestamp_ns=k * 100 * MS,
        cx=x,
        cy=y,
        cz=height / 2,
        w=width,
        l=length,
        h=height,
        heading=0.0,
        cls=cls,
        score=0.5,
        provenance="fused",
        supporting_masklet_ids=(mask,),
        detector=detector,
    )
    d = Detection(p, strong=True, key=None, two_source=False, has_lidar_mos=False)
    frame = DetFrame(k, p.reference_timestamp_ns, (d,))
    return Observation(frame, d, d.box, velocity, places.place(d))


def _track(cls, xs, start=0, **kw):
    return [_obs(start + i, cls, x, **kw) for i, x in enumerate(xs)]


def _find(**tracks):
    lines = {t: obs for t, (_, obs) in tracks.items()}
    return riders.find(lines, {t: cls for t, (cls, _) in tracks.items()}, 3)


def _steps(n, by, at=0.0):
    return [at + by * i for i in range(n)]


def test_a_person_and_a_bicycle_that_drive_together_are_one():
    xs = _steps(20, 0.4)
    assert _find(
        p=("pedestrian", _track("pedestrian", xs)),
        b=("bicycle", _track("bicycle", xs, y=0.1)),
    ) == [["p", "b"]]


@pytest.mark.parametrize("by", [0.0, 0.05])
def test_standing_beside_a_bicycle_is_not_riding(by):
    """Together all along, but neither moved further than its own size."""
    xs = _steps(20, by)
    assert not _find(
        p=("pedestrian", _track("pedestrian", xs)),
        b=("bicycle", _track("bicycle", xs)),
    )


def test_a_cyclist_who_passes_someone_walking_takes_nobody_along():
    assert not _find(
        p=("pedestrian", _track("pedestrian", _steps(40, 0.15))),
        b=("bicycle", _track("bicycle", _steps(40, 0.5, at=-7.0))),
    )


def test_walking_past_a_parked_bicycle_is_not_riding():
    assert not _find(
        p=("pedestrian", _track("pedestrian", _steps(40, 0.15, at=-3.0))),
        b=("bicycle", _track("bicycle", _steps(40, 0.0))),
    )


def test_one_who_waits_stays_a_rider():
    """The bicycle has another id while it waits: the same two-wheeler."""
    ride = _steps(15, 0.4)
    wait = [ride[-1]] * 15
    assert _find(
        p=("pedestrian", _track("pedestrian", ride + wait)),
        b=("bicycle", _track("bicycle", ride)),
        m=("motorcycle", _track("motorcycle", wait, start=15)),
        far=("bicycle", _track("bicycle", _steps(30, 0.4), y=5.0)),
    ) == [["p", "b", "m"]]


def test_a_car_is_nobodys_bicycle():
    xs = _steps(20, 0.4)
    assert not _find(
        p=("pedestrian", _track("pedestrian", xs)), c=("car", _track("car", xs))
    )


def _keyed(obs):
    return {("0000", o.frame.sweep_id): o for o in obs}


def test_the_box_holds_both_and_the_class_is_the_two_wheelers():
    person = _obs(0, "pedestrian", 0.1, mask="person")
    bicycle = _obs(0, "bicycle", 0.0, mask="bicycle")
    lifted = replace(
        person.det, proposal=replace(person.det.proposal, cz=1.3), lift_verified=True
    )
    both = riders.join(
        [
            ("pedestrian", _keyed([replace(person, det=lifted)])),
            ("bicycle", _keyed([bicycle])),
        ]
    )[("0000", 0)].det
    p = both.proposal
    assert (p.cx, p.l, p.w, p.cls) == (0.0, 1.7, 0.6, "bicycle")
    assert p.cz - p.h / 2 == pytest.approx(0.0)
    assert p.cz + p.h / 2 == pytest.approx(1.3 + 1.77 / 2)
    assert set(p.supporting_masklet_ids) == {"person", "bicycle"}
    assert both.confident


def _det_box(cls):
    return DetectorBox("bevfusion", "d", 0, 0, 0.9, 0.7, 1.8, 1.7, 2.0, 0, 0, cls, 0.5)


def test_where_only_the_person_was_seen_the_box_is_still_the_two_wheelers():
    """As long and wide as its own rows, not its class's mean; along the way it
    drives, or as the detector's box of the two-wheeler."""
    bicycle = _obs(0, "motorcycle", 0.0, size=(1.5, 0.5, 1.2))
    drives = _obs(1, "pedestrian", 1.0, velocity=(0.0, 4.0, 0.0))
    seen = _obs(2, "pedestrian", 2.0, detector=_det_box("bicycle"))
    person = _obs(3, "pedestrian", 3.0, detector=_det_box("pedestrian"))
    out = riders.join(
        [
            ("motorcycle", _keyed([bicycle])),
            ("pedestrian", _keyed([drives, seen, person])),
        ]
    )
    boxes = [out[("0000", k)].det.proposal for k in range(4)]
    assert [(b.l, b.w) for b in boxes] == [(1.5, 0.5)] * 4
    assert boxes[1].heading == pytest.approx(1.5708, abs=1e-3)
    assert boxes[2].heading == 2.0 and boxes[2].detector is not None
    assert boxes[3].detector is None
    assert [b.cls for b in boxes] == ["motorcycle", None, None, None]
