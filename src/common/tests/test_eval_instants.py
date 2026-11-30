"""wato_common.eval.instants.scored_gts: which ground truth is scored."""

from __future__ import annotations

import numpy as np

from wato_common.artifacts.gt_boxes import GtBox
from wato_common.eval.instants import scored_gts


def _gt(iid, cx, cy, **kw) -> GtBox:
    f = dict(
        source="annotator",
        timestamp_ns=1,
        instance_id=iid,
        cx=cx,
        cy=cy,
        cz=0.8,
        w=1.8,
        l=4.0,
        h=1.6,
        heading=0.0,
        cls="car",
        source_class="car",
        motion_state="parked",
    )
    f.update(kw)
    return GtBox(**f)


def test_unsure_unseen_and_in_region_boxes_are_ignored():
    region = _gt(
        "r",
        30,
        0,
        w=20,
        l=20,
        h=4,
        cls=None,
        source_class="ignore_region",
        motion_state=None,
        ignore_region=True,
    )
    boxes = [
        _gt("seen", 0, 0),
        _gt("unsure", 5, 0, unsure=True),
        _gt("unseen", 0, 10),
        _gt("in_region", 30, 2),
        region,
    ]
    pts = np.array([[0, 0, 0.8], [5, 0, 0.8], [30, 2, 0.8]])
    s = scored_gts(boxes, np.zeros(2), pts)
    assert [g.cls for g in s] == ["car", None, None, None, None]
    assert [g.region for g in s] == [False, False, False, False, True]
    assert abs(s[3].range_m - np.hypot(30, 2)) < 1e-9
