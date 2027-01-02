"""tracking end to end on staged chunks, and its per-track decisions.

Scene (world frame), 12 frames at 20 Hz, all fused proposals:
  P  a parked car at (0, 10): lifted only, instance "iP", confident
  M  a car driving +x at 10 m/s from (-10, 0): lidar_mos + lifted "iM" pairs
  X  a one-frame class-less lidar_mos blip at (30, 30): short and weak, dropped
Staged as one chunk, or as two sharing frames 4-7 (each chunk's own sweep
and instance ids, as upstream writes them).
"""

from __future__ import annotations

import dataclasses
import os

import numpy as np
import pyarrow as pa
import pytest

from wato_common import manifest
from wato_common.artifact_store import (
    chunk_root,
    chunks_index_path,
    ensure_local_dir,
    lidar_proc_index_path,
    local_path,
    proposals_path,
    track_confirmation_path,
)
from wato_common.artifacts import (
    ArtifactFormatError,
    detections_3d,
    proposals,
    tracks,
)
from wato_common.artifacts.detector_box import DetectorBox
from wato_common.artifacts.lidar_sweeps import WorldSweep, write_world
from wato_common.artifacts.proposals import Proposal
from wato_common.io.parquet_io import read_rows, write_table
from wato_common.made_from import OutdatedOutputsError
from wato_common.schemas import (
    CHUNK_SCHEMA,
    PROCESSED_SWEEPS_SCHEMA,
    PROPOSAL_SCHEMA,
    DetectorColumns,
    ProcessedSweepMeta,
)
from wato_tracking import detections, summary
from wato_tracking.config import ComponentConfig, MotionConfig, StrongConfig
from wato_tracking.pipeline import run

BAG = "b"
MS = 1_000_000
N = 12


@pytest.fixture(autouse=True)
def artifact_root(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT_URI", f"file://{tmp_path}")


def _t(k):
    return 1_000 * MS + k * 50 * MS


def _p(pid, sweep, cx, cy, provenance, members=(), k=None, **kw) -> Proposal:
    base = dict(
        proposal_id=pid,
        sweep_id=sweep,
        frame_id=sweep,
        sweep_ids=(sweep,),
        reference_timestamp_ns=_t(sweep if k is None else k),
        cx=cx,
        cy=cy,
        cz=0.8,
        w=1.8,
        l=4.4,
        h=1.6,
        heading=0.0,
        cls=kw.pop("cls", "car"),
        score=0.6,
        provenance=provenance,
        lidar_point_count=kw.pop("points", 40),
        member_proposal_ids=tuple(members),
    )
    base.update(kw)
    return Proposal(**base)


def _chunk_rows(chunk_id, ks, instance):
    """Proposals of frames ks, the chunk's sweeps numbered from 0."""
    rows = []
    for s, k in enumerate(ks):
        mx = -10.0 + 0.5 * k
        lp, lm = f"lifted-{instance}P-{s:06d}", f"lifted-{instance}M-{s:06d}"
        rows += [
            _p(
                lp,
                s,
                0.0,
                10.0,
                "lifted",
                k=k,
                lift_confidence=0.9,
                lidar_verified=True,
            ),
            _p(f"fused-{s:06d}-0", s, 0.0, 10.0, "fused", [lp], k=k),
            _p(f"mos-{s}", s, mx, 0.0, "lidar_mos", k=k, cls=None, motion_score=2.0),
            _p(lm, s, mx, 0.0, "lifted", k=k, lift_confidence=0.4, lidar_verified=True),
            _p(f"fused-{s:06d}-1", s, mx, 0.0, "fused", [f"mos-{s}", lm], k=k),
        ]
        if k == 3:
            rows += [
                _p("mos-99", s, 30.0, 30.0, "lidar_mos", k=k, cls=None, points=6),
                _p(
                    f"fused-{s:06d}-2",
                    s,
                    30.0,
                    30.0,
                    "fused",
                    ["mos-99"],
                    k=k,
                    cls=None,
                    points=6,
                ),
            ]
    proposals.write(BAG, chunk_id, rows)


def _index(*windows):
    """Chunks "0000", "0001", ... from (t_start, t_end, t_overlap_start,
    t_overlap_end) in ms."""
    write_table(
        [
            dict(
                bag_id=BAG,
                chunk_id=f"{i:04d}",
                t_start_ns=a * MS,
                t_end_ns=b * MS,
                t_overlap_start_ns=c * MS,
                t_overlap_end_ns=d * MS,
            )
            for i, (a, b, c, d) in enumerate(windows)
        ],
        CHUNK_SCHEMA,
        chunks_index_path(BAG),
    )


def _stage():
    _chunk_rows("0000", range(N), "i")
    _index((1_000, 1_600, 1_000, 1_600))


def _stage_two_chunks():
    # Frames 0-7 in chunk 0000, 4-7 again (as sweeps 0-3) and 8-11 in 0001:
    # shared span 1200-1350 ms, split at (1300 + 1250) / 2 = 1275 ms, so 0000
    # owns frames 0-5 and 0001 frames 6-11.
    _chunk_rows("0000", range(0, 8), "a")
    _chunk_rows("0001", range(4, N), "b")
    _index((1_000, 1_300, 1_000, 1_350), (1_250, 1_550, 1_200, 1_550))


def test_parked_and_moving_cars_are_tracked_and_the_blip_dropped():
    _stage()
    run(ComponentConfig(), bag_id=BAG)
    frames, summaries = tracks.read(BAG)
    assert len(summaries) == 2
    by_state = {s.motion_state: s for s in summaries}
    parked, moving = by_state["parked"], by_state["moving"]
    assert parked.n_frames == moving.n_frames == N
    assert parked.cls == moving.cls == "car"
    assert moving.frac_two_source == 1.0 and moving.frac_lidar_mos == 1.0
    assert parked.n_strong == N and moving.n_strong == N
    assert moving.net_displacement_m == pytest.approx(0.5 * (N - 1 - 2), abs=0.6)
    assert all(f.owned for f in frames)
    assert {f.proposal_id for f in frames if f.track_id == moving.track_id} == {
        f"fused-{k:06d}-1" for k in range(N)
    }
    # Skips without --force.
    run(ComponentConfig(), bag_id=BAG)
    run(ComponentConfig(), bag_id=BAG, force=True)
    assert len(tracks.read(BAG)[1]) == 2


def test_each_car_is_one_track_across_the_chunk_seam():
    _stage_two_chunks()
    run(ComponentConfig(), bag_id=BAG)
    frames, summaries = tracks.read(BAG)
    assert len(summaries) == 2
    for s in summaries:
        fs = [f for f in frames if f.track_id == s.track_id]
        assert s.track_id.startswith("0000-")
        assert {f.chunk_id for f in fs} == {"0000", "0001"}
        # 16 rows (4 instants seen by both chunks), one owned per instant.
        assert len(fs) == 16 and s.n_frames == N
        owned = sorted(f.reference_timestamp_ns for f in fs if f.owned)
        assert owned == [_t(k) for k in range(N)]
        assert {
            f.chunk_id for f in fs if f.owned and f.reference_timestamp_ns >= _t(6)
        } == {"0001"}
    moving = next(s for s in summaries if s.motion_state == "moving")
    assert moving.net_displacement_m == pytest.approx(0.5 * (N - 1 - 2), abs=0.6)


def test_a_track_only_the_non_owner_saw_is_dropped():
    # Chunk 0000 sees the cars at frames 6-7, which chunk 0001 owns; 0001
    # sees nothing.
    _chunk_rows("0000", range(6, 8), "a")
    proposals.write(BAG, "0001", [])
    _index((1_000, 1_300, 1_000, 1_350), (1_250, 1_550, 1_200, 1_550))
    run(ComponentConfig(), bag_id=BAG)
    assert tracks.read(BAG) == ([], [])


def test_missing_proposals_name_the_step_to_run():
    write_table(
        [
            dict(
                bag_id=BAG,
                chunk_id="0000",
                t_start_ns=0,
                t_end_ns=1,
                t_overlap_start_ns=0,
                t_overlap_end_ns=1,
            )
        ],
        CHUNK_SCHEMA,
        chunks_index_path(BAG),
    )
    with pytest.raises(FileNotFoundError, match="run proposal_generation"):
        run(ComponentConfig(), bag_id=BAG)


def test_lifted_instance_is_parsed_from_the_row_id():
    assert detections.instance_of("lifted-b9eb2372-6bd-000001") == "b9eb2372-6bd"


def test_strong_needs_two_sources_or_a_confident_dense_lift():
    def det(members, **lift):
        by_id = {
            "lifted-i-000001": _p("lifted-i-000001", 1, 0, 0, "lifted", **lift),
            "mos-1": _p("mos-1", 1, 0, 0, "lidar_mos", cls=None),
        }
        fused = _p("fused-000001-0", 1, 0, 0, "fused", members)
        return detections.detection(fused, by_id, StrongConfig())

    assert det(["mos-1", "lifted-i-000001"], lift_confidence=0.1).strong
    assert det(["lifted-i-000001"], lift_confidence=0.9, points=40).strong
    assert not det(["lifted-i-000001"], lift_confidence=0.9, points=5).strong
    assert not det(
        ["lifted-i-000001"], lift_confidence=0.9, points=30, lift_seed_point_count=19
    ).strong
    assert det(
        ["lifted-i-000001"], lift_confidence=0.9, points=30, lift_seed_point_count=20
    ).strong
    assert not det(["mos-1"]).strong
    assert det(["lifted-i-000001"], lift_confidence=0.9).key == "i"


def test_motion_state_is_further_than_its_own_size():
    cfg = MotionConfig()
    assert summary.motion_state(3, 5.0, 5.0, cfg) == "unknown"
    # A parked car whose one-sided box slid 1.8 m along it as the ego drove
    # past (largest side 4.7 m) is parked; 1 m net used to call it moving.
    assert summary.motion_state(100, 1.8 / 4.7, None, cfg) == "parked"
    # One that drove further than its own length moved.
    assert summary.motion_state(100, 6.0 / 4.7, None, cfg) == "moving"
    # A car that drove 3 m: less than its length, but its whole box went along.
    assert summary.motion_state(100, 3.0 / 4.7, 2.9, cfg) == "moving"
    assert summary.motion_state(100, 3.0 / 4.7, 0.4, cfg) == "parked"
    # The detector's boxes can cover only the time it stood.
    assert summary.motion_state(100, 6.0 / 4.7, 0.0, cfg) == "moving"


# --------------------------------------------------------------------------
# MS3D++ retroactive confirmation (config `confirmation`).


def _object_rows(chunk_id, objects, frames=range(N)):
    """Fused proposals for each object in each frame k of `frames` (chunk
    sweep = position in `frames`). An object is a dict: name, cls, xy(k),
    mos (a lidar_mos member), lifted (a lifted member), verified (the set of
    frames whose lift a LiDAR segment backs; None: no verdict at all), detected
    (the score of a detector box that joined it, in the first `seen` frames)."""
    rows = []
    for s, k in enumerate(frames):
        for j, o in enumerate(objects):
            x, y = o["xy"](k)
            members = []
            if o.get("mos"):
                members.append(f"mos-{o['name']}-{s}")
                rows.append(
                    _p(
                        members[-1],
                        s,
                        x,
                        y,
                        "lidar_mos",
                        k=k,
                        cls=None,
                        motion_score=2.0,
                    )
                )
            if o.get("lifted", True):
                members.append(f"lifted-i{o['name']}-{s:06d}")
                verified = o.get("verified")
                rows.append(
                    _p(
                        members[-1],
                        s,
                        x,
                        y,
                        "lifted",
                        k=k,
                        cls=o["cls"],
                        lift_confidence=0.9,
                        lidar_verified=None if verified is None else k in verified,
                        mask_agrees=(
                            k not in o.get("disagrees", ())
                            if verified and k in verified
                            else None
                        ),
                    )
                )
            box = None
            if o.get("detected") and s < o.get("seen", N):
                members.append(f"det-{o['name']}-{s}")
                box = DetectorBox(
                    source="fusion_detector",
                    id=members[-1],
                    **dict(cx=x, cy=y, cz=0.8, w=1.9, l=4.7, h=1.6, heading=0.0),
                    **dict(vx=0.0, vy=0.0, cls="car", score=o["detected"]),
                )
                rows.append(
                    _p(
                        members[-1],
                        s,
                        x,
                        y,
                        "fusion_detector",
                        k=k,
                        score=box.score,
                        detector=box,
                    )
                )
            rows.append(
                _p(
                    f"fused-{s:06d}-{j}",
                    s,
                    x,
                    y,
                    "fused",
                    members,
                    k=k,
                    cls=o["cls"],
                    detector=box,
                )
            )
    proposals.write(BAG, chunk_id, rows)


def _confirming() -> ComponentConfig:
    cfg = ComponentConfig()
    cfg.confirmation.enabled = True
    return cfg


def _parked(name="P", verified=frozenset(range(N)), cls="car"):
    return dict(
        name=name,
        cls=cls,
        xy=lambda k: (0.0, 10.0),
        verified=None if verified is None else set(verified),
    )


def _driving(name="M", verified=frozenset(range(N)), mos=False):
    return dict(
        name=name,
        cls="car",
        xy=lambda k: (-10.0 + 0.5 * k, 0.0),
        verified=set(verified),
        mos=mos,
    )


def _judged() -> dict[str, dict]:
    rows = read_rows(track_confirmation_path(BAG))
    return {(r["cls"], r["motion_state"]): r for r in rows}


def test_a_camera_only_car_no_lidar_segment_backs_is_unconfirmed():
    _object_rows("0000", [_parked(verified=()), _driving(mos=True, verified=())])
    _index((1_000, 1_600, 1_000, 1_600))
    run(_confirming(), bag_id=BAG)
    _, summaries = tracks.read(BAG)
    # The driving car's Step F motion makes every instant confident.
    assert [(s.motion_state, s.n_confident) for s in summaries] == [("moving", N)]
    judged = _judged()
    assert judged[("car", "parked")]["decision"] == "unconfirmed"
    assert judged[("car", "parked")]["n_lift_unverified"] == N
    assert judged[("car", "moving")]["decision"] == "kept"
    assert judged[("car", "moving")]["n_required"] == 7


@pytest.mark.parametrize("n_verified, kept", [(2, False), (3, True)])
def test_a_parked_vehicle_needs_three_confident_instants(n_verified, kept):
    _object_rows("0000", [_parked(verified=range(n_verified))])
    _index((1_000, 1_600, 1_000, 1_600))
    run(_confirming(), bag_id=BAG)
    frames, summaries = tracks.read(BAG)
    assert len(summaries) == int(kept)
    assert _judged()[("car", "parked")]["n_confident"] == n_verified
    # Each row carries its own verdict: label_refinement takes the track's
    # geometry from these.
    assert sorted(f.sweep_id for f in frames if f.confident) == (
        list(range(n_verified)) if kept else []
    )


@pytest.mark.parametrize("n_agree, kept", [(2, False), (3, True)])
def test_a_frame_boxed_on_what_the_mask_does_not_show_confirms_nothing(n_agree, kept):
    """A hedge in front of a car is a distinct segment in every frame."""
    _object_rows("0000", [_parked() | dict(disagrees=range(n_agree, N))])
    _index((1_000, 1_600, 1_000, 1_600))
    run(_confirming(), bag_id=BAG)
    row = _judged()[("car", "parked")]
    assert (row["n_confident"], row["n_confirming"]) == (N, n_agree)
    assert row["n_mask_disagrees"] == N - n_agree
    # Once confirmed, every verified frame still gives geometry.
    frames, _ = tracks.read(BAG)
    assert [f.confident for f in frames] == ([True] * N if kept else [])


@pytest.mark.parametrize("n_verified, kept", [(6, False), (7, True)])
def test_a_moving_vehicle_needs_seven_confident_instants(n_verified, kept):
    _object_rows("0000", [_driving(verified=range(n_verified))])
    _index((1_000, 1_600, 1_000, 1_600))
    run(_confirming(), bag_id=BAG)
    assert _judged()[("car", "moving")]["decision"] == (
        "kept" if kept else "unconfirmed"
    )


def _creeping(n_verified, n=10):
    """A car that drives 3 m in n frames, less than its length, with the
    detector's box on it in every one, too low to confirm it."""
    _object_rows(
        "0000",
        [
            _parked(verified=range(n_verified))
            | dict(xy=lambda k: (0.33 * k, 10.0), detected=0.29)
        ],
        frames=range(n),
    )
    _index((1_000, 1_600, 1_000, 1_600))
    run(_confirming(), bag_id=BAG)
    return _judged()[("car", "moving")]


@pytest.mark.parametrize("n_verified, kept", [(2, False), (4, True)])
def test_a_car_only_the_detector_saw_move_keeps_the_parked_count(n_verified, kept):
    row = _creeping(n_verified)
    assert row["net_displacement_m"] < row["max_side_m"]
    assert row["detector_travel_m"] > 1
    assert (row["n_confirming"], row["n_required"]) == (n_verified, 3)
    assert row["decision"] == ("kept" if kept else "unconfirmed")
    _, summaries = tracks.read(BAG)
    assert [s.motion_state for s in summaries] == ["moving"] * kept


def test_a_vehicle_too_short_to_judge_needs_the_moving_count():
    """Six instants with Step F motion in each: motion "unknown" (< 7), so it
    needs seven confident instants and cannot have them."""
    _object_rows("0000", [_driving(mos=True)], frames=range(6))
    _index((1_000, 1_600, 1_000, 1_600))
    run(_confirming(), bag_id=BAG)
    row = _judged()[("car", "unknown")]
    assert (row["n_confident"], row["n_required"], row["decision"]) == (
        6,
        7,
        "unconfirmed",
    )


def test_a_pedestrian_needs_one_confident_instant_standing_or_not():
    _object_rows("0000", [_parked(name="W", verified={4}, cls="pedestrian")])
    _index((1_000, 1_600, 1_000, 1_600))
    run(_confirming(), bag_id=BAG)
    (s,) = tracks.read(BAG)[1]
    assert (s.cls, s.motion_state, s.n_confident) == ("pedestrian", "parked", 1)


def test_confident_instants_are_counted_once_across_a_chunk_seam():
    """Frames 4-7 are in both chunks; each verified once per instant."""
    _object_rows("0000", [_parked()], frames=range(0, 8))
    _object_rows("0001", [_parked()], frames=range(4, N))
    _index((1_000, 1_300, 1_000, 1_350), (1_250, 1_550, 1_200, 1_550))
    run(_confirming(), bag_id=BAG)
    (s,) = tracks.read(BAG)[1]
    assert (s.n_frames, s.n_confident) == (N, N)


@pytest.mark.parametrize(
    "n_seen, score, kept", [(9, 0.3, 0), (10, 0.3, 1), (N, 0.29, 0)]
)
def test_ten_detector_boxes_confirm_beside_an_unverified_lift(n_seen, score, kept):
    _object_rows("0000", [_parked(verified=()) | dict(detected=score, seen=n_seen)])
    _index((1_000, 1_600, 1_000, 1_600))
    run(_confirming(), bag_id=BAG)
    frames, summaries = tracks.read(BAG)
    assert len(summaries) == kept
    assert _judged()[("car", "parked")]["n_detector_frames"] == (
        n_seen if score == 0.3 else 0
    )
    # Every box is still the lift's.
    assert not any(f.confident for f in frames)


@pytest.mark.parametrize("n_seen", [9, 10])
def test_left_over_boxes_alone_are_a_track_from_ten_on(n_seen):
    _object_rows("0000", [_driving(mos=True)])
    rows = proposals.read(BAG, "0000")
    for s in range(n_seen):
        name = f"far-{s}"
        at = DetectorBox(
            source="fusion_detector",
            id=name,
            **dict(cx=40.0, cy=40.0, cz=0.8, w=1.9, l=4.7, h=1.6, heading=0.0),
            **dict(vx=0.0, vy=0.0, cls="car", score=0.3),
        )
        place = (name, s, 40.0, 40.0, "fusion_detector")
        rows.append(_p(*place, score=0.3, lidar_point_count=0, detector=at))
    proposals.write(BAG, "0000", rows)
    _index((1_000, 1_600, 1_000, 1_600))
    run(_confirming(), bag_id=BAG)
    frames, summaries = tracks.read(BAG)
    assert len(summaries) == (2 if n_seen == 10 else 1)
    assert all(f.confident for f in frames)


def test_confirmation_without_verdicts_names_both_fixes():
    from wato_common.artifacts import ArtifactFormatError

    _object_rows("0000", [_parked(verified=None)])
    _index((1_000, 1_600, 1_000, 1_600))
    with pytest.raises(
        ArtifactFormatError, match="lifted.verification.*confirmation off"
    ):
        run(_confirming(), bag_id=BAG)


def test_without_confirmation_tracks_are_unchanged_and_still_judged():
    _stage()
    cfg = ComponentConfig()
    cfg.confirmation.enabled = False
    run(cfg, bag_id=BAG)
    _, summaries = tracks.read(BAG)
    assert len(summaries) == 2  # as test_parked_and_moving_cars_...
    judged = _judged()
    assert {r["decision"] for r in judged.values()} == {"kept", "short_weak"}
    assert all(r["n_required"] is None for r in judged.values())


def test_the_confirmation_table_is_a_listed_output():
    import json as _json

    _stage()
    run(ComponentConfig(), bag_id=BAG)
    with open(local_path(f"{chunk_root(BAG, '0000')}/manifest_tracking.json")) as fh:
        manifest = _json.load(fh)
    assert "track_confirmation" in manifest["outputs"]


def test_tracks_made_from_other_settings_or_proposals_are_not_reused():
    _stage()
    run(ComponentConfig(), bag_id=BAG)
    cfg = ComponentConfig()
    cfg.association.instance_bonus = 2.0
    with pytest.raises(OutdatedOutputsError, match="instance_bonus was 1.0"):
        run(cfg, bag_id=BAG)
    manifest.write(
        component="proposal_generation",
        bag_id=BAG,
        chunk_id="0000",
        filename=manifest.component_manifest_name("proposal_generation"),
    )
    with pytest.raises(OutdatedOutputsError, match="proposal_generation has changed"):
        run(ComponentConfig(), bag_id=BAG)


def _det_box(sweep, cx, cy):
    return DetectorBox(
        source="fusion_detector",
        id=f"det-{sweep:06d}-0",
        cx=cx,
        cy=cy,
        cz=0.8,
        w=1.9,
        l=4.7,
        h=1.7,
        heading=3.1,
        vx=10.0,
        vy=0.0,
        cls="car",
        score=0.4,
    )


def _join_detector(carry: bool):
    """The staged chunk with a detector box joined to the mover in every
    frame, carried on its rows or only named by them."""
    rows, boxes = [], []
    for p in proposals.read(BAG, "0000"):
        if p.proposal_id == f"fused-{p.sweep_id:06d}-1":
            b = _det_box(p.sweep_id, p.cx + 0.2, p.cy)
            boxes.append(b)
            rows.append(
                _p(
                    b.id,
                    p.sweep_id,
                    b.cx,
                    b.cy,
                    b.source,
                    detector=b if carry else None,
                )
            )
            p = dataclasses.replace(
                p,
                member_proposal_ids=(*p.member_proposal_ids, b.id),
                detector=b if carry else None,
            )
        rows.append(p)
    proposals.write(BAG, "0000", rows)
    return boxes


def test_the_detector_box_reaches_the_track_and_its_boxes_stay_as_proposed():
    _stage()
    run(ComponentConfig(), bag_id=BAG)
    without = tracks.read(BAG)[0]
    boxes = _join_detector(carry=True)
    run(ComponentConfig(), bag_id=BAG, force=True)
    frames, _ = tracks.read(BAG)
    assert [dataclasses.replace(f, detector=None) for f in frames] == without
    carried = [f.detector for f in frames if f.detector is not None]
    assert sorted(carried, key=lambda b: b.id) == boxes


def _as_written_before(boxes, cx_shift=0.0):
    """Drop the det_* columns, and write the detections the rows name."""
    uri = proposals_path(BAG, "0000")
    old = pa.schema(
        [f for f in PROPOSAL_SCHEMA if f.name not in DetectorColumns.model_fields]
    )
    write_table(read_rows(uri), old, uri)
    model = dict(x=0.0, y=9.0, z=0.8, w=1.9, l=4.7, h=1.7, rot=0.0, vx=0.0, vy=0.0)
    dets = [
        detections_3d.Detection3D(
            detection_id=b.id,
            sweep_id=k,
            frame_id=k,
            reference_timestamp_ns=_t(k),
            class_id=0,
            **{
                f: getattr(b, f)
                for f in ("cy", "cz", "w", "l", "h", "heading", "vx", "vy")
            },
            cx=b.cx + cx_shift,
            cls=b.cls,
            score=b.score,
            **{f"model_{f}": v for f, v in model.items()},
        )
        for k, b in enumerate(boxes)
    ]
    frames = [
        detections_3d.DetectorFrame(
            sweep_id=k,
            frame_id=k,
            reference_timestamp_ns=_t(k),
            status=detections_3d.OK,
            input_sweep_ids=(k,),
            world_T_model=np.eye(4),
        )
        for k in range(len(boxes))
    ]
    detections_3d.write(BAG, "0000", frames, dets)


def test_proposals_from_before_the_detector_box_was_carried_recover_it():
    _stage()
    boxes = _join_detector(carry=False)
    _as_written_before(boxes)
    run(ComponentConfig(), bag_id=BAG)
    carried = [f.detector for f in tracks.read(BAG)[0] if f.detector is not None]
    assert sorted(carried, key=lambda b: b.id) == boxes


def test_old_proposals_whose_detections_changed_since_name_the_rerun():
    _stage()
    _as_written_before(_join_detector(carry=False), cx_shift=0.5)
    with pytest.raises(ArtifactFormatError, match="re-run proposal_generation"):
        run(ComponentConfig(), bag_id=BAG)


def _stage_sweeps(objects):
    """A world sweep per staged frame, 60 returns on each object."""
    rng = np.random.default_rng(0)
    metas = []
    ensure_local_dir(local_path(f"{chunk_root(BAG, '0000')}/lidar_proc"))
    for k in range(N):
        ends = []
        for o in objects:
            at = np.array([*o["xy"](k), 0.8]) + rng.uniform(-0.6, 0.6, (60, 3))
            ends.append(at)
        xyz = np.concatenate(ends)
        sweep = WorldSweep(
            x=xyz[:, 0],
            y=xyz[:, 1],
            z=xyz[:, 2],
            intensity=np.ones(len(xyz), np.float32),
            origin=np.array([0.0, 0.0, 1.8]),
        )
        metas.append(
            ProcessedSweepMeta(
                bag_id=BAG,
                chunk_id="0000",
                sweep_id=k,
                lidar_id="top",
                reference_timestamp_ns=_t(k),
                n_points_total=len(xyz),
                n_points_static=len(xyz),
                n_points_dynamic=0,
                world_path=write_world(BAG, "0000", k, sweep),
                dynamic_mask_path="",
                has_intensity=True,
                deskewed=True,
                frame_id=k,
            ).model_dump()
        )
    write_table(metas, PROCESSED_SWEEPS_SCHEMA, lidar_proc_index_path(BAG, "0000"))


def _detector_ran(at=(0.0, 0.0, 0.0), boxes=(), n_ok=N):
    """detection_3d's frames with the model's frame at `at`, and its boxes:
    (class, x, y) in every frame. n_ok: the first frames it ran on."""
    pose = np.eye(4)
    pose[:3, 3] = at
    frames = [
        detections_3d.DetectorFrame(
            sweep_id=k,
            frame_id=k,
            reference_timestamp_ns=_t(k),
            status=detections_3d.OK if k < n_ok else detections_3d.MISSING_CAMERA,
            input_sweep_ids=(k,) if k < n_ok else (),
            world_T_model=pose if k < n_ok else None,
        )
        for k in range(N)
    ]
    dets = []
    for k in range(N):
        for i, (cls, x, y) in enumerate(boxes):
            sizes = dict(w=2.5, l=6.0, h=2.0)
            dets.append(
                detections_3d.Detection3D(
                    detection_id=f"d-{k}-{i}",
                    sweep_id=k,
                    frame_id=k,
                    reference_timestamp_ns=_t(k),
                    cx=x,
                    cy=y,
                    cz=0.8,
                    heading=0.0,
                    vx=0.0,
                    vy=0.0,
                    class_id=detections_3d.CLASSES.index(cls),
                    cls=cls,
                    score=0.1,
                    model_x=x,
                    model_y=y,
                    model_z=0.8,
                    model_rot=0.0,
                    model_vx=0.0,
                    model_vy=0.0,
                    **sizes,
                    **{f"model_{n}": v for n, v in sizes.items()},
                )
            )
    detections_3d.write(BAG, "0000", frames, dets)


def _stage_parked(**seen) -> ComponentConfig:
    """Two parked cars (A, B) with enough verified frames to be confirmed;
    seen: the score of a detector box in that one's first frame."""
    objects = [
        dict(name=name, cls="car", xy=lambda k, xy=xy: xy, verified=set(range(N)))
        | dict(detected=seen.get(name), seen=1)
        for name, xy in PARKED.items()
    ]
    _object_rows("0000", objects)
    _index((1_000, 1_600, 1_000, 1_600))
    _stage_sweeps(objects)
    return ComponentConfig()


PARKED = dict(A=(20.0, 0.0), B=(0.0, 20.0))


def _kept() -> set[str]:
    at = {(round(f.cx), round(f.cy)) for f in tracks.read(BAG)[0]}
    return {name for name, xy in PARKED.items() if xy in at}


def test_a_vehicle_the_detector_never_saw_goes_and_one_box_keeps_it():
    cfg = _stage_parked(A=0.1)
    _detector_ran()
    run(cfg, bag_id=BAG)
    assert _kept() == {"A"}
    rows = read_rows(track_confirmation_path(BAG))
    assert sorted((r["decision"], r["n_unseen_in_range"]) for r in rows) == [
        ("kept", None),
        ("unseen_vehicle", N),
    ]
    cfg.false_vehicles.enabled = False
    run(cfg, bag_id=BAG, force=True)
    assert _kept() == {"A", "B"}


@pytest.mark.parametrize("at", [(0.0, 90.0, 0.0), (0.0, 0.0, 9.0), None])
def test_a_vehicle_the_detector_could_not_see_stays(at):
    """Too far off, too low, or the detector never ran."""
    cfg = _stage_parked()
    if at is not None:
        _detector_ran(at)
    run(cfg, bag_id=BAG)
    assert _kept() == {"A", "B"}


@pytest.mark.parametrize("n_ok, kept", [(6, {"A", "B"}), (7, set())])
def test_it_takes_as_many_instants_to_disbelieve_a_vehicle_as_to_believe_it(n_ok, kept):
    cfg = _stage_parked()
    assert cfg.confirmation.min_confident_vehicle == 7
    _detector_ran(n_ok=n_ok)
    run(cfg, bag_id=BAG)
    assert _kept() == kept


def test_a_trailer_of_the_detectors_on_the_same_returns_counts_as_seen():
    cfg = _stage_parked()
    _detector_ran(boxes=[("trailer", *PARKED["A"]), ("barrier", *PARKED["B"])])
    run(cfg, bag_id=BAG)
    assert _kept() == {"A"}


def test_a_record_that_cannot_be_saved_fails_the_run():
    """The outputs are written; without the record nothing says what made them."""
    _stage()
    blocked = local_path(f"{chunk_root(BAG, '0000')}/manifest_tracking.json.tmp")
    os.makedirs(blocked)
    with pytest.raises(RuntimeError, match="manifest_tracking.json.*IsADirectoryError"):
        run(ComponentConfig(), bag_id=BAG)
    os.rmdir(blocked)
    with pytest.raises(OutdatedOutputsError, match="left no manifest"):
        run(ComponentConfig(), bag_id=BAG)
