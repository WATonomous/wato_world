"""Re-running ingest: a bag whose every chunk has its manifest is skipped."""

from __future__ import annotations

import os
import json
from dataclasses import replace

import pytest

from wato_common import made_from
from wato_common.artifact_store import chunks_index_path, local_path, manifest_path
from wato_common.artifacts import gt_boxes
from wato_common.io.parquet_io import write_table
from wato_common.schemas import CHUNK_SCHEMA
from wato_ingest.config import load_config
from wato_ingest.pipeline import _recipe, bag_ingested, chunk_ingested, run_bag

BAG = "some_bag_mcap"
CONFIG = os.path.join(os.path.dirname(__file__), "..", "config", "ingest.yaml")


@pytest.fixture(autouse=True)
def artifact_root(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT_URI", f"file://{tmp_path}")


def _index(*chunk_ids):
    write_table(
        [
            dict(
                bag_id=BAG,
                chunk_id=c,
                t_start_ns=0,
                t_end_ns=1,
                t_overlap_start_ns=0,
                t_overlap_end_ns=1,
            )
            for c in chunk_ids
        ],
        CHUNK_SCHEMA,
        chunks_index_path(BAG),
    )


def _manifest(chunk_id, extra_lidar=None, pose=None, lean=True):
    path = local_path(manifest_path(BAG, chunk_id))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cfg = load_config(CONFIG)
    lidars = list(cfg.topics.lidars.values())
    if extra_lidar:
        lidars.append(extra_lidar)
    made = replace(
        _recipe(cfg, "/nonexistent/some_bag.mcap", None),
        inputs={"recording": "7 bytes", "calibration": "the recording's"},
    )
    manifest = {
        **made_from.record("ingest", BAG, chunk_id, {made_from.OUTPUTS: made}),
        "topic_check": {
            "found_camera_images": [c.image for c in cfg.topics.cameras.values()],
            "found_lidars": lidars,
            "found_pose": [pose or cfg.topics.pose],
            **({"found_pose_lean": [cfg.topics.pose_lean]} if lean else {}),
        },
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh)


def test_a_bag_is_ingested_when_every_chunk_has_its_manifest():
    assert not bag_ingested(BAG)  # no chunk index
    _index("0000", "0001")
    _manifest("0000")
    assert chunk_ingested(BAG, "0000") and not chunk_ingested(BAG, "0001")
    assert not bag_ingested(BAG)
    assert bag_ingested(BAG, only_chunk="0000")
    _manifest("0001")
    assert bag_ingested(BAG)
    assert not bag_ingested(BAG, only_chunk="0002")


def test_an_ingested_bag_is_skipped_without_opening_it():
    _index("0000")
    _manifest("0000")
    # The bag isn't there: a skip must not read it (or rewrite bag_meta.json,
    # calibration.json or the chunk index).
    missing = "/nonexistent/some_bag.mcap"
    cfg = load_config(CONFIG)
    assert run_bag(bag_path=missing, cfg=cfg, config_path=CONFIG) == []
    with pytest.raises(Exception):
        run_bag(bag_path=missing, cfg=cfg, config_path=CONFIG, force=True)


@pytest.mark.parametrize("partial", [False, True])
def test_completed_chunks_with_other_sensors_cannot_be_silently_reused(partial):
    _index(*(("0000", "0001") if partial else ("0000",)))
    _manifest("0000", extra_lidar="/corner/points")
    with pytest.raises(ValueError, match="sensor selection differs"):
        run_bag(
            bag_path="/nonexistent/some_bag.mcap",
            cfg=load_config(CONFIG),
            config_path=CONFIG,
        )


def test_a_pose_topic_change_is_not_silently_reused():
    _index("0000")
    _manifest("0000", pose="/another/odometry")
    with pytest.raises(ValueError, match="differs"):
        run_bag(
            bag_path="/no/such.mcap",
            cfg=load_config(CONFIG),
            config_path=CONFIG,
            bag_id=BAG,
        )


def test_a_labelled_bag_refuses_another_pose_topic_even_forced():
    _index("0000")
    _manifest("0000", pose="/another/odometry")
    gt_boxes.write(BAG, [], [gt_boxes.GtInstant("annotator", 5)])
    with pytest.raises(ValueError, match="convert_labels"):
        run_bag(
            bag_path="/no/such.mcap",
            cfg=load_config(CONFIG),
            config_path=CONFIG,
            bag_id=BAG,
            force=True,
        )


def test_level_poses_are_not_reused_nor_tilted_under_labels():
    # A manifest from before topics.pose_lean says nothing of it.
    _index("0000")
    _manifest("0000", lean=False)
    with pytest.raises(ValueError, match="differs"):
        _rerun(load_config(CONFIG))
    gt_boxes.write(BAG, [], [gt_boxes.GtInstant("annotator", 5)])
    with pytest.raises(ValueError, match="tilt the world"):
        _rerun(load_config(CONFIG), force=True)


def _rerun(cfg, bag_path="/nonexistent/some_bag.mcap", **kw):
    return run_bag(
        bag_path=str(bag_path), cfg=cfg, config_path=CONFIG, bag_id=BAG, **kw
    )


def test_chunks_ingested_with_other_settings_are_not_reused():
    _index("0000")
    _manifest("0000")
    cfg = load_config(CONFIG)
    cfg.quality_thresholds["low_light_v_max"] = 1.0  # tags for a person only
    assert _rerun(cfg) == []
    cfg.max_cam_offset_ms += 1.0
    with pytest.raises(made_from.OutdatedOutputsError, match="max_cam_offset_ms was"):
        _rerun(cfg)


def test_another_recording_or_authored_calibration_is_not_ignored(tmp_path):
    _index("0000")
    _manifest("0000")
    bag = tmp_path / "bag.mcap"
    bag.write_bytes(b"7 bytes")
    assert _rerun(load_config(CONFIG), bag) == []
    with pytest.raises(made_from.OutdatedOutputsError, match="input calibration"):
        _rerun(load_config(CONFIG), bag, calibration_source=str(bag))
    bag.write_bytes(b"another recording")
    with pytest.raises(made_from.OutdatedOutputsError, match="input recording"):
        _rerun(load_config(CONFIG), bag)
