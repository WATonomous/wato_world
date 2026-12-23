"""Smoke tests for the perception_2d pipeline.

Contract (fail-loud): when a required ML model is unavailable, the pipeline
RAISES rather than emitting degraded placeholder output.  Orchestration logic
(skip/force, parquet writing) is exercised via the empty-frame path, which
writes valid empty parquets without touching any model.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image as PILImage

from wato_common.artifact_store import chunk_root, local_path, poses_path
from wato_common.artifacts import calibration, frame_index, masklets
from wato_common.artifacts.calibration import Calibration, CameraCalibration
from wato_common.io.parquet_io import write_table
from wato_common.made_from import OutdatedOutputsError
from wato_common.schemas import POSES_SCHEMA, FrameIndexRow
from wato_perception_2d.config import ComponentConfig
from wato_perception_2d.pipeline import run


# ---------------------------------------------------------------------------
# Fixtures: minimal bag + chunk artifact tree in tmp_path
# ---------------------------------------------------------------------------


def _make_bag(tmp_path, monkeypatch, *, valid_camera: bool):
    """Create the minimum artifact tree for one bag / one chunk / one camera.

    valid_camera=False makes FrameIndex drop the frame, so the pipeline takes
    the model-free empty-output path.
    """
    monkeypatch.setenv("ARTIFACT_ROOT_URI", f"file://{tmp_path}")

    bag_id = "smoke_bag"
    chunk_id = "chunk_0000"

    bag_root = tmp_path / "raw" / bag_id
    chunks_dir = bag_root / "chunks" / chunk_id
    frames_dir = chunks_dir / "frames" / "cam_front"
    frames_dir.mkdir(parents=True, exist_ok=True)
    (chunks_dir / "lidar").mkdir(parents=True, exist_ok=True)

    calibration.write(
        bag_id,
        Calibration(
            cameras={
                "cam_front": CameraCalibration(
                    cam_id="cam_front",
                    K=np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]]),
                    ego_T_cam=np.eye(4),
                )
            },
            lidars={},
        ),
    )

    chunks_tbl = pa.table({"chunk_id": [chunk_id], "bag_id": [bag_id]})
    pq.write_table(chunks_tbl, str(bag_root / "chunks" / "index.parquet"))

    img_path = str(frames_dir / "000000.jpg")
    PILImage.fromarray(np.zeros((480, 640, 3), dtype=np.uint8)).save(img_path)

    write_table(
        [
            {
                "bag_id": bag_id,
                "chunk_id": chunk_id,
                "timestamp_ns": 0,
                **dict.fromkeys(("x", "y", "z", "qx", "qy", "qz"), 0.0),
                "qw": 1.0,
                "world_T_ego_flat": np.eye(4).ravel().tolist(),
                "source": "/odom",
                "valid": True,
                "interval_drop_reason": None,
            }
        ],
        POSES_SCHEMA,
        poses_path(bag_id, chunk_id),
    )
    frame_index.write(
        bag_id,
        chunk_id,
        [
            FrameIndexRow(
                frame_id="f0",
                bag_id=bag_id,
                chunk_id=chunk_id,
                sweep_id=0,
                lidar_id="lidar_top",
                lidar_path="",
                reference_timestamp_ns=0,
                cam_id="cam_front",
                image_path=img_path,
                camera_seq=0,
                camera_timestamp_ns=0,
                valid_camera=valid_camera,
                valid_pose=True,
            )
        ],
    )

    lidar_tbl = pa.table(
        {
            "sweep_id": pa.array([], type=pa.int64()),
            "valid": pa.array([], type=pa.bool_()),
            "world_path": pa.array([], type=pa.string()),
            "dynamic_mask_path": pa.array([], type=pa.string()),
        }
    )
    pq.write_table(lidar_tbl, str(chunks_dir / "lidar_proc_index.parquet"))

    return bag_id, chunk_id, tmp_path


@pytest.fixture()
def live_bag(tmp_path, monkeypatch):
    """A bag with a real, valid frame — running it needs the ML models."""
    return _make_bag(tmp_path, monkeypatch, valid_camera=True)


@pytest.fixture()
def empty_bag(tmp_path, monkeypatch):
    """A bag whose only frame is invalid → model-free empty-output path."""
    return _make_bag(tmp_path, monkeypatch, valid_camera=False)


# ---------------------------------------------------------------------------
# Fail-loud contract
# ---------------------------------------------------------------------------


def test_fixed_mode_raises_without_models(live_bag, tmp_path):
    """Fixed-vocab mode skips Florence-2 but still needs SAM2 → loud failure."""
    bag_id, _, _ = live_bag
    cfg = ComponentConfig()
    cfg.discovery.backend = "fixed"
    cfg.discovery.fixed_classes = ["car"]
    cfg.depth.enabled = False  # isolate the failure to tracking
    # Missing even where data/models is mounted (the dev image).
    cfg.segmentation.checkpoint = str(tmp_path / "missing_sam2.pt")

    with pytest.raises(RuntimeError):
        run(cfg, bag_id=bag_id)


def test_missing_tracking_weights_fail_before_the_depth_pass(
    live_bag, tmp_path, monkeypatch
):
    """The tracking pass loads its weights after a chunk's depth pass, so a
    missing YOLO checkpoint must be caught before DA-V2 is even built."""
    from wato_perception_2d import pipeline

    class _DepthMustNotRun:
        def __init__(self, *a, **k):
            raise AssertionError("depth pass started before the weights check")

    monkeypatch.setattr(pipeline, "sam2_importable", lambda: True)
    monkeypatch.setattr(pipeline, "yolo_importable", lambda: True)
    monkeypatch.setattr(pipeline, "DepthAnythingV2", _DepthMustNotRun)
    sam2_ckpt = tmp_path / "sam2.pt"
    sam2_ckpt.write_bytes(b"")
    bag_id, _, _ = live_bag
    cfg = ComponentConfig()
    cfg.segmentation.checkpoint = str(sam2_ckpt)
    cfg.detection.yolo.checkpoint = str(tmp_path / "missing_yolo26x.pt")

    with pytest.raises(RuntimeError, match="missing_yolo26x.pt"):
        run(cfg, bag_id=bag_id)


# ---------------------------------------------------------------------------
# Orchestration (model-free empty-output path)
# ---------------------------------------------------------------------------


def test_cuda_cleanup_is_checked_before_depth(live_bag, monkeypatch):
    from wato_perception_2d import pipeline

    monkeypatch.setattr(pipeline, "sam2_importable", lambda: True)
    monkeypatch.setattr(pipeline, "yolo_importable", lambda: True)
    monkeypatch.setattr(pipeline, "_check_tracking_weights", lambda *args: None)

    def broken_extension(device):
        raise RuntimeError("extension kernel unavailable")

    def unexpected_depth(*args, **kwargs):
        raise AssertionError("depth started before CUDA cleanup check")

    monkeypatch.setattr(pipeline, "check_sam2_cuda_extension", broken_extension)
    monkeypatch.setattr(pipeline, "DepthAnythingV2", unexpected_depth)
    bag_id, _, _ = live_bag
    with pytest.raises(RuntimeError, match="extension kernel unavailable"):
        run(ComponentConfig(), bag_id=bag_id)


def test_pipeline_writes_valid_parquets(empty_bag):
    """Empty-frame chunk writes non-corrupt (empty) parquets, no models needed."""
    from wato_common.artifact_store import (
        detections_2d_path,
        local_path,
        tracklets_2d_path,
    )

    bag_id, chunk_id, _ = empty_bag
    run(ComponentConfig(), bag_id=bag_id)

    det_path = local_path(detections_2d_path(bag_id, chunk_id))
    trk_path = local_path(tracklets_2d_path(bag_id, chunk_id))
    assert os.path.exists(det_path)
    assert os.path.exists(trk_path)
    assert pq.read_table(det_path).schema is not None
    assert pq.read_table(trk_path).schema is not None


def _manifest(root, bag_id, chunk_id):
    path = root / "raw" / bag_id / "chunks" / chunk_id / "manifest_perception_2d.json"
    return json.loads(path.read_text())


def test_descriptors_are_written_only_when_enabled(empty_bag):
    bag_id, chunk_id, root = empty_bag
    run(ComponentConfig(), bag_id=bag_id)
    assert not masklets.embeddings_exist(bag_id, chunk_id)
    assert "masklet_embeddings" not in _manifest(root, bag_id, chunk_id)["outputs"]

    cfg = ComponentConfig()
    cfg.embeddings.enabled = True
    run(cfg, bag_id=bag_id, force=True)
    assert masklets.embeddings_exist(bag_id, chunk_id)
    assert "masklet_embeddings" in _manifest(root, bag_id, chunk_id)["outputs"]

    # Off again: the masks are new, so the old descriptors must not outlive
    # them for tracking to read.
    run(ComponentConfig(), bag_id=bag_id, force=True)
    assert not masklets.embeddings_exist(bag_id, chunk_id)


@pytest.mark.parametrize("enabled", [False, True])
def test_dino_weights_are_checked_only_when_enabled(tmp_path, monkeypatch, enabled):
    from wato_perception_2d import pipeline

    checked = []
    monkeypatch.setattr(pipeline, "check_dino_model", checked.append)
    cfg = ComponentConfig()
    cfg.segmentation.checkpoint = str(tmp_path / "sam2.pt")
    (tmp_path / "sam2.pt").write_bytes(b"")
    cfg.embeddings.enabled = enabled
    pipeline._check_tracking_weights(cfg, detector=None)
    assert checked == (["dinov2_vitl14"] if enabled else [])


def test_embed_writes_descriptors_with_the_pass_off(empty_bag, monkeypatch):
    from wato_perception_2d import pipeline

    monkeypatch.setattr(pipeline, "check_dino_model", lambda model: None)
    bag_id, chunk_id, _ = empty_bag
    run(ComponentConfig(), bag_id=bag_id)
    pipeline.embed(ComponentConfig(), bag_id=bag_id)
    assert masklets.embeddings_exist(bag_id, chunk_id)


def test_manifest_records_effective_config_including_runtime_override(empty_bag):
    bag_id, chunk_id, root = empty_bag
    cfg = ComponentConfig()
    cfg.segmentation.refinement.enabled = True
    run(cfg, bag_id=bag_id)
    path = root / "raw" / bag_id / "chunks" / chunk_id / "manifest_perception_2d.json"
    manifest = json.loads(path.read_text())
    assert manifest["effective_config"]["segmentation"]["refinement"]["enabled"] is True
    from wato_perception_2d.pipeline import _default_device

    from wato_perception_2d.models._sam2_runtime import installed_sam2_commit

    assert manifest["mask_propagation"] == {
        "backend": "dam4sam",
        "sam2_commit": installed_sam2_commit(),
        "dam4sam_commit": "67d5dfe86d8ae7b557193231c6058a46f5c0c490",
        "adapter_version": 2,
        "mask_semantics": "independent",
        "cuda_hole_filling": _default_device() == "cuda",
    }


def test_resume_rejects_mixed_mask_policies(empty_bag):
    from wato_perception_2d.pipeline import _save_cam_partial, _load_cam_partial

    bag_id, chunk_id, _ = empty_bag
    cfg = ComponentConfig()
    _save_cam_partial(bag_id, chunk_id, "cam_front", [], cfg, "cuda")
    assert _load_cam_partial(bag_id, chunk_id, "cam_front", cfg, "cuda") == []
    cfg.segmentation.refinement.enabled = True
    with pytest.raises(RuntimeError, match="avoid mixing mask policies"):
        _load_cam_partial(bag_id, chunk_id, "cam_front", cfg, "cuda")
    cfg.segmentation.refinement.enabled = False
    cfg.segmentation.backend = "sam2"
    with pytest.raises(RuntimeError, match="avoid mixing mask policies"):
        _load_cam_partial(bag_id, chunk_id, "cam_front", cfg, "cuda")


def test_resume_rejects_masks_made_without_cuda_hole_filling(empty_bag):
    """SAM2 skips hole filling on CPU, so a CPU camera's masks differ from a
    CUDA run's and must not be resumed into one."""
    from wato_perception_2d.pipeline import _save_cam_partial, _load_cam_partial

    bag_id, chunk_id, _ = empty_bag
    cfg = ComponentConfig()
    _save_cam_partial(bag_id, chunk_id, "cam_front", [], cfg, "cpu")
    assert _load_cam_partial(bag_id, chunk_id, "cam_front", cfg, "cpu") == []
    with pytest.raises(RuntimeError, match="avoid mixing mask policies"):
        _load_cam_partial(bag_id, chunk_id, "cam_front", cfg, "cuda")


def test_resume_rejects_cache_from_before_required_cuda_cleanup(empty_bag):
    import pickle
    from pathlib import Path

    from wato_perception_2d.pipeline import _cam_partial_path, _load_cam_partial

    bag_id, chunk_id, _ = empty_bag
    cfg = ComponentConfig()
    path = Path(_cam_partial_path(bag_id, chunk_id, "cam_front"))
    path.parent.mkdir(parents=True)
    path.write_bytes(
        pickle.dumps({"config": cfg.model_dump(mode="json"), "masklets": []})
    )
    with pytest.raises(RuntimeError, match="avoid mixing mask policies"):
        _load_cam_partial(bag_id, chunk_id, "cam_front", cfg, "cuda")


@pytest.mark.parametrize("semantics", [None, "owned"])
def test_resume_rejects_old_owned_masks_even_with_matching_config(empty_bag, semantics):
    """A cached mask cannot acquire independent semantics by being re-serialized."""
    import pickle
    from pathlib import Path

    from wato_perception_2d.pipeline import (
        _cam_partial_path,
        _load_cam_partial,
        _save_cam_partial,
    )

    bag_id, chunk_id, _ = empty_bag
    cfg = ComponentConfig()
    _save_cam_partial(bag_id, chunk_id, "cam_front", [], cfg, "cpu")
    path = Path(_cam_partial_path(bag_id, chunk_id, "cam_front"))
    cached = pickle.loads(path.read_bytes())
    if semantics is None:
        del cached["mask_propagation"]["mask_semantics"]
    else:
        cached["mask_propagation"]["mask_semantics"] = semantics
    path.write_bytes(pickle.dumps(cached))
    with pytest.raises(RuntimeError, match="rerun with --force"):
        _load_cam_partial(bag_id, chunk_id, "cam_front", cfg, "cpu")


def test_complete_chunk_is_skipped_unless_forced(empty_bag):
    import time

    from wato_common.artifact_store import detections_2d_path, local_path

    bag_id, chunk_id, _ = empty_bag
    path = local_path(detections_2d_path(bag_id, chunk_id))
    run(ComponentConfig(), bag_id=bag_id)
    mtime = os.path.getmtime(path)

    time.sleep(0.05)
    run(ComponentConfig(), bag_id=bag_id)
    assert os.path.getmtime(path) == mtime

    run(ComponentConfig(), bag_id=bag_id, force=True)
    assert os.path.getmtime(path) > mtime


def test_force_clears_previous_masks_and_depth(empty_bag):
    """A forced rerun doesn't leave the previous run's masks / depth behind.

    Mask dirs are named by masklet_id, new each run, so stale ones would sit
    beside the new run's; a non-forced rerun (resume) must keep them.
    """
    from wato_common.artifact_store import depth_2d_dir, local_path, masks_2d_dir
    from wato_perception_2d.pipeline import _cam_partial_path

    bag_id, chunk_id, _ = empty_bag
    stale_mask = os.path.join(
        local_path(masks_2d_dir(bag_id, chunk_id)), "old", "000001.png"
    )
    stale_depth = os.path.join(
        local_path(depth_2d_dir(bag_id, chunk_id)), "CAM", "000001.npz"
    )
    stale_partial = _cam_partial_path(bag_id, chunk_id, "cam_front")
    for p in (stale_mask, stale_depth, stale_partial):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "wb").close()

    run(ComponentConfig(), bag_id=bag_id)
    assert os.path.exists(stale_mask)
    # Depth is redone whole either way: a map an interrupted run left would
    # pass for this run's where its own fit failed.
    assert not os.path.exists(stale_depth)

    run(ComponentConfig(), bag_id=bag_id, force=True)
    assert not os.path.exists(stale_mask)
    assert not os.path.exists(stale_depth)
    assert not os.path.exists(stale_partial)


# ---------------------------------------------------------------------------
# redo_depth: PASS 1 alone on chunks already tracked
# ---------------------------------------------------------------------------


def test_redo_depth_needs_a_tracked_chunk(empty_bag):
    from wato_perception_2d.pipeline import redo_depth

    bag_id, _, _ = empty_bag
    with pytest.raises(FileNotFoundError, match="not tracked"):
        redo_depth(ComponentConfig(), bag_id=bag_id)


def test_redo_depth_refuses_with_depth_off(empty_bag):
    from wato_perception_2d.pipeline import redo_depth

    bag_id, _, _ = empty_bag
    cfg = ComponentConfig()
    cfg.depth.enabled = False
    with pytest.raises(ValueError, match="depth"):
        redo_depth(cfg, bag_id=bag_id)


def test_redo_depth_replaces_depth_keeps_masks_and_rewrites_the_manifest(
    empty_bag, monkeypatch
):
    """Only the depth pass reruns: the old depth maps go first (a frame whose
    fit now fails writes none), masks and masklet tables stay, and the
    manifest is written again."""
    import time

    from wato_common import manifest as common_manifest
    from wato_common.artifact_store import (
        chunk_root,
        depth_2d_dir,
        detections_2d_path,
        local_path,
        masks_2d_dir,
    )
    from wato_perception_2d import pipeline

    bag_id, chunk_id, _ = empty_bag
    run(ComponentConfig(), bag_id=bag_id)
    manifest = os.path.join(
        local_path(chunk_root(bag_id, chunk_id)),
        common_manifest.component_manifest_name("perception_2d"),
    )
    tables = local_path(detections_2d_path(bag_id, chunk_id))
    before = (os.path.getmtime(manifest), os.path.getmtime(tables))
    stale_depth = os.path.join(
        local_path(depth_2d_dir(bag_id, chunk_id)), "CAM", "000001.npz"
    )
    mask = os.path.join(local_path(masks_2d_dir(bag_id, chunk_id)), "7", "000001.png")
    for p in (stale_depth, mask):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "wb").close()

    passes = []

    def fake_depth_pass(cfg, bag, chunk, frames_by_cam, calibration):
        assert not os.path.exists(stale_depth)
        passes.append((bag, chunk, sorted(calibration)))

    monkeypatch.setattr(pipeline, "_run_depth_pass", fake_depth_pass)
    time.sleep(0.05)
    pipeline.redo_depth(ComponentConfig(), bag_id=bag_id, chunk_id=chunk_id)

    assert passes == [(bag_id, chunk_id, ["cam_front"])]
    assert os.path.exists(mask)
    assert os.path.getmtime(tables) == before[1]
    assert os.path.getmtime(manifest) > before[0]


def test_masks_made_with_another_detector_are_not_reused(empty_bag):
    bag_id, _, _ = empty_bag
    run(ComponentConfig(), bag_id=bag_id)
    unrelated = ComponentConfig()
    unrelated.detection.sam3.score_threshold = 0.9  # the detector is YOLO
    unrelated.depth.batch_size = 4
    unrelated.embeddings.every_k_frames = 3
    run(unrelated, bag_id=bag_id)
    other = ComponentConfig()
    other.detection.yolo.conf = 0.9
    with pytest.raises(OutdatedOutputsError, match="detection.yolo.conf was 0.25"):
        run(other, bag_id=bag_id)


def test_other_depth_settings_name_the_depth_command(empty_bag):
    """The masks are hours of GPU time and don't depend on the depth."""
    bag_id, _, _ = empty_bag
    run(ComponentConfig(), bag_id=bag_id)
    cfg = ComponentConfig()
    cfg.depth.min_lidar_anchors = 5
    with pytest.raises(OutdatedOutputsError, match="run perception_2d depth"):
        run(cfg, bag_id=bag_id)


def test_an_old_manifests_own_config_decides_whether_it_can_be_accepted(empty_bag):
    bag_id, chunk_id, root = empty_bag
    run(ComponentConfig(), bag_id=bag_id)
    path = root / "raw" / bag_id / "chunks" / chunk_id / "manifest_perception_2d.json"
    old = json.loads(path.read_text())
    del old["made_from"]
    path.write_text(json.dumps(old))
    other = ComponentConfig()
    other.detection.yolo.conf = 0.9
    with pytest.raises(OutdatedOutputsError, match="detection.yolo.conf"):
        run(other, bag_id=bag_id, accept_existing=True)
    with pytest.raises(OutdatedOutputsError, match="--accept-existing"):
        run(ComponentConfig(), bag_id=bag_id)
    run(ComponentConfig(), bag_id=bag_id, accept_existing=True)
    run(ComponentConfig(), bag_id=bag_id)


def test_a_record_that_cannot_be_saved_fails_the_run(empty_bag):
    """The outputs are written; without the record nothing says what made them."""
    bag_id, chunk_id, _ = empty_bag
    blocked = local_path(
        f"{chunk_root(bag_id, chunk_id)}/manifest_perception_2d.json.tmp"
    )
    os.makedirs(blocked)
    with pytest.raises(
        RuntimeError, match="manifest_perception_2d.json.*IsADirectoryError"
    ):
        run(ComponentConfig(), bag_id=bag_id)
    os.rmdir(blocked)
    with pytest.raises(OutdatedOutputsError, match="left no manifest"):
        run(ComponentConfig(), bag_id=bag_id)


@pytest.mark.parametrize("recorded", [None, "not json"])
def test_a_package_whose_commit_cannot_be_read_is_recorded_as_unknown(
    monkeypatch, recorded
):
    import importlib.metadata
    from types import SimpleNamespace

    from wato_perception_2d.models._sam2_runtime import installed_sam2_commit
    from wato_perception_2d.models.sam3_detector import installed_sam3_commit

    package = SimpleNamespace(read_text=lambda _: recorded)
    monkeypatch.setattr(importlib.metadata, "distribution", lambda _: package)
    assert installed_sam2_commit() is None and installed_sam3_commit() is None
