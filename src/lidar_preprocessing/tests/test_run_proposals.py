"""Tests for pipeline.run_proposals (Steps E + F orchestration)."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from wato_common.artifact_store import (
    chunk_root,
    chunks_index_path,
    global_iwu_path,
    local_path,
    motion_clusters_path,
)
from wato_common.io.parquet_io import write_table
from wato_common.made_from import OutdatedOutputsError
from wato_common.manifest import component_manifest_name
from wato_common.schemas import CHUNK_SCHEMA
from wato_lidar_preprocessing import pipeline

from ._staging import write_global_static_map
from .test_motion_proposals import _cfg, _stage_scene


@pytest.fixture()
def tmp_env(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT_URI", str(tmp_path))
    return tmp_path


def _manifest(bag, chunk):
    path = os.path.join(
        local_path(chunk_root(bag, chunk)),
        component_manifest_name("lidar_preprocessing"),
    )
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def test_run_proposals_runs_iwu_then_f_and_records_manifest(tmp_env):
    bag = "bag_rp"
    _stage_scene(bag, "c0", with_iwu=False)
    write_global_static_map(bag, np.array([[30.0, 0.0, 1.0]]))
    pipeline.run_proposals(_cfg(), bag_id=bag)
    assert os.path.exists(local_path(global_iwu_path(bag)))
    assert os.path.exists(local_path(motion_clusters_path(bag, "c0")))
    m = _manifest(bag, "c0")
    assert "motion_clusters" in json.dumps(m["outputs"])
    assert "global_iwu" in json.dumps(m["inputs"])


def test_run_proposals_reruns_iwu_only_when_stale_or_forced(tmp_env):
    bag = "bag_rp_iwu"
    _stage_scene(bag, "c0", with_iwu=False)
    write_global_static_map(bag, np.array([[30.0, 0.0, 1.0]]))
    pipeline.run_proposals(_cfg(), bag_id=bag)
    iwu = local_path(global_iwu_path(bag))
    t = os.path.getmtime(iwu)
    pipeline.run_proposals(_cfg(), bag_id=bag)
    assert os.path.getmtime(iwu) == t
    pipeline.run_proposals(_cfg(), bag_id=bag, force=True)
    assert os.path.getmtime(iwu) > t
    # A rebuilt global static map is newer than global_iwu.npz.
    t = os.path.getmtime(iwu)
    os.utime(iwu, (t - 10, t - 10))
    write_global_static_map(bag, np.array([[30.0, 0.0, 1.0]]))
    pipeline.run_proposals(_cfg(), bag_id=bag)
    assert os.path.getmtime(iwu) > t - 10


def test_run_proposals_single_chunk_skips_iwu(tmp_env):
    bag = "bag_rp_chunk"
    _stage_scene(bag, "c0", with_iwu=False)
    write_global_static_map(bag, np.array([[30.0, 0.0, 1.0]]))
    pipeline.run_proposals(_cfg(), bag_id=bag, chunk_id="c0")
    assert not os.path.exists(local_path(global_iwu_path(bag)))
    assert os.path.exists(local_path(motion_clusters_path(bag, "c0")))


def test_run_proposals_is_idempotent_until_forced(tmp_env):
    bag = "bag_rp_idem"
    _stage_scene(bag, "c0")
    pipeline.run_proposals(_cfg(), bag_id=bag, with_iwu=False)
    out = local_path(motion_clusters_path(bag, "c0"))
    t = os.path.getmtime(out)
    pipeline.run_proposals(_cfg(), bag_id=bag, with_iwu=False)
    assert os.path.getmtime(out) == t
    pipeline.run_proposals(_cfg(), bag_id=bag, with_iwu=False, force=True)
    assert os.path.getmtime(out) > t


def test_run_proposals_disabled_writes_nothing(tmp_env):
    bag = "bag_rp_off"
    _stage_scene(bag, "c0")
    pipeline.run_proposals(_cfg(enabled=False), bag_id=bag, with_iwu=False)
    assert not os.path.exists(local_path(motion_clusters_path(bag, "c0")))


def test_a_chunk_whose_proposals_fail_raises_after_the_others(tmp_env, monkeypatch):
    bag = "bag_rp_fail"
    for cid in ("c0", "c1"):
        _stage_scene(bag, cid)
    real = pipeline.motion_proposals.process_chunk

    def failing(cfg, bag_id, chunk_id):
        if chunk_id == "c0":
            raise RuntimeError("bad cluster")
        return real(cfg, bag_id, chunk_id)

    monkeypatch.setattr(pipeline.motion_proposals, "process_chunk", failing)
    write_table(
        [
            {
                "bag_id": bag,
                "chunk_id": c,
                "t_start_ns": i,
                "t_end_ns": i + 1,
                "t_overlap_start_ns": i,
                "t_overlap_end_ns": i + 1,
            }
            for i, c in enumerate(("c0", "c1", "never_ran"))
        ],
        CHUNK_SCHEMA,
        chunks_index_path(bag),
    )
    with pytest.raises(RuntimeError, match=r"Step F\) failed.*c0.*never_ran"):
        pipeline.run_proposals(_cfg(), bag_id=bag, with_iwu=False)
    assert os.path.exists(local_path(motion_clusters_path(bag, "c1")))


def test_iwu_without_its_map_raises(tmp_env):
    bag = "bag_rp_nomap"
    _stage_scene(bag, "c0", with_iwu=False)
    with pytest.raises(FileNotFoundError, match="global_static_map"):
        pipeline.run_proposals(_cfg(), bag_id=bag)


def test_proposals_made_with_other_settings_raise(tmp_env):
    bag = "bag_rp_settings"
    _stage_scene(bag, "c0")
    pipeline.run_proposals(_cfg(), bag_id=bag, with_iwu=False)
    pipeline.run_proposals(_cfg(), bag_id=bag, with_iwu=False)
    other = _cfg()
    other.motion_proposals.max_side_m += 1.0
    with pytest.raises(OutdatedOutputsError, match="motion_proposals.max_side_m"):
        pipeline.run_proposals(other, bag_id=bag, with_iwu=False)
    pipeline.run_proposals(other, bag_id=bag, with_iwu=False, force=True)


def test_proposals_whose_record_cannot_be_saved_fail(tmp_env):
    bag = "bag_rp_record"
    _stage_scene(bag, "c0")
    blocked = local_path(
        f"{chunk_root(bag, 'c0')}/manifest_lidar_preprocessing.json.tmp"
    )
    os.makedirs(blocked)
    with pytest.raises(RuntimeError, match="manifest_lidar_preprocessing.json"):
        pipeline.run_proposals(_cfg(), bag_id=bag, with_iwu=False)
