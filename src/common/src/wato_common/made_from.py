"""What a chunk's existing outputs were made from, and whether a run now would
make them from the same.

Every stage skips a chunk whose outputs exist. That is right only when they
were made with the settings and inputs the run has now, so each component
records both in its manifest under ``made_from`` and checks them before it
skips: a difference is an ``OutdatedOutputsError`` naming what changed and the
command that remakes it, never a quiet reuse.

A component has one or more *parts*, each remade on its own (perception_2d's
masks and depth; lidar_preprocessing's Steps A-C and its proposals). A part's
``Recipe`` holds:

  settings  the parsed config (``settings_of``), never the YAML's text, so a
            comment or a reordering changes nothing. A setting that can't
            change the output (workers, device, batch size) is left out by the
            component, and so is every setting inside a block whose
            ``enabled`` is false.
  inputs    each input's identity: a file's content hash (``file_id``), or the
            run that made an upstream part (``run_of``). An upstream stage
            rewriting its own manifest or summary keeps its run, and so
            disturbs nothing downstream.

Code changes are not compared (``provenance.git_commit`` records the build): a
setting the record doesn't have counts as a difference only when it is off its
default.

Outputs whose manifest predates the record are neither trusted nor thrown
away: the check asks for ``--accept-existing``, which records them as made
with the current settings (``accept``) after checking everything their old
manifest does say.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional

from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from wato_common.artifact_store import (
    bag_root,
    calibration_path,
    chunk_root,
    local_path,
)
from wato_common import manifest as manifests
from wato_common.manifest import component_manifest_name
from wato_common.provenance import file_sha256

log = logging.getLogger(__name__)

KEY = "made_from"
#: The part of a component that has only one.
OUTPUTS = "outputs"
_MISSING = "missing"
_SHOWN = 6  # differences spelled out in a message


class OutdatedOutputsError(ValueError):
    """Existing outputs don't come from this run's settings and inputs, or
    nothing says whether they do."""


@dataclass(frozen=True)
class Recipe:
    settings: Mapping[str, Any]
    inputs: Mapping[str, Optional[str]] = field(default_factory=dict)
    #: The settings' defaults, for a setting added after a record was made.
    defaults: Mapping[str, Any] = field(default_factory=dict)
    #: The command that remakes the part; None: the pipeline from its stage on.
    remake: Optional[str] = None

    @classmethod
    def of(
        cls,
        cfg: BaseModel,
        inputs: Mapping[str, Optional[str]],
        *,
        ignore: Iterable[str] = (),
        only: Optional[Iterable[str]] = None,
        extra: Mapping[str, Any] = {},
        remake: Optional[str] = None,
    ) -> "Recipe":
        """From a parsed config; ignore / only as in ``settings_of``. extra:
        settings that don't come from the config (a command-line flag)."""
        ignore, only = tuple(ignore), None if only is None else tuple(only)
        return cls(
            {**settings_of(cfg, ignore=ignore, only=only), **extra},
            inputs,
            settings_of(_defaults(cfg), ignore=ignore, only=only),
            remake,
        )


# --- settings ---------------------------------------------------------------


def flatten(tree: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Dotted path → value. A block with ``enabled: false`` is that one key."""
    if tree.get("enabled") is False:
        return {f"{prefix}enabled": False}
    out: dict[str, Any] = {}
    for key, value in tree.items():
        if isinstance(value, Mapping) and value:
            out.update(flatten(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


def _defaults(cfg: BaseModel) -> dict[str, Any]:
    """The config's fields at their defaults, without the required ones."""
    out: dict[str, Any] = {}
    for name, info in type(cfg).model_fields.items():
        value = getattr(cfg, name)
        if isinstance(value, BaseModel):
            out[name] = _defaults(value)
        elif not info.is_required():
            out[name] = info.get_default(call_default_factory=True)
    return out


def _covers(names: Iterable[str], path: str) -> bool:
    return any(path == n or path.startswith(f"{n}.") for n in names)


def settings_of(
    cfg: BaseModel | Mapping[str, Any],
    *,
    ignore: Iterable[str] = (),
    only: Optional[Iterable[str]] = None,
) -> dict[str, Any]:
    """The config's settings as compared. ignore / only: dotted paths, each
    covering everything under it."""
    tree = cfg.model_dump() if isinstance(cfg, BaseModel) else cfg
    # As it reads back from a manifest.
    flat = flatten(json.loads(json.dumps(to_jsonable_python(tree))))
    ignore = tuple(ignore)
    only = None if only is None else tuple(only)
    return {
        k: v
        for k, v in flat.items()
        if not _covers(ignore, k) and (only is None or _covers(only, k))
    }


# --- inputs -----------------------------------------------------------------


def file_id(uri: str) -> str:
    """A file by its content."""
    return file_sha256(local_path(uri)) or _MISSING


def calibration_id(bag_id: str, sensors: Iterable[str]) -> str:
    """calibration.json by what it says of ``sensors`` ("cameras", "lidars"):
    a new camera intrinsic leaves the LiDAR's outputs valid."""
    path = local_path(calibration_path(bag_id))
    if not os.path.exists(path):
        return _MISSING
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    said = {k: data.get(k) for k in ("ego_frame", *sorted(sensors))}
    return hashlib.sha256(json.dumps(said, sort_keys=True).encode()).hexdigest()


def _manifest_file(component: str, bag_id: str, chunk_id: str) -> str:
    name = (
        "manifest.json" if component == "ingest" else component_manifest_name(component)
    )
    return os.path.join(local_path(chunk_root(bag_id, chunk_id)), name)


def _load(component: str, bag_id: str, chunk_id: str) -> Optional[dict[str, Any]]:
    path = _manifest_file(component, bag_id, chunk_id)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        try:
            return json.load(fh)
        except ValueError as exc:
            raise OutdatedOutputsError(
                f"{path} is damaged ({exc}), so nothing says what made this "
                "chunk's outputs. Delete it and rerun the stage with --force."
            ) from exc


def _save(component: str, bag_id: str, chunk_id: str, manifest: dict) -> None:
    path = _manifest_file(component, bag_id, chunk_id)
    manifests.save(path, manifest)


def _unrecorded_run(manifest: Mapping[str, Any]) -> str:
    """The run of outputs older than the record: the same before and after
    they are accepted, so what is made from them in between stays valid."""
    return f"unrecorded:{manifest.get('created_at')}"


def run_of(
    component: str, bag_id: str, chunk_id: str, part: str = OUTPUTS
) -> Optional[str]:
    """The run that made an upstream part, None without a manifest. Raises
    when that run never finished: its files are a mix of two runs."""
    manifest = _load(component, bag_id, chunk_id)
    if manifest is None:
        return None
    entry = manifest.get(KEY, {}).get(part)
    if entry is None:
        return _unrecorded_run(manifest)
    if entry.get("unfinished"):
        raise OutdatedOutputsError(
            f"chunk {chunk_id}: {component} was interrupted while remaking its "
            f"{part}, so what is on disk mixes two runs. Rerun it: "
            f"{_pipeline_from(component, bag_id)}"
        )
    return entry["run_id"]


# --- record -----------------------------------------------------------------


def begin(
    component: str, bag_id: str, chunk_id: str, parts: Iterable[str] = (OUTPUTS,)
) -> None:
    """Call before overwriting a chunk's outputs: until ``record`` they belong
    to no run, so an interrupted remake is never mistaken for a finished one."""
    manifest = _load(component, bag_id, chunk_id)
    if manifest is None:
        return
    entries = manifest.setdefault(KEY, {})
    for part in parts:
        entries[part] = {"unfinished": True}
    _save(component, bag_id, chunk_id, manifest)


def record(
    component: str,
    bag_id: str,
    chunk_id: str,
    made: Mapping[str, Recipe],
    keep: Iterable[str] = (),
) -> dict[str, Any]:
    """The manifest's ``made_from`` for the parts just made (pass it in
    ``manifest.write``'s ``extra``). keep: parts already there that this run
    left alone and whose record carries over."""
    entries = {
        part: {
            "run_id": uuid.uuid4().hex,
            "settings": dict(recipe.settings),
            "inputs": dict(recipe.inputs),
        }
        for part, recipe in made.items()
    }
    old = _load(component, bag_id, chunk_id)
    for part in keep:
        if old is not None:
            entries[part] = old.get(KEY, {}).get(part) or {
                "run_id": _unrecorded_run(old),
                "settings": None,
            }
    return {KEY: entries}


# --- check ------------------------------------------------------------------


def _differences(entry: Mapping[str, Any], recipe: Recipe) -> list[str]:
    was, now = entry["settings"], recipe.settings
    out = []
    for key in sorted({*was, *now}):
        if key not in now:
            # Under a block now switched off, or no longer a setting.
            continue
        if key in was:
            if was[key] != now[key]:
                out.append(f"{key} was {was[key]!r}, is now {now[key]!r}")
        elif key not in recipe.defaults or recipe.defaults[key] != now[key]:
            out.append(f"{key} was unset, is now {now[key]!r}")
    recorded = entry.get("inputs", {})
    for name, identity in recipe.inputs.items():
        if name not in recorded:
            out.append(f"input {name} was not used, now is")
        elif recorded[name] != identity:
            out.append(f"input {name} has changed since")
    return out


def _pipeline_from(component: str, bag_id: str) -> str:
    return (
        f"./watod pipeline --bag {_bag_arg(component, bag_id)} [--profile <profile>] "
        f"--from {component} --force {component}"
    )


def _bag_arg(component: str, bag_id: str) -> str:
    return "<the recording>" if component == "ingest" else bag_id


def _what(component: str, part: str) -> str:
    return component if part == OUTPUTS else f"{component} {part}"


def _listed(found: list[str]) -> str:
    more = len(found) - _SHOWN
    return "; ".join(found[:_SHOWN]) + (f"; and {more} more" if more > 0 else "")


def _no_manifest(component: str, bag_id: str, chunk_id: str) -> OutdatedOutputsError:
    return OutdatedOutputsError(
        f"bag {bag_id} chunk {chunk_id}: {component} left no manifest, so "
        "nothing says what made its outputs. Remake them: "
        f"{_pipeline_from(component, bag_id)}"
    )


def check(
    component: str, bag_id: str, chunk_id: str, recipes: Mapping[str, Recipe]
) -> None:
    """Raise unless the chunk's existing outputs were made from ``recipes``."""
    manifest = _load(component, bag_id, chunk_id)
    if manifest is None and recipes:
        raise _no_manifest(component, bag_id, chunk_id)
    entries = (manifest or {}).get(KEY, {})
    for part, recipe in recipes.items():
        remake = recipe.remake or _pipeline_from(component, bag_id)
        where = f"bag {bag_id} chunk {chunk_id}: the existing {_what(component, part)}"
        entry = entries.get(part) or {"settings": None}
        if entry.get("unfinished"):
            raise OutdatedOutputsError(
                f"{where} output was being remade when that run stopped, so it "
                f"mixes two runs. Rerun it: {remake}"
            )
        if entry["settings"] is None:
            raise OutdatedOutputsError(
                f"{where} output doesn't say which settings and inputs made it "
                "(it predates that record). If they were this run's, keep it by "
                "recording so once, which recomputes nothing: "
                f"./watod pipeline --bag {_bag_arg(component, bag_id)} [--profile <profile>] "
                f"--accept-existing. Otherwise remake it: {remake}"
            )
        found = _differences(entry, recipe)
        if found:
            raise OutdatedOutputsError(
                f"{where} output was made differently: {_listed(found)}. Remake "
                f"it: {remake}. Or run with what it was made with to keep it."
            )


# --- outputs older than the record --------------------------------------------


def accept(
    component: str,
    bag_id: str,
    chunk_id: str,
    recipes: Mapping[str, Recipe],
    *,
    config_path: Optional[str] = None,
    recorded_settings: Mapping[str, Mapping[str, Any]] = {},
) -> list[str]:
    """Record existing outputs as made from ``recipes``, recomputing nothing.

    Checks all their manifest can say: every input file it hashed must be
    unchanged, and so must the settings where it kept them. Raises
    OutdatedOutputsError on a difference. Parts that have a record are checked
    against it, never overwritten.

    recorded_settings: the settings an old manifest did keep, by part, in
    ``settings_of``'s form.

    Returns what couldn't be confirmed, for the person accepting them.
    """
    manifest = _load(component, bag_id, chunk_id)
    if manifest is None:
        raise _no_manifest(component, bag_id, chunk_id)
    entries = manifest.setdefault(KEY, {})
    new = [p for p in recipes if (entries.get(p) or {}).get("settings") is None]
    unfinished = [p for p in new if (entries.get(p) or {}).get("unfinished")]
    check(
        component,
        bag_id,
        chunk_id,
        {p: r for p, r in recipes.items() if p not in new or p in unfinished},
    )
    if not new:
        return []
    found = _changed_files(manifest, bag_id)
    for part in new:
        was = recorded_settings.get(part)
        if was is not None:
            found += _differences(
                {"settings": was, "inputs": recipes[part].inputs}, recipes[part]
            )
    if found:
        raise OutdatedOutputsError(
            f"bag {bag_id} chunk {chunk_id}: can't accept the existing "
            f"{component} outputs, they were made differently: {_listed(found)}. "
            f"Remake them: {_pipeline_from(component, bag_id)}"
        )
    for part in new:
        entries[part] = {
            "run_id": _unrecorded_run(manifest),
            "settings": dict(recipes[part].settings),
            "inputs": dict(recipes[part].inputs),
            "accepted": True,
        }
    _save(component, bag_id, chunk_id, manifest)
    unsure = [p for p in new if p not in recorded_settings]
    was_hash = manifest.get("provenance", {}).get("config_hash")
    if unsure and config_path and was_hash != file_sha256(config_path):
        return [
            f"chunk {chunk_id}: {os.path.basename(config_path)} has been edited "
            f"since {component} ran; accepted as if no setting changed"
        ]
    return []


def _changed_files(manifest: Mapping[str, Any], bag_id: str) -> list[str]:
    """Input files the manifest hashed whose content has changed since. Other
    stages' manifests aren't data (Step F rewrites lidar_preprocessing's after
    its readers ran), and the recording may be gone."""
    out = []
    for name, entry in manifest.get("inputs", {}).items():
        if name.startswith("manifest_") or name == "rosbag":
            continue
        # Under this artifact root, wherever the root was when it was written.
        path = os.path.join(
            local_path(bag_root(bag_id)), entry["uri"].split(f"/raw/{bag_id}/")[-1]
        )
        if entry.get("sha256") and entry["sha256"] != file_sha256(path):
            out.append(f"input {name} has changed since")
    return out


def settle(
    component: str,
    bag_id: str,
    chunk_ids: Iterable[str],
    recipes: Callable[[str], Mapping[str, Recipe]],
    *,
    accept_existing: bool = False,
    config_path: Optional[str] = None,
    recorded_settings: Callable[[dict], Mapping[str, Mapping[str, Any]]] = (
        lambda manifest: {}
    ),
) -> None:
    """For the finished chunks a run is about to skip: ``check`` each, or with
    accept_existing ``accept`` each and log what couldn't be confirmed.
    recorded_settings: ``accept``'s, read from the chunk's manifest."""
    chunk_ids = list(chunk_ids)
    for cid in chunk_ids:
        if not accept_existing:
            check(component, bag_id, cid, recipes(cid))
            continue
        for note in accept(
            component,
            bag_id,
            cid,
            recipes(cid),
            config_path=config_path,
            recorded_settings=recorded_settings(_load(component, bag_id, cid) or {}),
        ):
            log.warning(note)
    if accept_existing:
        log.info("%s: %d finished chunk(s) recorded", component, len(chunk_ids))
