"""Step C — Aggregate per-sweep ground masks + height-grid builder.

Reads each world-frame sweep NPZ. Sweeps carrying a `ground_mask` contribute
their ground points to the chunk-level ground cloud, which is then binned
into a 2D height grid + surface-normal grid.

The grid takes only ground within Patchwork++'s first zone of its sweep's
sensor (`PatchworkParams.inner_zone_m`, 12.1 m at the shipped ranges). Past
it Patchwork++ runs no height or vertical-plane check, and a patch holding one
ring's line along a truck's side or a wall passes as level ground: on the
nuScenes GT scenes 35 % of ground labelled 18-30 m away and 64-83 % beyond
30 m lies over 0.5 m above the road, and none inside the zone. Under a parked
vehicle no sweep sees the road, so those returns were the cell's only ground
(docs/lidar_preprocessing_measurements.md, "Ground grid").

Inside the zone a car's bonnet, windscreen or roof still passes as level
ground, and a box standing there would stand on a car. The road is one surface
the vehicle drove along, so only what connects to it stays (_on_the_road).

The same test takes the trucks' sides and walls out past the zone, so road seen
from up to `PatchworkParams.far_road_m` away is kept too, beside the grid and
never in it (_far_road): in cells no nearer sweep saw, for what drives there.
Next to a parked car a far sweep sees only the higher ground beside the road,
which connects to it over a driveway, and no height tells the two apart.
Where the recording's poses carry no height there is no far road: on a slope
the same place seen from further away is at another height.

Ground points in a voxel Step B called DYNAMIC are dropped (low-riding movers
that fooled Patchwork++); every other voxel class passes. Not "keep only
static": ground returns earn no endpoint hits, so ground voxels are never
static.

When no sweep carries a ground mask (Patchwork++ unavailable upstream),
writes a sentinel ground.npz with status="skipped_no_ground_mask" so
downstream consumers can distinguish "unavailable" from "not yet processed".
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import binned_statistic_2d
from tqdm import tqdm

from wato_common.artifacts import ArtifactFormatError
from wato_common.artifacts import ground as ground_artifact
from wato_common.artifacts.lidar_sweeps import read_world
from wato_common.artifact_store import (
    lidar_proc_index_path,
    local_path,
    static_map_path,
)
from wato_common.io.parquet_io import read_rows
from wato_lidar_preprocessing.config import ComponentConfig, PatchworkParams
from wato_lidar_preprocessing._inputs import load_pose_samples
from wato_lidar_preprocessing.voxel import voxel_indices

log = logging.getLogger(__name__)

_GRID_CELL_WARN_THRESHOLD = 50_000_000  # ~200 MB float32 cells

# The highest step within a street's surface: a kerb's. A car's sill, bumper and
# roof are all higher.
_KERB_M = 0.15


@dataclass
class GroundResult:
    n_ground: int
    n_nonground: int
    ground_path: str
    status: str = "ok"  # "ok" | "skipped_no_ground_mask" | "empty"
    n_dropped_dynamic: int = 0  # rejected by dynamic-voxel intersection
    # Patchwork++ ground past its first zone from the sweep's sensor.
    n_beyond_inner_zone: int = 0
    # Cells whose road only those returns show.
    n_far_road_cells: int = 0
    # Patchwork++ ground that doesn't connect to the road (a car's roof).
    n_off_road: int = 0


def _load_dynamic_voxel_set(
    bag_id: str, chunk_id: str
) -> tuple[np.ndarray, np.ndarray, float]:
    """Load classify's carved-dynamic voxel keys + origin/voxel_size.

    Returns (sorted_keys, origin_xyz, voxel_size).
    Raises FileNotFoundError if classify hasn't run; KeyError if the file
    predates the dynamic-voxel-keys / origin / voxel_size export (re-run
    classify with --force).
    """
    path = local_path(static_map_path(bag_id, chunk_id))
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"static_map.npz missing for chunk {chunk_id!r} — run Step B (classify) first."
        )
    data = np.load(path)
    missing = [
        k for k in ("dynamic_voxel_keys", "origin", "voxel_size") if k not in data
    ]
    if missing:
        raise KeyError(
            f"static_map.npz for chunk {chunk_id!r} is missing keys {missing} — "
            "predates the ground/dynamic-intersection feature; "
            "re-run lidar_preprocessing with --force on this chunk."
        )
    keys = np.asarray(data["dynamic_voxel_keys"], dtype=np.int64)
    keys.sort()
    origin = np.asarray(data["origin"], dtype=np.float64)
    voxel_size = float(data["voxel_size"])
    return keys, origin, voxel_size


def _drop_dynamic_voxel_points(
    xyz: np.ndarray,
    dynamic_keys: np.ndarray,
    origin: np.ndarray,
    voxel_size: float,
    *,
    chunk_id: str,
) -> np.ndarray:
    """Drop rows of `xyz` whose voxel key is in `dynamic_keys`; keep the rest.

    Uses the same voxel_indices helper as classify so keys align bit-for-bit.
    """
    if xyz.shape[0] == 0 or dynamic_keys.size == 0:
        return xyz
    keys = voxel_indices(xyz, origin, voxel_size, chunk_id=chunk_id)
    pos = np.searchsorted(dynamic_keys, keys)
    pos = np.clip(pos, 0, dynamic_keys.size - 1)
    is_dynamic = dynamic_keys[pos] == keys
    return xyz[~is_dynamic]


def _fill(values: np.ndarray, known: np.ndarray) -> np.ndarray:
    """values with every cell not known taking its nearest known cell's."""
    nearest = distance_transform_edt(
        ~known, return_distances=False, return_indices=True
    )
    return values[tuple(nearest)]


def _on_the_road(
    ground_xyz: np.ndarray, sweep: np.ndarray, cell_size: float
) -> np.ndarray:
    """(N,) bool: the returns on the road, the connected surface each sweep
    sees most of. sweep: (N,) which sweep each return is from, counted from 0.

    Cells start from their lowest return, since a cell a car passed over holds
    both the car's returns and the road's. Unseen cells take their nearest seen
    cell's height, so a surface reached only across a gap has to be as high as
    its other side. Neighbouring cells connect where their heights differ by no
    more than a kerb. Within a cell, returns connect the same way, each to the
    next one up, and stay if they connect to the road. So a street seen at
    slightly different heights over a chunk keeps every return, and a roof
    above it goes.

    Asked per sweep, not once for the chunk: where the poses jump in height
    (none do in a step-free recording) the road is several surfaces, and the
    vehicle drove on each.
    """
    if ground_xyz.shape[0] == 0:
        return np.zeros(0, bool)
    ij = np.floor((ground_xyz[:, :2] - ground_xyz[:, :2].min(axis=0)) / cell_size)
    ix, iy = ij.astype(np.int64).T
    shape = (int(iy.max()) + 1, int(ix.max()) + 1)
    lowest = np.full(shape, np.inf)
    np.minimum.at(lowest, (iy, ix), ground_xyz[:, 2])
    seen = np.isfinite(lowest)
    height = _fill(lowest, seen)
    node = np.arange(height.size).reshape(shape)
    along_x = np.abs(np.diff(height, axis=1)) <= _KERB_M
    along_y = np.abs(np.diff(height, axis=0)) <= _KERB_M
    a = np.concatenate([node[:, 1:][along_x], node[1:][along_y]])
    b = np.concatenate([node[:, :-1][along_x], node[:-1][along_y]])
    _, surface = connected_components(
        coo_matrix((np.ones(a.size, bool), (a, b)), shape=(height.size,) * 2),
        directed=False,
    )
    cell = iy * shape[1] + ix
    seen_by, cells = np.divmod(np.unique(sweep * height.size + cell), height.size)
    pairs, n_cells = np.unique(
        seen_by * height.size + surface[cells], return_counts=True
    )
    seen_by, surfaces = np.divmod(pairs, height.size)
    most = np.lexsort((n_cells, seen_by))[np.r_[np.diff(seen_by) != 0, True]]
    road = seen & np.isin(surface, surfaces[most]).reshape(shape)

    upward = np.lexsort((ground_xyz[:, 2], cell))
    cell, z = cell[upward], ground_xyz[upward, 2]
    starts = np.r_[True, (np.diff(cell) != 0) | (np.diff(z) > _KERB_M)]
    foot = np.flatnonzero(starts)
    on_road = np.abs(z[foot] - _fill(lowest, road).ravel()[cell[foot]]) <= _KERB_M
    keep = np.empty(z.size, bool)
    keep[upward] = on_road[np.cumsum(starts) - 1]
    return keep


def _poses_have_height(bag_id: str, chunk_id: str) -> bool:
    """Whether the vehicle's height changes at all: some recordings' poses are
    flat (nuScenes' z is 0 throughout)."""
    z = [s.translation[2] for s in load_pose_samples(bag_id, chunk_id)]
    return len(z) > 0 and min(z) < max(z)


def _one_per_cell(xyz: np.ndarray, cell_size: float) -> np.ndarray:
    """One sweep's ground returns cut to one a cell: the middle one of those
    within a kerb of the cell's lowest. A far cell's height is then the median
    over sweeps, and a 128-ring scanner's 15 million far returns a chunk become
    5 million."""
    if xyz.shape[0] == 0:
        return xyz
    cell = np.floor(xyz[:, :2] / cell_size)
    order = np.lexsort((xyz[:, 2], cell[:, 1], cell[:, 0]))
    cell, z = cell[order], xyz[order, 2]
    new = np.r_[True, (np.diff(cell, axis=0) != 0).any(axis=1)]
    first = np.flatnonzero(new)
    low = z - z[first][np.cumsum(new) - 1] <= _KERB_M
    return xyz[order[first + (np.add.reduceat(low.astype(int), first) - 1) // 2]]


def _far_road(
    road_xyz: np.ndarray,
    road_sweep: np.ndarray,
    far_xyz: np.ndarray,
    far_sweep: np.ndarray,
    cell_size: float,
) -> np.ndarray:
    """(K, 3) centre x, y and median height of the cells where only far returns
    show the road. road_xyz: the returns the grid is built from, whose lower
    left corner its cells count from (_build_height_grid).

    A far return is on the road if it connects to it with the grid's returns in
    place, so a wall or a truck's side hangs over nothing and goes."""
    if road_xyz.shape[0] == 0 or far_xyz.shape[0] == 0:
        return np.empty((0, 3))
    origin = road_xyz[:, :2].min(axis=0)
    on_road = _on_the_road(
        np.concatenate([road_xyz, far_xyz]),
        np.concatenate([road_sweep, far_sweep]),
        cell_size,
    )[len(road_xyz) :]
    far_xyz = far_xyz[on_road]
    far = np.floor((far_xyz[:, :2] - origin) / cell_size).astype(np.int64)
    near = np.floor((road_xyz[:, :2] - origin) / cell_size).astype(np.int64)
    w, h = near.max(axis=0) + 1
    in_grid = ((far >= 0) & (far < (w, h))).all(axis=1)
    measured = np.zeros((h, w), bool)
    measured[near[:, 1], near[:, 0]] = True
    alone = ~in_grid
    alone[in_grid] = ~measured[far[in_grid, 1], far[in_grid, 0]]
    far, z = far[alone], far_xyz[alone, 2]
    if z.size == 0:
        return np.empty((0, 3))
    order = np.lexsort((z, far[:, 1], far[:, 0]))
    far, z = far[order], z[order]
    first = np.flatnonzero(np.r_[True, (np.diff(far, axis=0) != 0).any(axis=1)])
    count = np.diff(np.r_[first, z.size])
    median = (z[first + (count - 1) // 2] + z[first + count // 2]) / 2
    return np.column_stack([origin + (far[first] + 0.5) * cell_size, median])


def _build_height_grid(
    ground_xyz: np.ndarray,
    cell_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a 2D height grid and surface-normal grid from ground points.

    Returns:
        height_grid  (H, W) float32  — median ground Z per cell
        normal_grid  (H, W, 3) float32 — unit surface normals
        grid_origin  (2,) float64   — [x0, y0], cell (0, 0)'s lower-left corner
    """
    if ground_xyz.shape[0] == 0:
        empty_hg = np.zeros((1, 1), dtype=np.float32)
        empty_ng = np.zeros((1, 1, 3), dtype=np.float32)
        empty_ng[0, 0, 2] = 1.0
        return empty_hg, empty_ng, np.zeros(2, dtype=np.float64)

    x = ground_xyz[:, 0]
    y = ground_xyz[:, 1]
    z = ground_xyz[:, 2]

    x0 = float(x.min())
    y0 = float(y.min())
    W = int(np.floor((x.max() - x0) / cell_size)) + 1
    H = int(np.floor((y.max() - y0) / cell_size)) + 1

    if H * W > _GRID_CELL_WARN_THRESHOLD:
        log.warning(
            "height grid is %dx%d (~%.1f GB float32) at cell_size=%.2fm — consider downsampling",
            H,
            W,
            (H * W * 4) / 1e9,
            cell_size,
        )

    x_edges = x0 + np.arange(W + 1) * cell_size
    y_edges = y0 + np.arange(H + 1) * cell_size

    # binned_statistic_2d returns (W_x, H_y); transpose to (H_y, W_x).
    stat = binned_statistic_2d(
        x, y, z, statistic="median", bins=[x_edges, y_edges]
    ).statistic
    height_grid = stat.T.astype(np.float32)  # (H, W)

    # Fill NaN holes via nearest populated cell.
    nan_mask = np.isnan(height_grid)
    if nan_mask.all():
        height_grid[:] = 0.0
    elif nan_mask.any():
        height_grid = _fill(height_grid, ~nan_mask)

    # Surface normals via finite differences on the height grid.
    # n = [-dh/dx, -dh/dy, 1] normalised; the spacing is cell_size so the
    # slopes are per metre, not per cell.
    hf = height_grid.astype(np.float64)
    if H >= 2 and W >= 2:
        dh_dr, dh_dc = np.gradient(hf, cell_size)
    elif H >= 2:
        dh_dr = np.gradient(hf, cell_size, axis=0)
        dh_dc = np.zeros_like(hf)
    elif W >= 2:
        dh_dr = np.zeros_like(hf)
        dh_dc = np.gradient(hf, cell_size, axis=1)
    else:
        dh_dr = np.zeros_like(hf)
        dh_dc = np.zeros_like(hf)
    nx = -dh_dc.astype(np.float32)
    ny = -dh_dr.astype(np.float32)
    nz = np.ones((H, W), dtype=np.float32)
    nlen = np.sqrt(nx**2 + ny**2 + nz**2)
    nlen = np.where(nlen < 1e-9, 1.0, nlen)
    normal_grid = np.stack([nx / nlen, ny / nlen, nz / nlen], axis=-1)

    grid_origin = np.array([x0, y0], dtype=np.float64)
    return height_grid, normal_grid, grid_origin


def process_chunk(
    cfg: ComponentConfig,
    bag_id: str,
    chunk_id: str,
) -> GroundResult:
    """Aggregate per-sweep ground masks and build the height grid."""
    meta_rows = read_rows(lidar_proc_index_path(bag_id, chunk_id))
    if not meta_rows:
        log.warning(
            "chunk %s: empty proc index — writing sentinel ground.npz", chunk_id
        )
        return _save_ground(
            bag_id,
            chunk_id,
            np.empty((0, 3), dtype=np.float64),
            cfg.patchwork,
            status="empty",
        )

    ground_chunks: list[np.ndarray] = []
    far_chunks: list[np.ndarray] = []
    sweep_of: list[int] = []  # of ground_chunks, and
    far_sweep_of: list[int] = []  # of far_chunks
    # Counted only over sweeps with a ground_mask, so n_nonground reflects
    # "Patchwork said non-ground" rather than "Patchwork never ran".
    n_classified_pts = 0
    n_with_mask = 0
    n_dropped_dynamic = 0
    n_beyond_inner_zone = 0
    n_patchwork_ground = 0
    inner_zone_m = cfg.patchwork.inner_zone_m

    dynamic_keys, classify_origin, classify_voxel_size = _load_dynamic_voxel_set(
        bag_id, chunk_id
    )

    far_road_m = cfg.patchwork.far_road_m
    if not _poses_have_height(bag_id, chunk_id):
        log.info(
            "chunk %s: no far road: every pose has the same height, so road seen "
            "from further away lies at another height than it does from near by",
            chunk_id,
        )
        far_road_m = 0.0

    for row in tqdm(
        meta_rows,
        desc=f"ground chunk {chunk_id}",
        unit="sweep",
    ):
        # parquet stores missing columns as None — treat as valid=True;
        # skip only on explicit valid=False.
        if row.get("valid") is False:
            continue
        data = read_world(row["world_path"])
        if data.ground_mask is None:
            continue
        n_with_mask += 1
        mask = data.ground_mask
        n_classified_pts += int(mask.shape[0])
        if mask.sum() == 0:
            continue
        if data.origin is None:
            raise ArtifactFormatError(
                local_path(row["world_path"]),
                "ground_mask without the sensor origin Step C measures ground "
                "range from; re-run lidar_preprocessing with --force",
            )
        xyz = data.xyz[mask]
        n_patchwork_ground += xyz.shape[0]
        away = np.hypot(xyz[:, 0] - data.origin[0], xyz[:, 1] - data.origin[1])
        near = away < inner_zone_m
        n_beyond_inner_zone += int((~near).sum())
        far = _drop_dynamic_voxel_points(
            xyz[~near & (away < far_road_m)],
            dynamic_keys,
            classify_origin,
            classify_voxel_size,
            chunk_id=chunk_id,
        )
        far = _one_per_cell(far, cfg.patchwork.ground_cell_size_m)
        if far.shape[0] > 0:
            far_chunks.append(far)
            far_sweep_of.append(n_with_mask)
        xyz = xyz[near]
        n_before = xyz.shape[0]
        xyz = _drop_dynamic_voxel_points(
            xyz,
            dynamic_keys,
            classify_origin,
            classify_voxel_size,
            chunk_id=chunk_id,
        )
        n_dropped_dynamic += n_before - xyz.shape[0]
        if xyz.shape[0] == 0:
            continue
        ground_chunks.append(xyz)
        sweep_of.append(n_with_mask)

    if n_with_mask == 0:
        log.warning(
            "chunk %s: no sweeps carry ground_mask (pypatchworkpp unavailable upstream); writing sentinel ground.npz",
            chunk_id,
        )
        return _save_ground(
            bag_id,
            chunk_id,
            np.empty((0, 3), dtype=np.float64),
            cfg.patchwork,
            status="skipped_no_ground_mask",
        )

    if ground_chunks:
        ground_pts = np.concatenate(ground_chunks, axis=0)
    else:
        ground_pts = np.empty((0, 3), dtype=np.float64)

    sweep = np.repeat(np.array(sweep_of, np.int64), [len(g) for g in ground_chunks])
    road = _on_the_road(ground_pts, sweep, cfg.patchwork.ground_cell_size_m)
    n_off_road = int((~road).sum())
    ground_pts = ground_pts[road]
    far_road = _far_road(
        ground_pts,
        sweep[road],
        np.concatenate(far_chunks) if far_chunks else np.empty((0, 3)),
        np.repeat(np.array(far_sweep_of, np.int64), [len(f) for f in far_chunks]),
        cfg.patchwork.ground_cell_size_m,
    )
    n_ground = ground_pts.shape[0]
    n_nonground = n_classified_pts - n_patchwork_ground
    log.info(
        "chunk %s: aggregated ground=%d nonground=%d dropped_dynamic=%d "
        "beyond_inner_zone(%.2f m)=%d off_the_road=%d far_road_cells=%d "
        "across %d classified sweeps",
        chunk_id,
        n_ground,
        n_nonground,
        n_dropped_dynamic,
        inner_zone_m,
        n_beyond_inner_zone,
        n_off_road,
        len(far_road),
        n_with_mask,
    )

    return _save_ground(
        bag_id,
        chunk_id,
        ground_pts,
        cfg.patchwork,
        status="ok" if n_ground > 0 else "empty",
        n_nonground=n_nonground,
        n_dropped_dynamic=n_dropped_dynamic,
        n_beyond_inner_zone=n_beyond_inner_zone,
        n_off_road=n_off_road,
        far_road=far_road,
    )


def _save_ground(
    bag_id: str,
    chunk_id: str,
    ground_pts: np.ndarray,
    params: PatchworkParams,
    *,
    status: str = "ok",
    n_nonground: int = 0,
    n_dropped_dynamic: int = 0,
    n_beyond_inner_zone: int = 0,
    n_off_road: int = 0,
    far_road: np.ndarray | None = None,
) -> GroundResult:
    height_grid, normal_grid, grid_origin = _build_height_grid(
        ground_pts, cell_size=params.ground_cell_size_m
    )
    out_uri = ground_artifact.write(
        bag_id,
        chunk_id,
        ground_artifact.GroundGrid(
            height_grid,
            normal_grid,
            grid_origin,
            params.ground_cell_size_m,
            far_road=far_road,
        ),
        ground_pts,
        status=status,
    )
    return GroundResult(
        n_ground=int(ground_pts.shape[0]),
        n_nonground=int(n_nonground),
        ground_path=out_uri,
        status=status,
        n_dropped_dynamic=int(n_dropped_dynamic),
        n_beyond_inner_zone=int(n_beyond_inner_zone),
        n_off_road=int(n_off_road),
        n_far_road_cells=0 if far_road is None else len(far_road),
    )
