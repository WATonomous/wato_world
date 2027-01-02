"""DBSCAN at several radii, each on a grid fine enough to skip most pairs (Numba).

The bank clusters a frame at SAL's six radii with one min_samples. Each radius r
is exact DBSCAN: cores are points with at least min_samples neighbours, self
included; clusters are the connected components of the core graph, numbered by
their lowest input row; a border point takes the lowest cluster among its core
neighbours. These are ordered DBSCAN expansion's labels (scan_refinement's tests
compare them with a textbook implementation).

On a pooled cloud a point has several hundred neighbours at the larger radii, and
almost none of those pairs decide anything (Gunawan's grid DBSCAN; Gan & Tao,
SIGMOD 2015). In a cube with a side of r / sqrt(3) all points lie within r of each
other, so:

- a cell with min_samples points or more is all core, without a distance; a
  point in any other cell counts neighbours only until it has enough;
- a cell's cores are one piece, so two cells need one pair of cores within r to
  join, and none when other cells joined them already;
- a border point needs one core within r per cell, of the cells whose cluster is
  lower than the one it has.

A pair is within radius r when (dx*dx + dy*dy) + dz*dz <= r*r in float64,
SciPy cKDTree's test for p = 2, so the labels are those of a cKDTree
implementation, ties at r included.

Imported by scan_refinement; numba is required (no slow fallback).
"""

from __future__ import annotations

import contextlib
import os

import numba
import numpy as np

# A point's neighbours lie at most this many cells away: r is sqrt(3) sides.
_REACH = 2
# Chunks running at once across run()'s worker processes (share_cores), or
# None: a single process, whose thread count set_threads fixes.
_running = None


@numba.njit(cache=True)
def _find(parent: np.ndarray, i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]  # path halving
        i = parent[i]
    return i


@numba.njit(cache=True)
def _gap2(box: np.ndarray, x: float, y: float, z: float) -> float:
    """Squared distance from a point to a cell's box (its points' min, then max).
    Rounded the way a pair's is, it never exceeds that of any point inside."""
    ex = max(box[0] - x, x - box[3], 0.0)
    ey = max(box[1] - y, y - box[4], 0.0)
    ez = max(box[2] - z, z - box[5], 0.0)
    return ex * ex + ey * ey + ez * ez


@numba.njit(cache=True)
def _core_within(
    xyz: np.ndarray,
    core: np.ndarray,
    lo: int,
    hi: int,
    x: float,
    y: float,
    z: float,
    r2: float,
) -> bool:
    """Whether one of the cores in rows [lo, hi) lies within the radius."""
    for q in range(lo, hi):
        if core[q]:
            ex = x - xyz[q, 0]
            ey = y - xyz[q, 1]
            ez = z - xyz[q, 2]
            if ex * ex + ey * ey + ez * ez <= r2:
                return True
    return False


@numba.njit(cache=True)
def _touch(
    xyz: np.ndarray,
    core: np.ndarray,
    starts: np.ndarray,
    box: np.ndarray,
    a: int,
    b: int,
    r2: float,
) -> bool:
    """Whether a core of cell a and one of cell b lie within the radius."""
    ex = max(box[b, 0] - box[a, 3], box[a, 0] - box[b, 3], 0.0)
    ey = max(box[b, 1] - box[a, 4], box[a, 1] - box[b, 4], 0.0)
    ez = max(box[b, 2] - box[a, 5], box[a, 2] - box[b, 5], 0.0)
    if ex * ex + ey * ey + ez * ez > r2:
        return False
    for p in range(starts[a], starts[a + 1]):
        x, y, z = xyz[p, 0], xyz[p, 1], xyz[p, 2]
        if not core[p] or _gap2(box[b], x, y, z) > r2:
            continue
        if _core_within(xyz, core, starts[b], starts[b + 1], x, y, z, r2):
            return True
    return False


@numba.njit(cache=True)
def _at_radius(
    points: np.ndarray,  # (N, 3) float64, input order
    low: np.ndarray,  # (3,) float64 their minimum
    high: np.ndarray,
    r: float,
    min_samples: int,
    labels: np.ndarray,  # (N,) int64 out, preset to -1
) -> None:
    n = points.shape[0]
    r2 = r * r
    # A hair narrower than r / sqrt(3): two points of a cell are then within r
    # whatever the rounding of the division. Empty cells around the grid keep a
    # neighbour's key from wrapping into the next row.
    side = r / np.sqrt(3.0) * (1.0 - 1e-9)
    ny = np.int64((high[1] - low[1]) / side) + 1 + 2 * _REACH
    nz = np.int64((high[2] - low[2]) / side) + 1 + 2 * _REACH
    key = np.empty(n, np.int64)
    for i in range(n):
        cx = np.int64((points[i, 0] - low[0]) / side) + _REACH
        cy = np.int64((points[i, 1] - low[1]) / side) + _REACH
        cz = np.int64((points[i, 2] - low[2]) / side) + _REACH
        key[i] = (cx * ny + cy) * nz + cz
    order = np.argsort(key, kind="mergesort")

    # The points in cell order, and each occupied cell's rows, key and box.
    xyz = np.empty((n, 3), np.float64)
    cell_of = np.empty(n, np.int32)
    starts = np.empty(n + 1, np.int64)
    n_cells = 0
    last = np.int64(-1)
    for p in range(n):
        i = order[p]
        xyz[p] = points[i]
        if key[i] != last:
            last = key[i]
            starts[n_cells] = p
            n_cells += 1
        cell_of[p] = n_cells - 1
    starts[n_cells] = n
    keys = np.empty(n_cells, np.int64)
    box = np.empty((n_cells, 6), np.float64)
    for c in range(n_cells):
        keys[c] = key[order[starts[c]]]
        for d in range(3):
            column = xyz[starts[c] : starts[c + 1], d]
            box[c, d] = column.min()
            box[c, d + 3] = column.max()

    # Columns of cells around a cell. A column's cells follow each other in the
    # key order, and as the cell moves up, so does where its columns begin.
    width = 2 * _REACH + 1
    shift = np.empty(width * width, np.int64)
    for dx in range(width):
        for dy in range(width):
            shift[dx * width + dy] = ((dx - _REACH) * ny + dy - _REACH) * nz - _REACH
    near = np.empty(width**3, np.int64)

    core = np.zeros(n, np.bool_)
    column_at = np.zeros(len(shift), np.int64)
    for c in range(n_cells):
        if starts[c + 1] - starts[c] >= min_samples:
            core[starts[c] : starts[c + 1]] = True
            continue
        m = _cells_around(keys, shift, column_at, c, near)
        for p in range(starts[c], starts[c + 1]):
            x, y, z = xyz[p, 0], xyz[p, 1], xyz[p, 2]
            count = starts[c + 1] - starts[c]
            for k in range(m):
                b = near[k]
                if b == c or _gap2(box[b], x, y, z) > r2:
                    continue
                for q in range(starts[b], starts[b + 1]):
                    ex = x - xyz[q, 0]
                    ey = y - xyz[q, 1]
                    ez = z - xyz[q, 2]
                    if ex * ex + ey * ey + ez * ez <= r2:
                        count += 1
                        if count >= min_samples:
                            break
                if count >= min_samples:
                    break
            core[p] = count >= min_samples

    # Cells whose cores connect, joined through the ones side by side first: the
    # ones further apart are then mostly in one piece already.
    has_core = np.zeros(n_cells, np.bool_)
    for p in range(n):
        if core[p]:
            has_core[cell_of[p]] = True
    parent = np.arange(n_cells)
    for beside in (True, False):
        column_at[:] = 0
        for a in range(n_cells):
            if not has_core[a]:
                continue
            m = _cells_around(keys, shift, column_at, a, near)
            for k in range(m):
                b = near[k]
                if b <= a or not has_core[b]:
                    continue
                if beside and (
                    box[b, 0] - box[a, 3] > side
                    or box[b, 1] - box[a, 4] > side
                    or box[b, 2] - box[a, 5] > side
                ):
                    continue
                i = _find(parent, a)
                j = _find(parent, b)
                if i != j and _touch(xyz, core, starts, box, a, b, r2):
                    parent[max(i, j)] = min(i, j)

    # Numbered by their lowest input row, as ordered expansion meets them.
    position = np.empty(n, np.int64)
    for p in range(n):
        position[order[p]] = p
    cluster = np.full(n_cells, -1, np.int64)  # by root, then by cell
    next_label = 0
    for i in range(n):
        p = position[i]
        if core[p]:
            root = _find(parent, cell_of[p])
            if cluster[root] < 0:
                cluster[root] = next_label
                next_label += 1
            labels[i] = cluster[root]
    for c in range(n_cells):
        if has_core[c]:
            cluster[c] = cluster[_find(parent, c)]

    # A border point joins the lowest cluster among its core neighbours.
    column_at[:] = 0
    for c in range(n_cells):
        if starts[c + 1] - starts[c] >= min_samples:
            continue
        m = -1
        for p in range(starts[c], starts[c + 1]):
            if core[p]:
                continue
            if m < 0:
                m = _cells_around(keys, shift, column_at, c, near)
            x, y, z = xyz[p, 0], xyz[p, 1], xyz[p, 2]
            lowest = np.int64(-1)
            for k in range(m):
                b = near[k]
                if not has_core[b] or (0 <= lowest <= cluster[b]):
                    continue
                if _gap2(box[b], x, y, z) <= r2 and _core_within(
                    xyz, core, starts[b], starts[b + 1], x, y, z, r2
                ):
                    lowest = cluster[b]
            labels[order[p]] = lowest


@numba.njit(cache=True)
def _cells_around(
    keys: np.ndarray,  # occupied cells, ascending
    shift: np.ndarray,  # (M,) key of each column's first cell, less the cell's
    column_at: np.ndarray,  # (M,) where each column was last found; moved on
    c: int,  # not before the last call's
    near: np.ndarray,  # out
) -> int:
    """How many occupied cells lie within _REACH of cell c, itself included;
    near holds them."""
    n_cells = len(keys)
    m = 0
    for j in range(len(shift)):
        first = keys[c] + shift[j]
        i = column_at[j]
        while i < n_cells and keys[i] < first:
            i += 1
        column_at[j] = i
        while i < n_cells and keys[i] <= first + 2 * _REACH:
            near[m] = i
            m += 1
            i += 1
    return m


@numba.njit(cache=True, parallel=True)
def _at_radii(
    points: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    radii: np.ndarray,
    min_samples: int,
    labels: np.ndarray,  # (S, N) int64 out, preset to -1
) -> None:
    for s in numba.prange(len(radii)):
        _at_radius(points, low, high, radii[s], min_samples, labels[s])


def multiscale_dbscan(xyz: np.ndarray, radii_m, min_samples: int) -> np.ndarray:
    """(len(radii_m), N) int64 DBSCAN labels of xyz at each radius (-1: noise),
    in the given radius order."""
    xyz = np.ascontiguousarray(xyz, dtype=np.float64).reshape(-1, 3)
    radii = np.asarray(radii_m, dtype=np.float64)
    n = len(xyz)
    if not (len(radii) and (radii > 0).all()):
        raise ValueError(f"DBSCAN radii must be positive, got {radii.tolist()}")
    if not np.isfinite(xyz).all():
        raise ValueError("DBSCAN points must be finite")
    labels = np.full((len(radii), n), -1, np.int64)
    if n == 0:
        return labels
    if _running is not None:
        set_threads((os.cpu_count() or 1) // max(1, _running.value))
    _at_radii(xyz, xyz.min(axis=0), xyz.max(axis=0), radii, min_samples, labels)
    return labels


def set_threads(n: int) -> None:
    """Threads for the kernels in this process (at most numba's pool size)."""
    numba.set_num_threads(max(1, min(int(n), numba.config.NUMBA_NUM_THREADS)))


def share_cores(running) -> None:
    """ProcessPoolExecutor initializer: from now on each bank uses
    cores // (chunks running at that moment) threads, so the chunks still
    running take over the cores of those that finished. ``running`` is a
    multiprocessing.Value shared by the pool, counted by running_chunk. The
    thread count doesn't change the labels."""
    global _running
    _running = running


@contextlib.contextmanager
def running_chunk():
    """Counts this process's chunk in share_cores' tally while it runs."""
    if _running is None:
        yield
        return
    with _running.get_lock():
        _running.value += 1
    try:
        yield
    finally:
        with _running.get_lock():
            _running.value -= 1
