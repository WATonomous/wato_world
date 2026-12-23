"""DBSCAN at several radii from one neighbour pass (Numba).

The bank clusters a frame at SAL's six radii with one min_samples. Every
radius's neighbours are among the pairs within the largest one, so one sweep
over those pairs (a uniform grid of the largest radius) counts each point's
neighbours at every radius and records each pair once with the radii it is
within. Each radius is then standard DBSCAN on those pairs: cores are points
with at least min_samples neighbours, self included; clusters are the
connected components of the core graph, numbered by their lowest input row;
a border point takes the lowest cluster among its core neighbours. These are
ordered DBSCAN expansion's labels (scan_refinement's tests compare them with
a textbook implementation).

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

# One bit per radius in a pair's uint16 mask.
MAX_RADII = 16
# No core neighbour (a border's running minimum before any).
_NONE = np.iinfo(np.int64).max
# Chunks running at once across run()'s worker processes (share_cores), or
# None: a single process, whose thread count set_threads fixes.
_running = None


@numba.njit(cache=True)
def _cell_range(ukeys: np.ndarray, starts: np.ndarray, n: int, key: int):
    """[lo, hi) of the cell's points in grid order; empty when unoccupied."""
    i = np.searchsorted(ukeys, key)
    if i < ukeys.shape[0] and ukeys[i] == key:
        hi = starts[i + 1] if i + 1 < ukeys.shape[0] else n
        return starts[i], hi
    return 0, 0


@numba.njit(cache=True, parallel=True)
def _count(
    xyz: np.ndarray,  # (N, 3) float64, grid order
    cells: np.ndarray,  # (N, 3) int64 cell coordinates, grid order
    ukeys: np.ndarray,  # occupied cell keys, ascending
    starts: np.ndarray,  # first grid-order row of each occupied cell
    dims: np.ndarray,  # (3,) int64 grid extent in cells
    r2: np.ndarray,  # (S,) float64 squared radii
    counts: np.ndarray,  # (N, S) int32 out: neighbours within each radius
    n_pairs: np.ndarray,  # (N,) int64 out: later rows within the largest radius
) -> None:
    n = xyz.shape[0]
    n_radii = r2.shape[0]
    r2_max = r2.max()
    for p in numba.prange(n):
        px = xyz[p, 0]
        py = xyz[p, 1]
        pz = xyz[p, 2]
        m = 0
        for dx in range(-1, 2):
            x = cells[p, 0] + dx
            if x < 0 or x >= dims[0]:
                continue
            for dy in range(-1, 2):
                y = cells[p, 1] + dy
                if y < 0 or y >= dims[1]:
                    continue
                for dz in range(-1, 2):
                    z = cells[p, 2] + dz
                    if z < 0 or z >= dims[2]:
                        continue
                    lo, hi = _cell_range(
                        ukeys, starts, n, (x * dims[1] + y) * dims[2] + z
                    )
                    for q in range(lo, hi):
                        ex = px - xyz[q, 0]
                        ey = py - xyz[q, 1]
                        ez = pz - xyz[q, 2]
                        d2 = ex * ex + ey * ey + ez * ez
                        if d2 > r2_max:
                            continue
                        for s in range(n_radii):
                            if d2 <= r2[s]:
                                counts[p, s] += 1
                        if q > p:
                            m += 1
        n_pairs[p] = m


@numba.njit(cache=True, parallel=True)
def _pairs(
    xyz: np.ndarray,
    cells: np.ndarray,
    ukeys: np.ndarray,
    starts: np.ndarray,
    dims: np.ndarray,
    r2: np.ndarray,
    offsets: np.ndarray,  # (N + 1,) int64: row p's pairs are [offsets[p], offsets[p+1])
    nbr: np.ndarray,  # (P,) int32 out: the later row of each pair
    mask: np.ndarray,  # (P,) uint16 out: bit s set when the pair is within radius s
) -> None:
    n = xyz.shape[0]
    n_radii = r2.shape[0]
    r2_max = r2.max()
    for p in numba.prange(n):
        px = xyz[p, 0]
        py = xyz[p, 1]
        pz = xyz[p, 2]
        k = offsets[p]
        for dx in range(-1, 2):
            x = cells[p, 0] + dx
            if x < 0 or x >= dims[0]:
                continue
            for dy in range(-1, 2):
                y = cells[p, 1] + dy
                if y < 0 or y >= dims[1]:
                    continue
                for dz in range(-1, 2):
                    z = cells[p, 2] + dz
                    if z < 0 or z >= dims[2]:
                        continue
                    lo, hi = _cell_range(
                        ukeys, starts, n, (x * dims[1] + y) * dims[2] + z
                    )
                    for q in range(max(lo, p + 1), hi):
                        ex = px - xyz[q, 0]
                        ey = py - xyz[q, 1]
                        ez = pz - xyz[q, 2]
                        d2 = ex * ex + ey * ey + ez * ez
                        if d2 > r2_max:
                            continue
                        bits = 0
                        for s in range(n_radii):
                            if d2 <= r2[s]:
                                bits |= 1 << s
                        nbr[k] = q
                        mask[k] = bits
                        k += 1


@numba.njit(cache=True)
def _find(parent: np.ndarray, i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]  # path halving
        i = parent[i]
    return i


@numba.njit(cache=True, parallel=True)
def _label(
    position: np.ndarray,  # (N,) int64: input row -> grid-order row
    core: np.ndarray,  # (N, S) bool, grid order
    offsets: np.ndarray,
    nbr: np.ndarray,
    mask: np.ndarray,
    labels: np.ndarray,  # (S, N) int64 out, input order, preset to -1
) -> None:
    n = position.shape[0]
    n_radii = core.shape[1]
    none = _NONE
    for s in numba.prange(n_radii):
        # Components of the core graph.
        parent = np.arange(n)
        for p in range(n):
            if not core[p, s]:
                continue
            for k in range(offsets[p], offsets[p + 1]):
                if ((mask[k] >> s) & 1) == 0:
                    continue
                q = nbr[k]
                if not core[q, s]:
                    continue
                a = _find(parent, p)
                b = _find(parent, q)
                if a < b:
                    parent[b] = a
                elif b < a:
                    parent[a] = b
        # Numbered by their lowest input row, as ordered expansion meets them.
        root_label = np.full(n, -1, np.int64)
        core_label = np.full(n, -1, np.int64)
        next_label = 0
        for i in range(n):
            p = position[i]
            if core[p, s]:
                r = _find(parent, p)
                if root_label[r] < 0:
                    root_label[r] = next_label
                    next_label += 1
                core_label[p] = root_label[r]
                labels[s, i] = root_label[r]
        # A border point joins the lowest cluster among its core neighbours.
        lowest = np.full(n, none, np.int64)
        for p in range(n):
            for k in range(offsets[p], offsets[p + 1]):
                if ((mask[k] >> s) & 1) == 0:
                    continue
                q = nbr[k]
                if core[p, s] and not core[q, s]:
                    if core_label[p] < lowest[q]:
                        lowest[q] = core_label[p]
                elif core[q, s] and not core[p, s]:
                    if core_label[q] < lowest[p]:
                        lowest[p] = core_label[q]
        for i in range(n):
            p = position[i]
            if not core[p, s] and lowest[p] != none:
                labels[s, i] = lowest[p]


def multiscale_dbscan(xyz: np.ndarray, radii_m, min_samples: int) -> np.ndarray:
    """(len(radii_m), N) int64 DBSCAN labels of xyz at each radius (-1: noise),
    in the given radius order."""
    xyz = np.ascontiguousarray(xyz, dtype=np.float64).reshape(-1, 3)
    radii = np.asarray(radii_m, dtype=np.float64)
    n = len(xyz)
    if not 1 <= len(radii) <= MAX_RADII:
        raise ValueError(f"1 to {MAX_RADII} radii, got {len(radii)}")
    if not np.isfinite(xyz).all():
        raise ValueError("DBSCAN points must be finite")
    labels = np.full((len(radii), n), -1, np.int64)
    if n == 0:
        return labels
    r2 = radii * radii
    # A cell a hair wider than the largest radius: a pair within it then lies
    # in the same or adjacent cells whatever the rounding of the division.
    cell = float(radii.max()) * (1.0 + 1e-9)
    cells = np.floor((xyz - xyz.min(axis=0)) / cell).astype(np.int64)
    dims = cells.max(axis=0) + 1
    key = (cells[:, 0] * dims[1] + cells[:, 1]) * dims[2] + cells[:, 2]
    order = np.argsort(key, kind="stable")
    position = np.empty(n, np.int64)
    position[order] = np.arange(n)
    xyz_g = np.ascontiguousarray(xyz[order])
    cells_g = np.ascontiguousarray(cells[order])
    ukeys, starts = np.unique(key[order], return_index=True)
    starts = starts.astype(np.int64)

    if _running is not None:
        set_threads((os.cpu_count() or 1) // max(1, _running.value))
    counts = np.zeros((n, len(radii)), np.int32)
    n_pairs = np.zeros(n, np.int64)
    _count(xyz_g, cells_g, ukeys, starts, dims, r2, counts, n_pairs)
    offsets = np.zeros(n + 1, np.int64)
    np.cumsum(n_pairs, out=offsets[1:])
    nbr = np.empty(offsets[-1], np.int32)
    mask = np.empty(offsets[-1], np.uint16)
    _pairs(xyz_g, cells_g, ukeys, starts, dims, r2, offsets, nbr, mask)
    _label(position, counts >= min_samples, offsets, nbr, mask, labels)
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
