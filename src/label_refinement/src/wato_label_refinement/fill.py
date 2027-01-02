"""Boxes for the frames a vehicle misses between its first and its last.

A sweep without a box of a track becomes a frame of its estimate.Track that
holds no measurement. The estimate's own motion model then places it between
its finished neighbours, which stay as they are, and says how sure it is of
that. Nothing here is tuned: a long gap is not cut off, its boxes are only less
certain.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from wato_label_refinement import estimate


def with_empty_frames(
    trk: estimate.Track,
    t: np.ndarray,
    seen_dt: np.ndarray,
    ego: np.ndarray,
) -> tuple[estimate.Track, np.ndarray]:
    """(the track with a frame that measures nothing at each of the times t (K,)
    on trk.t's clock, which of its frames are the track's own (N + K,) bool). seen_dt: (K,) when the laser passed the
    vehicle there, less t. ego: (K, 2) the sensor's position, on trk.ego's
    origin. Times lie between the track's first and last."""
    n, k = len(trk.t), len(t)
    both = np.concatenate([trk.t, t])
    order = np.argsort(both, kind="stable")
    both = both[order]
    if k and not (np.diff(both) > 0).all():
        raise ValueError("a frame to fill is at another frame's time")
    if k and not (trk.t[0] < np.min(t) and np.max(t) < trk.t[-1]):
        raise ValueError("a frame to fill is outside the track")
    own = order < n
    at = np.flatnonzero(own)  # where each of the track's frames went

    def put(x: np.ndarray, empty) -> np.ndarray:
        out = np.full((n + k, *x.shape[1:]), empty, dtype=x.dtype)
        out[at] = x
        return out

    hulls: list = [None] * (n + k)
    for i, hull in zip(at, trk.hulls):
        hulls[i] = hull
    new = order[~own] - n
    sensor, passed = put(trk.ego, 0.0), put(trk.seen_dt, 0.0)
    sensor[~own] = np.asarray(ego, float).reshape(k, 2)[new]
    passed[~own] = np.asarray(seen_dt, float)[new]
    return (
        replace(
            trk,
            t=both,
            seen_dt=passed,
            ego=sensor,
            det=put(trk.det, np.nan),
            hulls=hulls,
            n_returns=put(trk.n_returns, 0),
            ground_z=put(trk.ground_z, np.nan),
            outlines=replace(trk.outlines, frame=at[trk.outlines.frame]),
            roof=replace(trk.roof, frame=at[trk.roof.frame]),
            hidden=None if trk.hidden is None else put(trk.hidden, 0.0),
            parts=np.repeat(np.diff(at), np.diff(at)).astype(float),
        ),
        own,
    )


def between(
    full: estimate.Track,
    own: np.ndarray,
    sol: estimate.Solution,
    noise: estimate.Noise,
) -> tuple[np.ndarray, np.ndarray]:
    """with_empty_frames' track and its solved own frames -> (the empty frames'
    states (K, 6), the covariance of each one's x, y and heading (K, 3, 3),
    with what its neighbours leave open in it)."""
    t, at = full.t, full.t[own]
    Y = np.empty((len(t), estimate._K))
    for p in range(estimate._K):
        Y[:, p] = np.interp(t, at, sol.state[:, p])
    if not full.still:  # where a white-noise acceleration alone takes it
        for p, v in ((estimate._X, estimate._VX), (estimate._Y, estimate._VY)):
            way = CubicHermiteSpline(at, sol.state[:, p], sol.state[:, v])
            Y[~own, p], Y[~own, v] = way(t[~own]), way(t[~own], 1)
    ls = np.log(sol.size)
    view = estimate.view(full, Y[:, :4], sol.size)
    cols = estimate._columns(len(t), full.still)
    free = cols[~own].ravel() if not full.still else np.empty(0, int)
    for _ in range(20 if free.size else 0):
        res = estimate.residuals(full, Y, ls, view, noise).innovations(t, noise)
        w, _ = estimate._weights(res, noise)
        J = res.J[:, free]
        step = estimate._factor(J, w, 0.0).solve(-(J.T @ (w * res.r)))
        Y[~own] += step.reshape(-1, estimate._K)
        if np.abs(step).max() < 1e-4:
            break
    res = estimate.residuals(full, Y, ls, view, noise).innovations(t, noise)
    w, _ = estimate._weights(res, noise)
    H = estimate._factor(res.J, w, 0.0)
    cov = np.empty((int((~own).sum()), 3, 3))
    for q, c in enumerate(cols[~own][:, [estimate._X, estimate._Y, estimate._PSI]]):
        unit = np.zeros((res.J.shape[1], 3))
        unit[c, range(3)] = 1.0
        cov[q] = H.solve(unit)[c]
    return Y[~own], cov
