"""Amanatides-Woo 3D-DDA ray traversal for voxel log-odds updates."""

from .dispatch import (
    _MISSING_NUMBA_MSG,
    _NUMBA_AVAILABLE,
    _NUMBA_IMPORT_ERROR,
    ShardedLogOdds,
    accumulate_cov,
    apply_global_map_boost,
    build_hit_shield,
    compute_normal_table,
    compute_normals,
    extract_log_odds_arrays,
    make_cov_dicts,
    make_log_odds_dicts,
    make_normal_dicts,
    make_shield_dict,
    update_sweep_log_odds,
)

__all__ = [
    "ShardedLogOdds",
    "accumulate_cov",
    "apply_global_map_boost",
    "build_hit_shield",
    "compute_normal_table",
    "compute_normals",
    "extract_log_odds_arrays",
    "make_cov_dicts",
    "make_log_odds_dicts",
    "make_normal_dicts",
    "make_shield_dict",
    "update_sweep_log_odds",
    "_NUMBA_AVAILABLE",
    "_MISSING_NUMBA_MSG",
    "_NUMBA_IMPORT_ERROR",
]
