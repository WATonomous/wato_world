"""Datasheet-derived LiDAR sensor model — one profile per physical scanner.

This module is the single source of every per-sensor number the component
uses. YAML picks a profile (per lidar_id on a mixed rig); it never states a
physical constant. Two groups of fields live here:

**Datasheet specs** — `beams`, `fov_up_deg`, `fov_down_deg`, `range_sigma_m`,
`beam_divergence_rad`, `max_range_m`, `sweep_duration_ms`, `rotation_dir`,
`firing_cycle_us`. These are published numbers; a wrong value
is a bug with a citable answer. Everything downstream reads them: deskew's
azimuth-to-time synthesis, classify's log-odds constants and carve geometry,
and IWU's spherical projection.

**Inverse-sensor-model probabilities** — `p_hit`, `p_miss`, `k_sigma`,
`p_map_prior`. These are NOT on any datasheet. They are the occupancy-grid
reliability parameters of Thrun, *Probabilistic Robotics* ch. 9, and the
component's only tuning surface. They live in code, with their reasoning
(below), not in YAML: a config that can move them will be tuned per bag until
labels stop being comparable.

**Brightness against the training scanner** — `as_trained`. Measured, not on
a datasheet: what the scanner BEVFusion was trained on (nuScenes' HDL-32E)
reads where this one reads a given brightness at a given distance. Only
detection_3d uses it; intensity on disk stays the scanner's own.

Derived quantities (`l_occ`, `l_free`, decision thresholds, range credibility,
carve margin, grazing gate) are properties/methods here only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

# Why the inverse-sensor-model probabilities are what they are.
#
# p_hit = 0.88 — P(voxel occupied | a return landed in it). Below 1 because a
#   return is not proof of a persistent surface: rain, dust, exhaust, spray and
#   mixed (edge-straddling) pixels all produce returns from empty space, and a
#   single sweep cannot tell those from a wall. 0.88 gives l_occ ≈ 2.0. Any
#   value in 0.85–0.92 behaves the same; the classifier is insensitive here
#   because the decision is a threshold on accumulated evidence, not on one
#   observation.
#
# p_miss = 0.40 — P(voxel occupied | a ray passed through it). Below 0.5 (a
#   pass-through IS evidence of free space) but not far below, because a
#   pass-through is the weaker of the two measurements: the beam has finite
#   width, so a ray recorded as passing "through" a voxel may have missed a
#   thin object — a pole, a railing, a pedestrian's arm — inside it. The
#   asymmetry l_occ ≈ 2.0 vs l_free ≈ 0.4 encodes "it takes about five carves
#   to undo one hit", which is what makes a parked car read static and a
#   driving car read dynamic over a chunk.
#
# No clamp. Log-odds accumulate unbounded over the chunk, so the verdict is
#   the chunk's total evidence whatever order the sweeps arrive in. The usual
#   occupancy-grid clamp (±4.6 at 0.99) lets the last ~23 observations decide:
#   a wall seen solidly, then passed through by the rays of a car driving
#   away, ends dynamic. A chunk is tens of seconds, too short to ossify; a car
#   that parks for most of one and then leaves reads static there, and evicting
#   it is IWU's job at bag level (Step E).
#
# k_sigma = 3.0 — how many sigmas of endpoint uncertainty to protect from
#   self-carving, used by both `carve_margin_m` and `grazing_cos_threshold`.
#   3σ ⇒ ~99.7% of the endpoint's error distribution falls inside the margin,
#   so a surface carves itself away in under 0.3% of rays. This is a
#   confidence level, not a tuned distance — the metres come from the
#   sensor's σ_range and the bag's estimated σ_pose.
#
# p_map_prior = 0.75 — one-time reinforcement applied to a voxel matched
#   against the bag-level global static map in two-pass mode (l ≈ 1.1, i.e.
#   worth about half a hit). Deliberately weaker than l_occ: the prior says
#   "other chunks saw structure here", which is supporting evidence, not a
#   measurement of this chunk.
#
# What would move these: a labelled static/dynamic benchmark on WATO bags.
# Until that exists, they stay fixed — shared across all profiles, so a
# profile switch changes geometry only, never the decision rule.
_P_HIT = 0.88
_P_MISS = 0.40


def logit(p: float) -> float:
    """ln(p / (1 - p))."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"logit() needs p in (0, 1), got {p}")
    return math.log(p / (1.0 - p))


# The scanner the detector's training data (nuScenes LIDAR_TOP) came from.
TRAINING_SCANNER = "hdl32e"

# Brightness the curves are tabled at, and the first Velodyne reading that means
# a retroreflector: 0-99 is diffuse reflectivity, 100 up a separate scale.
_BRIGHTNESS = (0, 2, 4, 7, 10, 15, 20, 30, 40, 50, 65, 80, 99)
_RETROREFLECTOR = 100
# Up to here the two scanners' scales are taken as equal. Assumed, not shown:
# the curves compare a patch seen from afar with the same patch seen from
# 7-13 m, so a gain common to every distance would not show in them.
_NO_CHANGE_M = 10.0


@dataclass(frozen=True)
class AsTrained:
    """A scanner's brightness as the training scanner would have read it.

    A Velodyne corrects its brightness for distance, and not every one alike,
    so the ratio between two of them depends on the distance as well as on the
    brightness. Fit on static patches, road and upright, that each scanner saw
    from 7-13 m and again from further away at the same angle
    (docs/detection_3d_measurements.md, "LiDAR brightness").

    by_range: (range [m], what the training scanner reads at each of
    _BRIGHTNESS). Linear in range between rows and unchanged to _NO_CHANGE_M;
    past the last row, which is as far as was measured, the last row holds.
    Empty: unchanged at every range.
    """

    by_range: tuple[tuple[float, tuple[float, ...]], ...]

    def __call__(self, intensity: np.ndarray, range_m: np.ndarray) -> np.ndarray:
        """(N,) float32."""
        rows = ((_NO_CHANGE_M, _BRIGHTNESS), *self.by_range)
        ranges = np.array([r for r, _ in rows])
        row = np.interp(range_m, ranges, np.arange(len(rows)))
        x = np.log2(np.asarray(intensity, dtype=np.float64) + 1.0)
        knots = np.log2(np.array(_BRIGHTNESS) + 1.0)
        out = np.zeros_like(x)
        for i, (_, reads) in enumerate(rows):
            weight = np.maximum(0.0, 1.0 - np.abs(row - i))
            out += weight * np.interp(x, knots, np.log2(np.array(reads) + 1.0))
        diffuse = np.asarray(intensity) < _RETROREFLECTOR
        return np.where(diffuse, np.exp2(out) - 1.0, intensity).astype(np.float32)


@dataclass(frozen=True)
class SensorModel:
    """One physical scanner's datasheet specs + the constants derived from them.

    Datasheet fields:
        beams:               vertical channel count (= range-image rows).
        fov_up_deg:          vertical FoV upper bound [deg].
        fov_down_deg:        vertical FoV lower bound [deg], negative.
        range_sigma_m:       1σ range accuracy [m].
        beam_divergence_rad: full-angle beam divergence [rad].
        max_range_m:         max usable range [m]; also the carve compute guard.
        sweep_duration_ms:   one full rotation [ms]; azimuth→time synthesis.
        rotation_dir:        spin direction seen from above.
        firing_cycle_us:     time for one full firing sequence of all
                             channels [µs]; with the spin rate it fixes the
                             azimuth step (see azimuth_res_deg).
        beam_fired_us:       when each ring fires after its firing sequence
                             starts [µs], by ring (0 = lowest); empty where no
                             source was looked up.
        beam_azimuth_deg:    how far each ring points aside of the scanner's
                             heading [deg, counter-clockwise], by ring; goes
                             with beam_fired_us.

    Inverse-sensor-model fields (picked, not measured — see module docstring):
        p_hit, p_miss, k_sigma, p_map_prior.

    Measured:
        as_trained:          brightness on the training scanner's scale; None
                             where it was never measured.
    """

    name: str
    beams: int
    fov_up_deg: float
    fov_down_deg: float
    range_sigma_m: float
    beam_divergence_rad: float
    max_range_m: float
    sweep_duration_ms: float
    rotation_dir: Literal["cw", "ccw"]
    firing_cycle_us: float
    beam_fired_us: tuple[float, ...] = ()
    beam_azimuth_deg: tuple[float, ...] = ()
    p_hit: float = _P_HIT
    p_miss: float = _P_MISS
    k_sigma: float = 3.0
    p_map_prior: float = 0.75
    as_trained: Optional[AsTrained] = None

    def intensity_as_trained(
        self, intensity: np.ndarray, range_m: np.ndarray
    ) -> np.ndarray:
        """intensity on the scale the detector was trained on."""
        if self.name == TRAINING_SCANNER:
            return intensity
        if self.as_trained is None:
            raise ValueError(
                f"{self.name}: its brightness was never measured against the "
                f"training scanner's ({TRAINING_SCANNER}); the detector can't read it"
            )
        return self.as_trained(intensity, range_m)

    # --- Acquisition ---

    @property
    def sweep_rate_hz(self) -> float:
        return 1000.0 / self.sweep_duration_ms

    @property
    def sweep_duration_ns(self) -> float:
        return self.sweep_duration_ms * 1_000_000.0

    @property
    def azimuth_res_deg(self) -> float:
        """Horizontal step between firings: 360° × firing_cycle / rotation period.

        Velodyne quotes resolution as a range over spin rates because it is
        derived, not fixed — e.g. VLP-32C 55.296 µs at 20 Hz → 0.40°, VLS-128
        at 10 Hz → 0.20°.
        """
        return 360.0 * self.firing_cycle_us / (self.sweep_duration_ms * 1000.0)

    @property
    def azimuth_columns(self) -> int:
        """Range-image width at the scanner's native azimuth step."""
        return int(round(360.0 / self.azimuth_res_deg))

    # --- Log-odds increments ---

    @property
    def l_occ(self) -> float:
        """Log-odds added at an endpoint."""
        return logit(self.p_hit)

    @property
    def l_free(self) -> float:
        """Log-odds magnitude subtracted per through-ray (kernel subtracts it)."""
        return logit(1.0 - self.p_miss)

    @property
    def l_map_prior(self) -> float:
        return logit(self.p_map_prior)

    # --- Decision thresholds: static at p_hit, dynamic symmetric at 1-p_hit ---

    @property
    def p_static_threshold(self) -> float:
        return self.p_hit

    @property
    def p_dynamic_threshold(self) -> float:
        # NOT p_miss: p_miss (≈0.4) sits just below 0.5 and floods dynamic.
        return 1.0 - self.p_hit

    # --- Range credibility: beam footprint d·divergence crosses a voxel at d* ---

    def credibility_crossover_m(self, voxel_size_m: float) -> float:
        """Range beyond which pass-through evidence is down-weighted ∝ 1/d."""
        return voxel_size_m / self.beam_divergence_rad

    def range_weight(self, d: np.ndarray | float, voxel_size_m: float) -> np.ndarray:
        """min(1, d* / d)."""
        d_star = self.credibility_crossover_m(voxel_size_m)
        return np.minimum(
            1.0, d_star / np.maximum(np.asarray(d, dtype=np.float64), 1e-9)
        )

    # --- Carving geometry ---

    def grazing_cos_threshold(self, voxel_size_m: float) -> float:
        """|ray·n| below this → ray grazes an occupied voxel; skip the carve.

        A ray clears a surface centred in a voxel only if its normal-direction
        travel across the voxel exceeds the surface half-thickness:
        voxel·|ray·n| > 0.5·voxel + k_sigma·σ_range. Derived from voxel
        geometry, not a picked angle (0.5 ⇒ within 30° of grazing).
        """
        return min(0.95, 0.5 + self.k_sigma * self.range_sigma_m / voxel_size_m)

    def carve_margin_m(self, pose_sigma_m: float) -> float:
        """Stop carving k_sigma·√(σ_range² + σ_pose²) short of the endpoint."""
        return self.k_sigma * math.sqrt(self.range_sigma_m**2 + pose_sigma_m**2)


# fmt: off
# July 7 drive, seven chunks: this car's unit. Argoverse 2's VLP-32C reads the
# same road darker with distance where ours reads it brighter. The training scanner on nuScenes scene-0061.
_VLP32C_AS_TRAINED = AsTrained((
    (15.0, (0.0,  0.7,  1.9,  3.1,  4.1,  6.0,  7.7, 12.2, 13.9, 17.2, 27.2, 32.9, 40.5)),
    (19.5, (0.0,  0.0,  0.4,  1.2,  1.9,  3.3,  4.7,  5.7,  6.7,  8.0, 27.0, 33.6, 41.7)),
    (25.0, (0.0,  0.0,  0.7,  1.7,  2.6,  3.0,  3.3,  6.7,  7.5,  9.5, 16.6, 20.6, 25.7)),
    (32.0, (0.0,  0.2,  0.9,  2.1,  3.2,  4.1,  4.1,  6.0, 10.4, 13.6, 20.0, 24.8, 30.9)),
    (40.0, (0.0,  0.3,  1.1,  2.4,  3.7,  5.9,  8.0, 12.9, 14.9, 25.1, 32.7, 40.4, 50.1)),
    (49.0, (0.0,  0.4,  1.3,  2.6,  4.0,  6.3,  8.6, 15.2, 38.4, 48.0, 62.4, 76.8, 95.0)),
))
# fmt: on
# Measured the same way on the Nov 24 drive, its curve did not help the detector
# (docs/detection_3d_measurements.md), so this scanner's brightness is unchanged.
_VLS128_AS_TRAINED = AsTrained(())


# When each ring fires within a firing sequence and how far aside it points, for
# the scanners whose clouds are checked for it (lidar_preprocessing's Step A).
# Velodyne numbers lasers in firing order and a cloud's rings by elevation, so
# each table is the laser of every ring, lowest first. The VLP-32C's and VLS-128's
# lasers, angles and firing times are the public driver's (ros-drivers/velodyne:
# calibration/VeloView-VLP-32C.yaml and VLS128.yaml, buildTimings and
# setupAzimuthCache in rawdata.cpp).
# fmt: off
_VLP32C_LASERS = (
    0, 3, 4, 7, 8, 11, 12, 16, 15, 19, 20, 24, 23, 27, 28, 2, 31, 1, 6, 10, 5, 9, 14,
    18, 13, 17, 22, 21, 26, 25, 30, 29,
)
_VLP32C_AZIMUTH_DEG = (
    -1.4, 1.4, -1.4, 1.4, -1.4, 1.4, -4.2, -1.4, 1.4, 4.2, -4.2, -1.4, 1.4, 4.2, -4.2,
    -1.4, 1.4, 4.2, -4.2, -1.4, 1.4, 4.2, -4.2, -1.4, 1.4, 4.2, -1.4, 1.4, -1.4, 1.4,
    -1.4, 1.4,
)
_VLS128_LASERS = (
    36, 69, 54, 87, 0, 97, 18, 115, 44, 77, 62, 95, 8, 105, 26, 123, 100, 21, 118, 39,
    64, 49, 82, 3, 108, 29, 126, 47, 72, 57, 90, 11, 52, 85, 6, 103, 16, 113, 34, 67,
    60, 93, 14, 111, 24, 121, 42, 75, 116, 37, 70, 55, 80, 1, 98, 19, 124, 45, 78, 63,
    88, 9, 106, 27, 4, 101, 22, 119, 32, 65, 50, 83, 12, 109, 30, 127, 40, 73, 58, 91,
    68, 53, 86, 7, 96, 17, 114, 35, 76, 61, 94, 15, 104, 25, 122, 43, 20, 117, 38, 71,
    48, 81, 2, 99, 28, 125, 46, 79, 56, 89, 10, 107, 84, 5, 102, 23, 112, 33, 66, 51,
    92, 13, 110, 31, 120, 41, 74, 59,
)
# fmt: on
# The HDL-32E's are its manual's: the even lasers are the lower sixteen rings and
# none points aside. nuScenes' clouds of the car standing agree to 0.003 deg (the
# driver's buildTimings fires them in pairs, which those clouds contradict).
_HDL32E_LASERS = (*range(0, 32, 2), *range(1, 32, 2))


# One entry per physical scanner. Mixed rigs map lidar_id → profile in YAML.
_PROFILES: dict[str, SensorModel] = {
    # WATO rig centre scanner until 2026-11-24 (then the VLS-128 below).
    # Datasheet: 32 channels, +15°/-25°, ±3 cm,
    # ~3 mrad, 5-20 Hz. Spec range is 200 m but returns past ~120 m are too
    # sparse to carve with, so the usable guard is 120 m.
    "vlp32c": SensorModel(
        name="vlp32c",
        beams=32,
        fov_up_deg=15.0,
        fov_down_deg=-25.0,
        range_sigma_m=0.03,
        beam_divergence_rad=0.003,
        max_range_m=120.0,
        sweep_duration_ms=50.0,  # WATO runs the rig at ~20 Hz
        rotation_dir="cw",
        firing_cycle_us=55.296,  # VLP-32C manual: 32 channels in 55.296 µs
        # Two lasers at a time, 2.304 µs apart.
        beam_fired_us=tuple(la // 2 * 2.304 for la in _VLP32C_LASERS),
        beam_azimuth_deg=_VLP32C_AZIMUTH_DEG,
        as_trained=_VLP32C_AS_TRAINED,
    ),
    # WATO rig centre scanner from 2026-11-24 (wato_monorepo velodyne_lidar_config.yaml
    # `model: VLS128`, 600 rpm): Velodyne VLS-128 / Alpha Prime, datasheet
    # 63-9679 Rev-1: 128 channels, +15°/-25° with a 0.11° minimum, non-linear
    # vertical step (91 of the 128 channels lie within ±5°), ±3 cm typical, range
    # up to 245 m, 5-20 Hz, 0.1°-0.4° azimuth (0.2° at 10 Hz), 903 nm,
    # ~2.4 M points/s. Three values are not on that sheet:
    #   beam_divergence_rad: the sheet gives none; the VLP profiles' 3 mrad is
    #     kept (the same Velodyne 903 nm family), so Step B's range credibility
    #     is the one the rig had.
    #   max_range_m: the usable guard of the VLP-32C it replaces, not the 245 m
    #     spec. Every consumer ends well inside it (Patchwork++ 90 m, BEVFusion
    #     ±54 m, lifting); only 1.8 % of returns lie beyond 120 m, and the carve
    #     cost grows with the guard on a cloud four times as dense.
    #   firing_cycle_us: measured on pano_lidar_cc_20261124_124947_2, 103.81 ms
    #     between clouds / 1878 firings per cloud = 55.28 µs (the sheet's 0.2°
    #     at 10 Hz is 55.6 µs); 55.296 µs is the same to 0.03 %.
    # Measured too: 600 rpm exactly (3601 °/s, a 99.97 ms rotation) and spin
    # direction clockwise (azimuth falls along firing order). The driver
    # publishes each cloud as 1878 firings, 373° / 103.6 ms, slightly more than
    # a rotation, with real per-point `time` in [-0.103, 0] s about the header
    # stamp (`timestamp_first_packet: false`), so deskew uses those and never
    # the azimuth synthesis. docs/lidar_preprocessing_measurements.md.
    "vls128": SensorModel(
        name="vls128",
        beams=128,
        fov_up_deg=15.0,
        fov_down_deg=-25.0,
        range_sigma_m=0.03,
        beam_divergence_rad=0.003,
        max_range_m=120.0,
        sweep_duration_ms=100.0,  # 600 rpm, the rate the sheet characterizes
        rotation_dir="cw",
        firing_cycle_us=55.296,
        # Eight lasers at a time, 2.665 µs apart, with one pause after the 64th.
        beam_fired_us=tuple((la // 8 + la // 64) * 2.665 for la in _VLS128_LASERS),
        beam_azimuth_deg=(0.911, 2.732, 4.548, 6.354, -6.354, -4.548, -2.732, -0.911)
        * 16,
        as_trained=_VLS128_AS_TRAINED,
    ),
    # WATO rig corner scanners. Datasheet: 16 channels, ±15°, ±3 cm, ~3 mrad,
    # 100 m range.
    "vlp16": SensorModel(
        name="vlp16",
        beams=16,
        fov_up_deg=15.0,
        fov_down_deg=-15.0,
        range_sigma_m=0.03,
        beam_divergence_rad=0.003,
        max_range_m=100.0,
        sweep_duration_ms=50.0,
        rotation_dir="cw",
        firing_cycle_us=55.296,  # VLP-16 manual: 16 firings + recharge, 55.296 µs
    ),
    # nuScenes LIDAR_TOP. HDL-32E: 32 channels, +10.67°/-30.67°, ±2 cm,
    # ~2.8 mrad, 20 Hz, usable ~80 m.
    "hdl32e": SensorModel(
        name="hdl32e",
        beams=32,
        fov_up_deg=10.67,
        fov_down_deg=-30.67,
        range_sigma_m=0.02,
        beam_divergence_rad=0.0028,
        max_range_m=80.0,
        sweep_duration_ms=50.0,
        rotation_dir="cw",
        firing_cycle_us=46.08,  # HDL-32E manual: 32 lasers in 46.08 µs
        # One laser at a time, 1.152 µs apart.
        beam_fired_us=tuple(la * 1.152 for la in _HDL32E_LASERS),
        beam_azimuth_deg=(0.0,) * 32,
    ),
}


def available_profiles() -> list[str]:
    return sorted(_PROFILES)


def get_sensor_model(profile: str) -> SensorModel:
    try:
        return _PROFILES[profile]
    except KeyError:
        raise ValueError(
            f"unknown sensor_model profile {profile!r}; valid: {available_profiles()}"
        ) from None


class SensorModelParams(BaseModel):
    """Selects a datasheet scanner profile, optionally one per lidar_id.

    ``profile`` is the rig default; ``per_lidar`` overrides it for a mixed rig
    (WATO: VLP-32C centre, two VLP-16 corners), so per-sweep work uses each
    scanner's own geometry. The chunk-level decision constants are identical
    across profiles by construction (sensor_model.py).
    """

    model_config = ConfigDict(extra="forbid")

    profile: str = "vlp32c"
    per_lidar: dict[str, str] = Field(default_factory=dict)

    @field_validator("profile")
    @classmethod
    def _known_profile(cls, v: str) -> str:
        get_sensor_model(v)  # raises ValueError listing valid profiles
        return v

    @field_validator("per_lidar")
    @classmethod
    def _known_per_lidar(cls, v: dict[str, str]) -> dict[str, str]:
        for lidar_id, prof in v.items():
            try:
                get_sensor_model(prof)
            except ValueError as exc:
                raise ValueError(f"per_lidar[{lidar_id!r}]: {exc}") from None
        return v

    def build(self, lidar_id: Optional[str] = None) -> SensorModel:
        """The profile for ``lidar_id``, falling back to the rig default."""
        if lidar_id is not None and lidar_id in self.per_lidar:
            return get_sensor_model(self.per_lidar[lidar_id])
        return get_sensor_model(self.profile)


def estimate_pose_sigma_m(
    translations_m: np.ndarray, *, floor_m: Optional[float] = 0.0
) -> float:
    """Estimate inter-sample SLAM pose noise [m] from a translation trajectory.

    Ego motion is smooth, so the discrete second difference p[i-1]-2p[i]+p[i+1]
    cancels constant velocity and leaves curvature + noise (each component
    ~N(0, 6σ²) for per-axis noise σ). Robust estimate from the pooled
    components: σ ≈ 1.4826·median(|·|)/√6. Returns max(σ, floor_m).
    """
    floor = float(floor_m or 0.0)
    t = np.asarray(translations_m, dtype=np.float64)
    if t.ndim != 2 or t.shape[1] != 3 or t.shape[0] < 3:
        return floor
    comp = (t[:-2] - 2.0 * t[1:-1] + t[2:]).reshape(-1)
    sigma = 1.4826 * float(np.median(np.abs(comp))) / math.sqrt(6.0)
    return float(max(sigma, floor))
