# lidar_preprocessing

Turns ingest's raw sensor-frame sweeps into deskewed world-frame sweeps, a
per-point static/dynamic split, a ground height grid, bag-level static and
ground maps, and recall-oriented motion proposals.

## Running

```bash
./watod run lidar_preprocessing --bag <bag>                 # Steps A–C per chunk, then D, E, F
./watod run lidar_preprocessing --bag <bag> --chunk 0000    # one chunk: no reduce/IWU; F uses any existing global_iwu.npz
./watod run lidar_preprocessing --bag <bag> --force         # redo completed chunks
./watod run lidar_preprocessing --bag <bag> --no-proposals  # skip E and F
./watod run lidar_preprocessing --bag <bag> --two-pass      # add the global-map prior (Step D)
./watod run lidar_preprocessing --bag <wato_bag> \
    --config /ws/src/lidar_preprocessing/config/lidar_preprocessing.wato.yaml
./watod run lidar_preprocessing laser-path --bag <wato_bag> \
    --config <the same>                                     # the car's path as the laser agrees on it; before `run` where the config asks for it
./watod test lidar_preprocessing
```

`--bag` takes a bag_id or a bag path. For multi-machine runs, pass
`--no-auto-reduce` and run the bag-level steps once every chunk is done:
`python -m wato_lidar_preprocessing reduce | iwu | proposals --bag <bag>`.

WATO bags must be ingested with `ingest.wato.yaml` / `ingest.wato_6cam.yaml` /
`ingest.wato_no_lidar_nw.yaml` (only `/lidar_cc/velodyne_points`), then
processed with `lidar_preprocessing.wato.yaml`. Historical measurements using
corner scanners describe the older multi-LiDAR setup.

## Steps

```
A  deskew/            per-point motion compensation → world-frame sweep (+ Patchwork++ ground mask)
B  classify/          Amanatides-Woo log-odds static/dynamic split, then a point-level dynamic filter
C  ground/            per-sweep ground masks → chunk height grid
D  reduce/            bag-level global static map + ground grid
E  iwu/               bag-level UniLiPs IWU: evict floaters from the global map
F  motion_proposals/  per-point source bits + HDBSCAN clusters with motion features
```

A chunk counts as done when its summary exists, so a run after a Step B change
needs `--force`. `run`'s bag-level steps skip when their output is newer than
everything it read: D when both global maps are newer than every chunk's
`static_map.npz` / `ground.npz`, E when `global_iwu.npz` is newer than the
global static map and every chunk's `lidar_proc_index.parquet`, F per chunk
(below); `--force` re-runs them. The `reduce` and `iwu` subcommands always
run. A finished chunk made with other settings or ingest outputs stops the run
("Reusing outputs" in the root README); Steps D-F's settings are recorded apart
from A-C's, and their message names the `reduce`, `iwu` and `proposals`
commands. A chunk that fails, in either pass or in Step F, doesn't stop the
others, and the run then exits non-zero naming it.

### Two dynamic artifacts — which one to read

| Artifact | Semantics | Use it for |
|---|---|---|
| `lidar_proc/*_dynamic_mask.npy`, `dynamic_map.npz` | **Precision.** Step B's verdict after its filter. `~mask` is trusted static. | Excluding movers: depth anchors (perception_2d), static maps. |
| `lidar_proc/*_motion_proposals.npz`, `motion_clusters.parquet` | **Recall.** Every point *any* heuristic calls a mover, plus per-cluster soft features. False positives expected. | Proposing objects: proposal_generation, tracking seeds. Threshold the features downstream. |

Never widen one into the other: a false positive in `dynamic_mask` costs a
depth anchor; a false negative in `motion_proposals` loses an object for good.
Consumers read the world sweep and mask through
`wato_common.artifacts.lidar_sweeps` (which checks they align) and the
proposals through `wato_common.artifacts.motion_proposals`.

### A — Deskew

Before anything else, non-finite returns and, with `remove_close_m` > 0, the
returns inside the square |x| < r, |y| < r of the sensor frame are dropped
together, so every per-sweep file indexes the same points. That square is the
nuScenes devkit's `remove_close`: the vehicle's roof, mount and body, never
another object, yet non-ground (Patchwork++ ignores returns inside its
`min_range`, 1 m on the 32-ring rigs). The
nuScenes profile uses 1.0 m (~8k of ~34.7k LIDAR_TOP returns per sweep); the
WATO profile keeps them for now (~90–100 roof-rack returns per `lidar_cc`
sweep). Changing it changes every world sweep: rerun from this stage.

Before that, every return is put in the direction it was fired in
(`deskew/_beam_directions.py`). The public Velodyne driver records some in
another ([issue 569](https://github.com/ros-drivers/velodyne/issues/569),
[issue 230](https://github.com/ros-drivers/velodyne/issues/230),
[pull request 588](https://github.com/ros-drivers/velodyne/pull/588)): on the
VLS-128 every third firing gets the direction of the one before it, 0.2° off; on
the VLP-32C a whole firing gets the direction it started in, up to 0.25° off.
There is no setting. Each cloud is checked for both, so one from a repaired driver
stays as it is, and so do nuScenes' clouds, byte for byte:

- a third firing counts as misdirected when it repeats the one before it and the
  next lies two steps on, in most packets of the cloud;
- the rings of a firing are compared with where their lasers point
  (`beam_azimuth_deg`) and when they fire (`beam_fired_us`, both in
  `wato_common/sensor_model.py`): either only the first explains their
  directions, and the turn is missing, or both do.

The cloud keeps its mean direction, because the LiDAR's mounting and the camera
angles were measured on clouds with the error in them. ingest's raw files stay as
recorded. A cloud that isn't firings × rings can't be checked and stays as it is,
with one warning per chunk and LiDAR. Finished outputs aren't remade by themselves
(`wato_common.made_from` doesn't compare code): rerun from this stage with
`--force`. Measured: `docs/lidar_preprocessing_measurements.md`, "The direction
each return was fired in".

Each point is placed in the world at its own time: the ego pose is interpolated
(`wato_common.pose_lookup`) at every per-point timestamp, composed with
`ego_T_lidar`. Coordinates are float64. Patchwork++ runs per sweep in sensor
frame first and its mask rides along as `ground_mask`. A sweep whose own time
has no trusted pose (`PoseLookup.at`: outside the pose span, or in a gap or
jump ingest marked) is skipped, as is a LiDAR whose extrinsic is missing; both
get no world file.

Per-point times come from, in order:

1. the sweep's own time field, if any value is non-zero (`point_time_unit`
   converts it);
2. otherwise, with `synthesize_per_point_times: true`, the point's azimuth over
   the profile's rotation period, followed along the firing order: a sweep may
   cover more than a turn (363° on the WATO VLP-32C), so the azimuth alone would
   date its last returns a rotation early. `header_stamp_at` places the stamp:
   `sweep_start` counts forward, `sweep_end` counts back one rotation (WATO,
   whose Velodyne `time` fields are all zero; nuScenes);
3. otherwise the sweep fails (`deskew_failed`), unless
   `allow_uncompensated_motion: true` puts every point at the header pose.

`lidar_proc_index.deskewed` is False only in case 3.

`points_at_stamp: true` (nuScenes) says the recording's points were already
moved to where they are seen from at the stamp. They are then placed by the
stamp's pose; their own times still say where the sensor was (`origin`). Times
and placement are `wato_common.sweep_times.SweepClock`'s.

### B — Static/dynamic

Each sweep's rays are traced through a voxel grid (Numba Amanatides-Woo):
`-l_free` along the ray, `+l_occ` at the endpoint. Carving stops a sensor-derived
margin short of the endpoint, is down-weighted ∝ 1/d past the beam-footprint
crossover, and skips two kinds of voxel:

- occupied voxels the ray only grazes;
- voxels within one voxel of a non-ground return from the same frame, any
  scanner. A voxel holding part of a pole, foliage or an edge is also partly
  free, and a ray through the free part says nothing about the surface.

Rays past `max_range_m` skip the carve but still count their hit. Ground rays
carve but add no hit. Every constant comes from the sensor profile
(`wato_common/sensor_model.py`). Log-odds sum unclamped, so the verdict is the chunk's total
evidence whatever the sweep order. The traversal runs on every CPU, shared
among the worker processes (`--workers`): each thread owns the voxels whose
key hashes to it and walks every ray, so a voxel's updates keep the
single-threaded order and the grid is that kernel's bit for bit
(`ray_traversal/_sharded_kernel.py`; a test compares them). Then, for voxels with ≥ `min_observations`
traversals and at least one hit:

```
static   p_occ >= p_static (= p_hit)
dynamic  p_occ <  p_dynamic (= 1 - p_hit)
```

A point is a dynamic candidate iff its voxel is dynamic, it isn't ground, and it
lies beyond `dynamic_min_range_m` of the sensor. Never-observed, free-only,
under-evidenced and ambiguous voxels are neither.

`dynamic_filter` then cleans the candidates in memory, before anything is
written, and a point must pass both tests:

- **cluster:** within its frame, the point's connected cluster on a
  `cluster_voxel_m` grid has ≥ `min_cluster_pts` points. Isolated returns are
  mixed pixels and foliage speckle.
- **persistence:** its `persistence_voxel_m` voxel holds candidates for fewer
  sweeps than `persistence_max_s` covers at the chunk's sweep rate, every
  scanner counted. Structure dwells; movers pass through.

The filter touches `dynamic_mask` and `dynamic_map` only. The voxel-key sets in
`static_map.npz` keep the raw verdict, so Step F's `AW_DYNAMIC` still seeds on
every point the filter drops. Tuning is in the
[measurements](../../docs/lidar_preprocessing_measurements.md).

### C — Ground

Unions the per-sweep Patchwork++ masks, keeping only ground within
Patchwork++'s first zone of its sweep's sensor (`(7 min_range + max_range) /
8`: 12.1 m at the 32-ring rigs' ranges, 12.4 m on the VLS-128's), drops ground points in voxels Step B called
dynamic (low-riding movers), keeps only returns on the road surface, and
rasterises a median-Z height grid with nearest-filled holes and
finite-difference normals. The road is the connected surface each sweep sees most of: cells
start from their lowest return, neighbours connect where they differ by no more
than a kerb (0.15 m), and so do the returns within a cell, from the lowest up.
Patchwork++ passes a car's bonnet and roof as level ground, and without this
the grid held them. Masks and boxes don't exist yet at this step, so nothing
here asks what an object is. A raised bed or bank behind a higher edge is
dropped with the roofs. Past its first zone
Patchwork++ runs no height or vertical-plane check: one ring's line along a
truck's side or a wall passes as level ground, and under a parked vehicle,
where no sweep sees the road, those returns were the cell's only ground. The
grid is the road under every object (box bottoms, Step F's height floor), so
cells only seen from further away are filled from the nearest near cell
([measurements](../../docs/lidar_preprocessing_measurements.md), "Ground
grid"; GroundGrid, RA-L 2024, keeps far terrain but is worse under objects:
"GroundGrid against Patchwork++"). The per-sweep `ground_mask` is unchanged. With no ground masks
(Patchwork++ unavailable) it writes a sentinel (`ground_status:
skipped_no_ground_mask`).

### D — Reduce

Merges every chunk's static map into `global_static_map.npz` (one point per
`global_map_voxel_size_m` voxel) and every chunk's ground into
`global_ground.npz`, skipping unfinished chunks. `--two-pass` then
re-classifies every chunk with the global map as a one-time log-odds prior —
roughly 2× classify time, for better recall on sparsely seen far structure. It
is not IWU.

### E — IWU

Every global-map point gets a static probability P, reinforced when a sweep
returns on it and decayed only when a sweep sees *through* it (UniLiPs Eqs. 3–4,
α = 0.7). Points ending below 0.5 with ≥ `min_observations` updates are evicted
as floaters: parked-then-moved cars, pedestrians that stood still for a chunk.
Sweeps are sampled at `iwu.update_rate_hz` per lidar. The deviations from the
paper are documented in `iwu/_core.py`.

### F — Motion proposals

Chen et al.'s offline MOS recipe (coarse candidates → HDBSCAN → Kalman /
Hungarian tracking → "moved further than its own size"), except that nothing is
dropped: every cluster keeps a row with soft features. Each point records which
heuristics fired:

| bit | name | role | fires when |
|---|---|---|---|
| 0 | `AW_DYNAMIC` | seed | voxel Step B called dynamic, before its filter |
| 1 | `AW_AMBIGUOUS` | attach | voxel in Step B's ambiguous band |
| 2 | `IWU_EVICTED` | seed | near an IWU-evicted map point |
| 4 | `SEG_DYNAMIC` | seed | the run's `dynamic_mask.npy` |
| 5 | `BOX_FILL` | — | inside the box of a moving cluster |
| 6 | `UNMAPPED` | attach | no IWU-refined (or chunk) static-map point nearby |

Bit 3 is unused; the positions are the on-disk encoding. Seed bits start
clusters; attach bits only join one. A missing source leaves its bit clear. Ground, near-ego points and points below
`min_height_above_ground_m` are never flagged; BOX_FILL restores wheels and feet
on clusters with `motion_score > 1`, `track_life ≥ 3`,
`frac_persistent < 0.5` and a track that isn't wall-shaped (median length ≤ 4 ×
median width). A member is persistent when its voxel holds members across
`persistence_max_s` (1 s) of sweeps at the chunk's sweep rate, as the dynamic
filter counts. Clusters are per `frame_sync` frame, tracked with
`wato_common.tracking`. Feature meanings: `schemas.MotionClusterRow`. A chunk
re-runs when `motion_clusters.parquet` is older than any input, or with
`--force`.

## The path the laser agrees on

`laser-path` makes one path for the whole recording and runs before Step A, needing
ingest only. Every recording of our car gets it (`laser_path: true` in the WATO
profiles); `watod pipeline` runs it between ingest and the sweeps. Every later stage
then reads `poses_laser.parquet` in place of ingest's `poses.parquet`, which stays as
it was recorded. One function says which of the two it is:
`wato_common.pose_lookup.car_path`.

A recorded path is right over long stretches but can be off by decimetres within
a few seconds; sweeps laid on each other are exact over seconds and drift over
minutes. So every sweep is laid on the one before it and on those 0.1, 0.4 and
2 s before it, and one graph over the whole recording takes the ways between
sweeps from these pairs and the place from the recorded path. The tie to that is
loose: it may be off by 1 m and 1°, with a new error every 2 s whatever the
scanner's rate. A tighter one pulls its slow tilts back in.

- **A pair.** GICP (Segal et al.): one point per 25 cm, each standing for the small
  surface its 12 nearest make, 4,000 of one sweep laid on all of the other. Bushes
  and trunks hold the car as walls do.
- **Nothing knows yet what moves.** Cauchy's weights take the force out of points
  that don't fit the rest of a pair, and out of a pair the others contradict.
- **One world.** Chunks share sweeps and the graph, so their paths agree. A
  stretch ingest doesn't trust isn't bridged.
- Points are placed by Step A's own code, so its times and directions count here.
- **The recorded motion within a sweep isn't trusted.** On Nov 24 the recorded heading
  falls up to 1° behind once a second, for 60 to 100 ms, and then catches up. That
  bends the sweep, and everything laid on it lands wrong. So neighbouring sweeps give
  a first path, each sweep is straightened by it, and that is repeated, four times at
  most, before all pairs are measured. A pose stands at the middle of its sweep.
- **Two ways to straighten a sweep**: even motion between the new poses, or the
  recorded motion led through them. Even motion is wrong on a bump, the recorded one
  where the heading lags, so the one that fits the sweep before it better is taken.
  Where the recorded path has less than two poses within a sweep (July 7: one) it says
  nothing about the motion there, and even motion is used.
- **Not the raw gyro.** Measured on Nov 24: as good as the choice where the heading
  lags, worse than both on a bump.
- One scanner gives the path: `frame_sync.canonical_lidar`, or the only one.

**What each pose had to go by** is in `poses_laser.parquet`, in counts:

| Column | Meaning |
|---|---|
| `pairs_holding` | pairs of sweeps that hold this pose |
| `pairs_without_fit` | pairs left out: too little of one sweep meets the other |
| `pairs_turned_down` | pairs that count less than half, as the others contradict them |
| `only_recorded` | no pair holds it: here the recorded path decides alone |

A pose between two sweeps has the counts of the nearer one; one before the first,
after the last or in a gap has none. The run's last line says how many poses hang only
on the recorded path, and `laser_path.json` has the totals.

**No error in centimetres is given.** A pair's own claim of how well it is known was
tested and missed its mark: on July 7 only 82 to 94 % of the pairs held back from
the graph were within three times what they claimed, where 90 % had to be in each
direction, and on nuScenes 1077 88 %. So the claim only weighs the pairs against
each other and is never written out.

**Known limit.** In the first 8 s of July 7's chunk 0003, and in two other places, a
sweep laid on one 3 s (about 50 m) before it came out 0.6 to 1.8 m off and claimed
1.5 cm. The graph has no pair longer than 2 s for this reason.

**Known limit.** The choice can still take the bent motion: one sweep of Nov 24's 0002
stands 4 cm aside for it.

**Known limit.** On July 7 single sweeps still step aside by a few centimetres and back:
13 times over three clips the speed would have to change by more than 1 g, at worst by
23 m/s², and the accelerometer feels none of it. Why isn't known.

How near the path comes: over 2 s on July 7, within 1.3 cm in half the pairs and
3.9 cm in 90 % on chunk 0003, 1.2 and 2.7 cm on 0004. More in
[docs/lidar_preprocessing_measurements.md](../../docs/lidar_preprocessing_measurements.md),
"The path the laser agrees on".

**nuScenes keeps its recorded path** (`laser_path: false`). Its labels are written in
it, and on scene 1077 there is nothing to say which of the two paths is right.

**Nothing falls back quietly.** Lidar preprocessing stops when its config asks for the
laser's path and it isn't there, is half written or was made from other inputs, and
when it is there and the config keeps the recorded one. A new path is a new world:

- A recording already processed on the recorded path isn't moved: `laser-path` refuses
  without `--force` (`watod pipeline --force lidar_preprocessing` passes it and remakes
  all that follows). Its later stages still run as they are, with `--from`.
- One with labels is refused always. Ingest it into a new `--bag-id`, run
  `laser-path` there and carry the labels over in a copy
  (`src/ingest/README.md`, "Converting labels to another ingest's poses").

**Cost** of one clip (about 34 s with its overlaps) on one core, processor time:

| | time | memory |
|---|---:|---:|
| VLS-128, 10 Hz | 233 s | up to 950 MB |
| VLP-32C, 20 Hz | 245 s | 580 MB |
| HDL-32E, 20 Hz (nuScenes, 20 s) | 118 s | 350 MB |

`--workers` measures chunks side by side, each with that memory; the pipeline takes 4.

## Inputs

From ingest: `chunks/index.parquet`, and per chunk `lidar_sweeps.parquet` + raw
sweeps, the car's path (`poses.parquet`, or `laser-path`'s), plus `calibration.json` (not `frame_index.parquet`:
it pairs sweeps with cameras, which no step here needs). `sweep_id` must be chunk-unique across LiDARs; chunks
ingested before that restart it per LiDAR and must be re-ingested.

## Outputs

Per chunk, under `raw/<bag_id>/chunks/<chunk_id>/`:

| Artifact | Contents |
|---|---|
| `lidar_proc/<sweep_id:06d>_world.npz` | Deskewed sweep: float64 xyz, mid-sweep `origin`, `ground_mask`, intensity, ring |
| `lidar_proc/<sweep_id:06d>_dynamic_mask.npy` | bool, aligned to the world sweep |
| `lidar_proc/<sweep_id:06d>_motion_proposals.npz` | Step F `source_bits` + `cluster_id` |
| `lidar_proc_index.parquet` | One `ProcessedSweepMeta` per sweep (`valid=False` rows for failures) |
| `lidar_proc_summary.parquet` | One `ChunkSummaryRow`: counts, filter drops, Step F stats |
| `static_map.npz` | Static cloud + static / dynamic / ambiguous voxel-key sets |
| `dynamic_map.npz` | Dynamic cloud + per-point `sweep_id` |
| `ground.npz` | `height_grid`, `normal_grid`, `grid_origin`, `cell_size`, `ground_xyz` |
| `motion_clusters.parquet` | One `MotionClusterRow` per cluster (written last) |
| `voxel_occupancy.npz`, `voxel_diag.npz`, `voxel_occupancy_frame_NNNN.npz` | Optional exports (`save_*` flags); no downstream consumer yet |
| `poses_laser.parquet` | `laser-path`: the path the laser agrees on, a pose at the middle of each sweep and `poses.parquet`'s samples between them, and how many pairs hold each |
| `manifest_laser_path.json` | `laser-path`: provenance, settings and inputs, those of every chunk, as the path is one |
| `manifest_lidar_preprocessing.json` | Provenance, hashed inputs, outputs |

Per bag, under `raw/<bag_id>/`: `global_static_map.npz`, `global_ground.npz`,
`global_iwu.npz` (P, update counts, `evicted`); `laser_path.json` (`laser-path`:
pairs and poses counted over the recording, and how far the path was moved).

Schemas: `wato_common.schemas` for the tables, `wato_common.artifacts` for the
cross-component files, `wato_lidar_preprocessing.io` for the rest.

## Configuration

`config/lidar_preprocessing.yaml` (nuScenes, default) and
`config/lidar_preprocessing.wato.yaml` (WATO rig: `vlp32c` centre and `vlp16`
corners via `sensor_model.per_lidar`, `frame_sync.canonical_lidar: lidar_cc`,
`header_stamp_at: sweep_end`) and `config/lidar_preprocessing.wato_vls128.yaml`
(the same with `vls128` as `lidar_cc` and the Patchwork authors' 128-beam
Patchwork++ values: recordings from 2026-11-24 on; a test fails on any other
difference). Every field is documented in
[`config.py`](src/wato_lidar_preprocessing/config.py).

**The config states no physics.** Beam count, FoV, spin rate and direction,
range accuracy, divergence, usable range, intensity scale and every log-odds
constant come from the scanner profile in `wato_common/sensor_model.py` (`vlp32c`, `vlp16`,
`hdl32e`, `vls128`), which also records why its few hand-picked probabilities have the
values they do. The YAML picks scanners and the genuinely free choices: voxel
size, evidence count, which steps run, the dynamic filter, and the rig's
Patchwork++ parameters. The 32-ring profiles use the car's
(`wato_monorepo` `perception/patchwork` `params.yaml`); their
`uprightness_thr` 0.101 lets walls and building faces past 12 m through as
ground. Durations are stated in seconds and turned into sweep counts at the
chunk's measured sweep rate.

`WATO_LIDAR_CACHE_BYTES` (default 4 GB) caps classify's in-memory sweep cache;
a larger chunk is read from disk twice instead.

## Visualization

```bash
./watod run lidar_preprocessing viz --bag <bag> --chunk 0000 --open    # standalone HTML/WebGL
```

`--sweep N` shows one sweep, `--layer proposals` shows Step F (grey = attach,
yellow = seed, magenta = IWU_EVICTED, orange = BOX_FILL, red = moving cluster).
`--backend web` serves larger buffers; `--export ply` writes classifier fields
for CloudCompare. `--backend open3d|plotly|matplotlib` with `--layer
dynamic|static|ground|global` covers the views HTML doesn't (native backends
need a display).

## Dependencies

- **Numba** runs the ray-traversal kernel; classify fails at import without it
  (no slow fallback).
- **Patchwork++** (`pypatchworkpp`, built in the image). With
  `require_patchwork: true` (default), deskew raises without it.
- **scikit-learn** for Step F's HDBSCAN.

Everything is locked in `docker/requirements/lidar_preprocessing.txt`. The image
is CPU only. Tests need numba and pypatchworkpp, so run them in the container.

## Known limitations

- **VLS-128: only the sensor is measured.** Its profile, the driver's timing and
  deskew (real per-point `time`, used as it is) are checked against a
  recording ([measurements](../../docs/lidar_preprocessing_measurements.md),
  "VLS-128"). Patchwork++ takes the Patchwork authors' 128-beam values,
  measured only by proxies ("VLS-128 ground": no ground truth). Step B's voxel
  size and dynamic filter, IWU and Step F run with the VLP-32C rig's values,
  unmeasured on 128 rings. A cloud
  has 9× a VLP-32C cloud's finite points at half the rate, about 4.5× the
  points per second, so expect the per-point steps and their artifacts to grow
  with it (not timed).
- **VLP-32C seam points**: ~0.5 % of `lidar_cc` points are timed one rotation
  late ([measurements](../../docs/lidar_preprocessing_measurements.md)).
- **One mid-sweep origin per sweep.** Ray traversal and IWU treat a sweep as cast
  from one point; IWU widens its window for that travel and can't judge points
  within ≈ 9 m. Exporting per-point origins from deskew would fix both.
- **IWU's consensus term C(m) is 0** until semantic_lifting provides labels.
- **The coherence gate** is tuned against its own greedy linker, not
  `wato_common.tracking`.
- **perception_2d depth anchors use `~dynamic_mask`**, which also admits
  ambiguous, under-evidenced and near-ego points, and points the dynamic filter
  dropped. Static-voxel membership would be stricter.
- **Small movers' Step F tracks fragment.** Their points stay in clusters, but a
  pedestrian's motion_score can fall below 1
  ([measurements](../../docs/lidar_preprocessing_measurements.md)).
- **A car parked for most of a chunk reads static there**, even if it then
  leaves: the verdict is the chunk's total evidence. IWU evicts it at bag level.
- **Voxel keys** cover [0, 2²⁰) voxels per axis from the chunk origin (157 km at
  0.15 m) and raise beyond it.
