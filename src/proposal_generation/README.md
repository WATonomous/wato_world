# proposal_generation

3D box proposals from what upstream already produces: lidar_preprocessing's
Step F moving-object clusters, semantic_lifting's labelled instances and,
when `fusion_detector.enabled`, detection_3d's BEVFusion boxes; one box per
source and one fused box per object, per frame. CPU only. A LiDAR-only
detector is a later source; SLF (fitting shapes to camera masks) runs per
track in label_refinement.
Measurements behind the defaults: `docs/proposal_generation_measurements.md`.

## How a proposal is made

Per frame — lidar_preprocessing's frame_sync tick: one `lidar_cc` sweep on
the current WATO profile (historical multi-LiDAR inputs can contain matched
corner sweeps):

- **`lidar_mos`**: each Step F cluster passing the gates (`motion_score > 1`,
  `n_sources ≥ 2`, `frac_persistent < 0.5`; `docs/lidar_preprocessing_measurements.md`)
  is one box: Step F's, with its bottom lowered to the ground grid (it stopped
  at Step F's 0.25 m height floor). Shape gates judge the cluster by its Step F
  track's median box (`track_hint_id`): a track longer than 4 × its width is a
  wall strip and is dropped; a track under 0.35 m² or 0.5 m³ keeps a box only
  on frames where a lifted label classes it (a pedestrian is that small). It
  takes a class when ≥ 30% of its points carry camera seed evidence retained
  by surviving 3D lifted owners, by a confidence-weighted vote; otherwise
  `cls` is None. A classed box too big for its class (**size gate**, below) is
  dropped: the cluster holds more than the object. A kept pedestrian or bicycle
  box is extended to its class mean, as a lifted one is (below). Rejected hypotheses and
  cluster-acquired points do not cast class votes. Its Step F features are
  kept as evidence (`motion_score`, `n_sources`, `frac_persistent`,
  `track_life`).
- **`lifted`**: `lifted.support_method` chooses the support algorithm. The
  default `largest_group` keeps the largest radius-connected group of each
  independent candidate's points (2 m, with optional class overrides).
  Set **`scan_clusters`** to use each instance as a seed for SAL-style scan
  refinement. Build six DBSCAN partitions of the full non-ground frame,
  including stationary/unlabelled returns, and choose the cluster with the
  highest point-set IoU for each original seed. Replace support only at IoU
  **> 0.5**; otherwise keep the original seed, including its disconnected and
  noise points. Replacement can add missed returns and remove contamination;
  it is neither a union nor a largest-component fallback. Matching is
  independent per instance, including competing claims to the same return,
  so refined support may overlap. Points above
  the class height cap (cars: 3 m over ground) are then removed from box
  support, and a pedestrian's or bicycle's support is cut by OpenBox's
  per-frame cleanup of its deformable classes (`deformable`,
  `deformable.py`, its release values): the largest HDBSCAN cluster (from
  10 points; `min_cluster_size` 3, `min_samples` 1,
  `cluster_selection_epsilon` 0.5 m), then open3d's statistical outlier
  removal (half the points as neighbours, 2 σ). A narrow mask's bleed onto
  whatever is behind it is a large share of its support. Such a box, once
  gated, is extended to at least its class mean (`size_gate.class_size_m`)
  on the ground grid, as OpenBox's (`refine_z_deform`), and at least the mean
  height: the cleaned support is the visible part of a person. OpenBox stops at
  the mean; here the box reaches its own highest return, since a rider sits up
  to half a metre over a bicycle's mean. Where no ground was seen under it, the
  box is the mean's height around those returns, as near the grid's copied
  height as that allows. Candidates are visited by descending support size (ties use
  ascending instance ID). A candidate is suppressed at point-set IoM strictly
  above `max_support_iom` (0.5) with an accepted owner; otherwise contested
  points go to the earlier owner. With ≥ 5 remaining points it is boxed
  (`fit_bev_box`, bottom to ground; the **box fit** below) and checked: first the **size gate**
  (OpenBox's too-large gate, `size_gate`): a fit longer, wider or taller than
  1.5 × its class's nuScenes mean is not that object (a support bled onto
  the wall or car row behind; 10–40 m "cars" and "trucks" on the VLS-128),
  then against accepted owners.
  A fragment: ≥ 80% of its points within 0.3 m of the
  points of a box with ≥ 5× as many, any class (a small mask beside a big one
  claims a few of the big object's edge returns, which box as a thin column
  beside it). A nested box: ≥ 30% of its footprint inside a same-class box
  with more points (a car hidden behind another, boxed on its occluder's edge
  returns). Only accepted boxes suppress later candidates; a rejected box
  consumes no points. Boxes are fit to their final exclusive support.
  SAL evidence: `lift_confidence`, the ORIGINAL seed's mean confidence,
  and `lift_seed_point_count`, its labelled returns retained in the final
  support. The total `lidar_point_count` includes geometric additions. Added
  points receive no new camera votes or semantic labels.
  The radius method averages its own candidate's confidence over final support.
  **LiDAR verification** (`lifted.verification.enabled`, on by default):
  does a distinct LiDAR segment back the instance in this frame? A mask says
  which rays an object covers; its visible returns are the object only if
  the LiDAR hit it — behind a hedge, too far or between beams, they are the
  hedge in front or the tree line behind. Against the frame's DBSCAN bank
  (the `refinement` radii and `min_samples`, built whatever
  `support_method` is, shared with `scan_clusters`), at each scale the
  cluster with the best IoU against the instance's seed (its candidate
  claims) must match it at IoU > 0.5 (SAL A.1) and lie ≥ 0.8 inside the
  instance's 2D box frustum from lifting (FGR's θ_seg: a segment reaching
  beyond it belongs to another object); any scale passing verifies it.
  That is half the question: a strip of hedge under a parked car's windows is
  a distinct segment inside the car's mask. The other half (`sight.py`,
  `min_mask_iou`) is whether the mask shows the thing the returns are on,
  asked in the image that shows most of it. A 3D box is a mask's when its
  rectangle in the image matches the mask's at IoU > 0.5 (Find n' Propagate's
  score, PASCAL VOC's threshold). The detector decides when it has such a box,
  whatever it scored: the returns are the object's if that box holds them
  (`fusion`'s shared-points rule), and another thing's if it lies elsewhere on
  the same rays. With no such box, the box on the returns must be the mask's.
  The verdicts are `lidar_verified` (the segment) and `mask_agrees` (the image)
  on its lifted rows; geometry is unchanged. Tracking's confirmation counts a
  frame only when both hold, but a confirmed track's geometry comes from every
  `lidar_verified` frame: a real car's box on few returns often misses its
  mask's rectangle, and dropping those frames cost IoU 0.7 and turned headings
  around (docs/proposal_generation_measurements.md, "What the mask shows").
  It is evidence for tracking's confirmation, not a filter: a real object
  fails it in about a third of frames (docs/research/lidar_verified_lifting.md).
  Testing one scan lets a seed on an occluder verify itself: a mask's
  visible returns on the hedge in front of a parked car match a piece of
  that hedge inside the frustum, because DBSCAN splits a hedge seen by one
  sparse scan into clumps. `verification.aggregate_frames: n` (CPD's
  multi-frame clustering, CVPR 2024 Sec. 3.1, n = 5 there; 5 in the WATO
  profile, 0 in the nuScenes one) builds the bank on the frame's non-ground
  rows followed by the static returns of the n frames before and after it:
  their non-ground returns outside Step B's `dynamic_mask`
  (`frame_points.StaticNeighbours`; lidar_preprocessing's rule for excluding
  movers), voxel-sampled first to one return per 0.1 m cube
  (`aggregate_voxel_m`: CPD's code samples its pooled cloud this way before
  DBSCAN; the frame's rows stay whole). The sampling keeps the bank the same density
  on a 128-beam LiDAR as on a 32-beam one: 11 VLS-128 scans pooled whole are
  ~1.6M returns. Clusters are then judged on the frame's own rows
  (`scan_refinement.build_pooled_bank`): the other scans only decide which
  of the frame's returns belong together, since a seed and a frustum name
  only the frame's returns. The hedge's clumps join up across scans and
  reach past the car's frustum; a far car too sparse for `min_samples` in
  one scan gets its segment. Geometry is unchanged. With `scan_clusters`,
  SAL refines on a one-scan bank of its own beside it (SAL's Algorithm 1
  clusters the scan); `verified_clusters` boxes the verifying cluster's rows
  in the frame. Measured with n = 5:
  nuScenes 0061 false tracks 14 → 9 (true 47 → 45), 1100 6 → 7; on WATO the
  hedge and sign-base cases go and the real lot cars stay; a mask on a
  wrong distinct object (a sign as a car) still passes
  (docs/research/lidar_verified_lifting.md, "Parking lots").
  `support_method: verified_clusters` (opt-in) boxes a verified instance
  on the cluster that verified it (the best-IoU passing scale): better
  boxes on nuScenes 0061, but a sparse object that DBSCAN splits is boxed
  on its largest piece, so it is not the default
  (`docs/proposal_generation_measurements.md`, "Boxing the verified
  segment"). The one-scan bank costs
  ~0.05–0.5 s per WATO frame (about 3.5 min per WATO chunk); pooled over
  5 frames each way, 0.5–1.4 s a WATO frame on 32 threads (May 30 chunks:
  6–8 min each and ~2 GB, against 2.4–3.6 h for the SciPy bank) and ~5 GB
  on nuScenes. `--workers` runs chunks in parallel.
- **`fusion_detector`** (`fusion_detector.enabled`): each detection_3d box with
  score ≥ 0.08 (the car's `confidence_threshold`), outside the car's 2.5 m
  ego zone, of a class in `fusion_detector.class_map` (car, truck, bus,
  motorcycle, bicycle, pedestrian; trailers, construction vehicles, barriers
  and cones are not relabelled into them). Its box is the model's — centre,
  size, heading (made undirected here) — not refit to points; `lidar_point_count` counts the
  frame's non-ground points inside it, `score` is the model's, `cls` the
  mapped class. The row also carries the detection as the model gave it (the
  `det_*` columns, "Output").
- **`fused`**: a lidar_mos and a lifted box sharing ≥ 5 LiDAR points, ≥ 30%
  of the smaller one's, are one object (greedy, most shared first, one to one):
  a box fit to both point sets (the class's box fit), with the lifted class, unless that box is too
  big for the class (size gate): then they are no pair, and the greedy match
  may pair them otherwise. A pedestrian or bicycle pair's box is extended to
  its class mean, as its lifted box was. Of the boxes left over, a class-less
  lidar_mos box and a lifted box are one object too when one detector box of
  the lifted box's kind (car / truck / bus are one) holds more than half of
  each one's points: LiDAR can see a car's side move while the mask covers its
  bonnet. A person beside the car isn't pulled in by the few points the
  detector's box reaches. Every other box is
  fused on its own, class-less if it has none, so each object either source
  found has one fused row. A fusion_detector box then joins the object it
  shares the most points with by the same rule, one to one. The matched
  object's geometry, class, score, point count and camera evidence remain
  those of the motion/lifted sources; the detector's own box, score and
  velocity are carried beside them in the row's `det_*` columns.
  An unmatched detector box can add an object when `fusion_detector.add_unmatched`,
  score ≥ `unmatched_min_score` (0.6, the tracker birth threshold) and point
  count ≥ `unmatched_min_points` (5 non-ground returns, the lifted minimum).
  `member_proposal_ids` lists the source rows. Raw low-score or unsupported
  detector proposals remain available for auditing but do not become new
  fused objects.

**Box fit** (`box_fit`, `wato_common.tracking.fit_bev_box`). A car, truck or
bus support is boxed by Zhang et al.'s L-shape fit (IV 2017) as Autoware's
`shape_estimation` implements it: the heading, 1° apart over a quarter turn,
that maximizes the closeness criterion (each return's squared distance to the
nearer of the rectangle's edges on each axis, the smaller of the two, floored
at 0.1² m² and skipped beyond 0.4² m²), then the rectangle enclosing the
support at that heading. The car's `spatial_association` fits these classes
by L-shape too. Any other class keeps the minimum-area rectangle. On a car
seen from one corner, the rectangle on the L's diagonal has the same area as
the one on its faces, so a few returns off the faces turned minimum-area
boxes 15-60°. A one-face view (the rear only) still comes out with length and
width swapped under either fit
([measurements](../../docs/proposal_generation_measurements.md), "L-shape
fit"). Step F's class-agnostic clusters keep the minimum-area rectangle.

Scores are placeholders until per-source reliability is measured: lidar_mos
`min(1, motion_score / 2)`, lifted `lift_confidence`, fused the independent
members' mean (detector-only objects keep the detector score).
Boxes are yaw-only and undirected (heading mod π). Neighbouring chunks overlap
by 6 s and both label the shared span; tracking links them.

The opt-in refinement follows [SAL Appendix A.1/Table A.1](https://arxiv.org/html/2403.13129#A1.SS1):
six published thresholds in their original order, strict IoU acceptance,
replacement, and unchanged-seed fallback. Implementation choices the paper
does not specify are Euclidean XYZ radii in metres, `min_samples: 5` (counting
self), and deterministic scale/input-order ties. DBSCAN expands only through
core points; a border point does not propagate connectivity. Clusters are the
connected components of the core graph, the same labels as ordered expansion
(a test checks every radius against a textbook DBSCAN). `_dbscan_kernel`
(Numba, one thread per radius) sorts the points into cubes with a side of
r/√3, whose points all lie within r of each other, and looks only at the pairs
that decide something: a cube with `min_samples` points is all core, and two
cubes join at the first pair of cores within r. A pair is within a radius by
cKDTree's own test, `dx²+dy²+dz² ≤ r²`, so the labels are those of a per-radius
cKDTree implementation. No downsampling or approximate distances. Refinement uses this pipeline's already merged instance
seeds and existing synchronized multi-LiDAR frames; SAL Algorithm 1 instead
refines per-camera masks before cross-camera fusion on a scan. These are
adaptations, not a claim of exact SAL reproduction. Ownership follows
[SAL-4D's lift-before-flatten ordering](https://arxiv.org/html/2504.00848#S3.SS2.SSS1),
using support cardinality in one frame instead of temporal volume. The
coverage threshold is SAL-4D Appendix A.1.1's strict IoM > 0.5; residual
exclusive assignment and survivor-only box gates are local choices.
Source verification,
choices, and limitations: [design note](../../docs/research/sal_scan_cluster_refinement.md).
It remains opt-in: end to end on both nuScenes ground-truth scenes it lowers
precision, HOTA and refined recall and more than doubles oversized lifted
boxes. A seed no cluster matches keeps its stray returns (SAL's point-mask
fallback), which set a box's extent ([design note](../../docs/research/sal_scan_cluster_refinement.md),
"Against ground truth, 2026-11-25").

Strict IoU cannot expand a clean seed to a cluster twice its size or larger.
Dense chains and neighboring surfaces can still merge; matching can favor
background when the seed is contaminated. Existing height/fragment/nested-box
filters are separate box postprocessing, not SAL refinement, and can reject a
refined instance. Synthetic adjacent-pedestrian tests explicitly cover this
interaction. No semantic veto, class-specific radius, expansion cap, or
one-to-one cluster allocation is added to the matcher. Final ownership is a
separate step after matching.

## Run

`ingest`, `lidar_preprocessing` (with its `proposals` step) and
`semantic_lifting` must have run first, and `detection_3d` when
`fusion_detector.enabled`.

Regenerating old owned-mask outputs requires running `perception_2d`, then
`semantic_lifting`, then `proposal_generation` with `--force` for the same
bag/chunk and profiles. The old PNGs cannot reconstruct losing claims; missing
independent-mask metadata or candidate files raises a rerun instruction.

```bash
./watod run proposal_generation --bag <bag_id> [--chunk <chunk_id>] [--force] \
    [--workers N] --config /ws/src/proposal_generation/config/proposal_generation.wato.yaml
```

Chunks whose `proposals.parquet` exists are skipped unless `--force`, and stop
the run when made with other settings or inputs ("Reusing outputs" in the root
README).
`--workers N` processes N chunks at once (chunks are independent); a chunk
that fails doesn't stop the others, and the run then exits non-zero naming
it. Each frame's bank splits the cores among the chunks running at that
moment, so the last chunks take over the cores of those that finished. Each
chunk gets `manifest_proposal_generation.json` (wato_common.manifest): config,
build provenance, and hashed inputs — the per-sweep files through their
producers' manifests and indexes. The earlier 8–21 s WATO chunk measurement
predates full-scan refinement and is not its runtime estimate. Existing outputs
are skipped; use `--force` to regenerate them with refinement.

## Viewers

```bash
./watod run proposal_generation viz --bag <bag_id> --chunk <chunk_id> \
    --config <same config> --view 3d|bev|camera [--show sources|fused] [--every N]
```

Under `chunks/<chunk_id>/viz/`:

- `--view 3d` → `proposals_<show>.html`: each frame's non-ground points (all
  inside a box, a sample of the rest) and box wireframes over grey context,
  with a slider over frames (`wato_common.viz.point_cloud_html`; wheel zooms,
  drag pans, "follow" keeps the frame centred). Every 5th frame by default;
  36 MB for a WATO chunk.
- `--view bev` → `proposals_bev_<show>/<sweep_id>.png`: top-down, 50 m around
  the reference LiDAR, every 10th frame.
- `--view camera` → `proposals_cam_<show>/<cam>/<seq>.jpg`: boxes projected
  into every 10th image of each camera (`--camera` to pick), with the ego pose
  at the image's own time. Each image shows the single nearest proposal frame
  among its paired sweeps' frames (earlier time wins a tie), including an empty
  frame. Combining several frame times would draw a moving object at several
  positions. Boxes retain their reference sweep time; object motion to the
  image time is not compensated, so a moving car can still appear offset.

`--show sources` colours lidar_mos orange and lifted cyan; `--show fused`
colours the fused boxes by class (grey: none).

## Inputs

Every cross-component artifact is read through `wato_common.artifacts`, which
owns its format:

| Artifact | Producer | Read through |
|---|---|---|
| `lidar_proc_index.parquet`, `lidar_proc/<sweep_id:06d>_world.npz` | lidar_preprocessing | `lidar_sweeps.ProcessedSweeps` (`.frames(canonical_lidar)` groups sweeps into frames) |
| `motion_clusters.parquet`, `lidar_proc/<sweep_id:06d>_motion_proposals.npz` | lidar_preprocessing Step F | `motion_proposals` |
| `ground.npz` | lidar_preprocessing Step C | `ground` (`GroundGrid.height_at`); a sentinel leaves boxes' bottoms as they are |
| `semantic_lifting/lifted_labels/`, `lifted_instances.parquet` | semantic_lifting | `lifted_labels` |
| `semantic_lifting/lifted_candidates/` (all independent point-instance claims) | semantic_lifting | `lifted_candidates` |
| `detections_3d.parquet` (`fusion_detector.enabled` only) | detection_3d | `detections_3d` |
| `calibration.json`, `frame_index.parquet`, the car's path (camera viewer only) | ingest, lidar_preprocessing (`laser-path`) | `calibration`, `frame_index.FrameIndex` |

No artifact records lidar_preprocessing's canonical LiDAR, so the config states
it (`frames.canonical_lidar`). A run fails with `CanonicalLidarError` when it
doesn't match: a frame without exactly one sweep from it, or a Step F cluster
not stamped with its frame's reference time.

Camera overlays use the shared full-intrinsic/lens
[camera model](../../docs/camera_geometry_contract.md) and check image
dimensions against calibration. Viewing leaves stored proposal geometry intact.

## Output

`proposals.parquet`, written through `wato_common.artifacts.proposals`, one
`ProposalRow` per box:

- `sweep_id` is the frame's reference sweep (the canonical LiDAR's),
  `sweep_ids` all its sweeps, `reference_timestamp_ns` its time. `frame_id` is
  None for a sweep frame_sync matched to no canonical sweep (a Step F
  cluster's `-1` maps to None).
- `provenance` `lidar_mos` / `lifted` / `fusion_detector` / `fused`; tracking
  reads the fused rows, the source rows stay to measure each source.
- `cls` is perception_2d's class (`car`, `truck`, `bus`, `motorcycle`,
  `bicycle`, `pedestrian` under the fixed taxonomy), else the detector's
  mapped class, or None.
- The evidence columns are null except on rows of the source that measures
  them. `lidar_verified` (lifted rows; null with verification off) is the
  LiDAR verification verdict above; fused rows keep it on their lifted
  member.
- The `det_*` columns (`Proposal.detector`,
  `wato_common.artifacts.detector_box`) are the detection behind the row,
  unconverted: `det_source`, `det_id`, the world-frame box with its directed
  heading and `det_l` along it, `det_vx` / `det_vy`, the model's class name and
  score. Set on `fusion_detector` rows and on the fused row such a box joined
  or made, null elsewhere. tracking copies them to its rows; nothing in fusion
  or tracking weighs them.

`proposal_refinement.parquet` is a component-local diagnostic table, written
before the proposals completion marker. It includes EVERY instance/frame
match, including ones later rejected by box filters: method, status, best scale and
cluster ID, best IoU, seed/refined/addition/removal counts, whether a proposal
was emitted after coverage and box gates, and final exclusive geometric/retained-seed
counts when emitted; with verification, its verdict for every instance,
emitted or not (`lidar_verified`, `verify_status` — verified /
iou_not_above_threshold / containment_below_threshold / no_overlap — and the
radius, cluster, IoU, containment and size of the best-IoU passing scale, else
of the best-IoU scale, and
the frustum's size), `mask_agrees` with its evidence (`verify_mask_iou`,
`verify_detector`: here, elsewhere or null), and `n_bank_points`, the
points the frame's bank clustered (its non-ground rows, plus the neighbours'
static returns with `aggregate_frames`). The
manifest records both outputs. No downstream component consumes this table.

Older proposal files without `lift_seed_point_count` or `lidar_verified`
remain readable, as None. A missing seed count's original total count serves
as labelled evidence in tracking; a missing verdict stops tracking's
confirmation, which needs it. New lifted rows always carry the separate
count; fused rows keep evidence on their source members. Files without the
`det_*` columns read with no detector box; tracking then takes the boxes the
rows name from `detections_3d`, and stops if detection_3d has been re-run since.

## Configuration

`config/proposal_generation.yaml` (single-LiDAR bags, `canonical_lidar: null`)
and `config/proposal_generation.wato.yaml` (`canonical_lidar: lidar_cc`, as
`lidar_preprocessing.wato.yaml`'s frame_sync; `fusion_detector` on;
`verification.aggregate_frames: 5`; a test fails if anything else drifts).
`size_gate` (`max_ratio` 1.5, OpenBox's `too_big_ratio`; `class_size_m` the
nuScenes class means, `wato_common.geometry.objects.CLASS_MEAN_SIZE_M`; null
turns it off) is on in both, and so is `lifted.deformable` (OpenBox's
pedestrian / bicycle cleanup in front of it; `classes: []` turns it off). The
gate costs some nuScenes pedestrian recall, which the cleanup partly wins back
(`docs/proposal_generation_measurements.md`, "Size gate").
`lifted.deformable.extend_to_class_mean` (on) extends every gated box under
those classes to the class mean: lifted, camera-classed Step F and pair boxes.
`box_fit.closeness_classes` (car, truck, bus in both; `[]` boxes every class
by minimum area) picks the classes that get the L-shape fit.
The VLS-128 rig (`--profile wato_vls128`) uses the `.wato` file. Every field is documented in
[`config.py`](src/wato_proposal_generation/config.py).
Set `lifted.support_method: scan_clusters` to opt in. Under that method,
`lifted.refinement.enabled: false` is an original-support ablation; it never
substitutes largest-group filtering for rejected matches. The legacy radius
fields are only used with `support_method: largest_group`. Ground masks are
required for either method: proposal points remain non-ground.
`lifted.verification` (`enabled`, `min_iou` 0.5, `min_containment` 0.8,
`min_mask_iou` 0.5,
`aggregate_frames`, `aggregate_voxel_m` 0.1)
needs lifting's frustum relation (`lifted_candidates`), present since
2026-11-17; tracking's `confirmation` needs it on.
