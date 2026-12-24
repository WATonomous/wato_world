# semantic_lifting

Occlusion-aware 2D → 3D label lifting: every perception_2d masklet a LiDAR point
projects into remains a candidate if nothing in front hides the return from
that camera (UniLiPs Eq. 1). Competing hypotheses survive for geometric
refinement and final point ownership in proposal_generation.
Measurements behind the defaults: `docs/semantic_lifting_measurements.md`.

## How a point gets its label

For each sweep, every camera frame ingest paired with it (`frame_index`) is
used; the points are already world-registered, so they are projected with the
camera's pose at the frame's own time through the shared
[camera model](../../docs/camera_geometry_contract.md), with full K and the
stored image's lens model. Visibility (below) is evaluated once per point and
camera; every independent mask covering a visible return supplies a claim
(one per object: see Instances),
weighted by its masklet's `det_score`. No image-area or logit winner erases
competing claims. `lifted_candidates` stores every distinct point-instance
pair, merging duplicate claims when masklets from different cameras represent
the same instance. These retained candidates seed proposal_generation's
geometric refinement, before point ownership is assigned.

Beside the claims, each instance's **2D box frustum**: every non-ground
return whose pixel falls inside the bounding rectangle of one of its masks,
visible or not. A claim says a visible return lies in the mask; it does not
say the return is the object — behind a hedge, too far, or between beams, the
visible returns are the hedge in front or the tree line behind. The frustum
lets proposal_generation test that (FGR's segmentation test: a LiDAR segment
reaching beyond the frustum belongs to another object). It is recorded on the
claims' own pixels, so every claim is in its instance's frustum, and only for
instances with claims somewhere in the chunk. On WATO it is about 1.2–2× the
claims.

Each mask is decoded once per chunk and kept as its cropped bounding rectangle
with its image-pixel origin, ~0.35 GB for a 30 s, eight-camera chunk.

`lifted_labels` remains a provisional unique-label view for visualization and
existing consumers. It selects the strongest `det_score` claim per point and
camera (ties prefer the lower masklet table index), then resolves **class** by
summed camera score, followed by the highest-scoring instance of that class.
Its ownership is not used to discard proposal candidates.

**Ground is never labeled.** Points lidar_preprocessing's Patchwork++ marks as
ground (the world sweep's `ground_mask`) get no vote: a mask's lower edge, or a
mask covering the road, reaches onto the road around an object. On the WATO rig
they would otherwise be 22% of labels, almost all on the road surface itself
(`docs/semantic_lifting_measurements.md`, "Ground").

**Instances.** An object is one instance however many masklets it has. Two
instances of one object take turns (only the one with more points is boxed in
each frame), and tracking follows two objects. What two masklets are is decided
on where they are, their class being an opinion about it: classes of one kind
merge (car / truck / bus; bicycle / motorcycle; any other class is a kind of
its own), and the instance takes the class with the most image votes, weighted
by `det_score`. Kinds never merge: a person in front of a car, or on a bicycle,
covers the same points and is another object.

- **One camera** (`duplicates.py`, before lifting). perception_2d can track one
  object twice in a camera, or a masklet drifts onto a neighbour that has its
  own. Each camera's images are gone through in time order; two masks of one
  kind with IoU > 0.5 are one thing in that image (above 0.5 a mask matches at
  most one of several disjoint masks, Panoptic Quality), and the masklet that
  moved there is dropped until an image shows the two apart. What it covered
  before and after stays its own. Two masklets that match in every image both
  are in merge. The mask stage still tracks such objects twice; how many masks
  this drops is logged per chunk and measured in
  `docs/semantic_lifting_measurements.md` ("One object, one instance").
- **Across cameras** (`instances.py`). Two masklets merge when they claim at
  least 20 of the same visible points over the chunk, ≥ 30% of the smaller
  one's claims where they overlap, and stay within 5 m of each other (median,
  and for every pair in the group) in the sweeps where both claim points. A
  merge is refused when the group would hold two masklets one camera saw in the
  same image, unless they are that object tracked twice.

Instance quality is bounded by masklet quality: a masklet that drifts onto
another object still claims what it covers, and a mask over two cars is one
object's. Every instance with candidate support appears in the instance table,
including hypotheses that win no provisional labels.

A masklet votes for its instance's class. Candidate `confidence` compares that
candidate's class score with the strongest other class: `own / (own + other)`, or 1 with no other class. Each camera
contributes at most its strongest masklet score for a given class, so additional
same-class masks do not inflate evidence. This remains class agreement, not
calibrated reliability or same-class identity certainty. Provisional label
`confidence` retains its winning-versus-runner-up class meaning;
`n_supporting_cameras` / `n_disagreeing_cameras` count distinct cameras in its
one-vote-per-camera view.

**Visibility.** A point must have nothing nearer around its pixel, from two
sources: perception_2d's depth map, whose surfaces only count up to
`depth_map_max_range_m` (10 m) because its per-frame fit is off by metres
beyond ~15 m; and the sweep's own non-ground LiDAR returns, z-buffered in
8 px cells, which are exact at any range but sparse. On the WATO rig this
labels 77% of in-mask points instead of 57%, mostly cars at 20–50 m.

## Run

`ingest`, `lidar_preprocessing` and `perception_2d` must have run first.

```bash
./watod run semantic_lifting --bag <bag_id> [--chunk <chunk_id>] [--force]
```

Chunks whose `lifted_stats.parquet` exists are skipped unless `--force`, and
stop the run when made with other settings or inputs ("Reusing outputs" in the
root README). A chunk with masks but no depth maps, or with fewer maps for a
camera than the depth pass wrote, stops the run naming the `perception_2d
depth` command: lifted without them it would hold no objects. Each
chunk gets `manifest_semantic_lifting.json` (wato_common.manifest): config,
build provenance, and hashed inputs — the per-sweep world NPZs, masks and
depth maps through their producers' manifests and indexes. The earlier
exclusive-mask path took ~3 min on CPU for a full WATO chunk (~1,900 sweeps ×
8 cameras); independent candidate lifting needs a new runtime measurement.

```bash
./watod run semantic_lifting viz --bag <bag_id> [--chunk <chunk_id>] [--color class]
```

writes `chunks/<chunk_id>/viz/lifted_labels_<instance|class>.html`: labeled
points coloured by lifted instance (or class) over grey unlabeled context, in
the world frame, with a slider over the chunk's sweeps in time order. The page
is `wato_common.viz.point_cloud_html`, the same viewer as lidar_preprocessing's
`viz`.

## Check camera alignment

`python -m wato_semantic_lifting.calibration_audit <bag_id> --cache <directory>
--out <directory> [--canonical-lidar lidar_cc]` runs an offline parameter sweep
against fixed observed track returns and their own masks. It needs tracking
artifacts as well as lifting's inputs. It separates training and validation
by linked track ID and tests camera rotation, translation, intrinsics and
image-pose time offsets. `--evaluate-only` scores the recorded calibration;
`--candidate <json>` scores an authored one. `--check-min-inside <fraction>`
fails when validation car containment remains below the requested threshold.

The output includes an **experimental** authored calibration with only the
rotation candidates supported by separate tracks, plus full per-camera
scores. It leaves source calibration and labels intact. Mask containment is
a proxy, so a candidate still needs independent validation; depth fitting and
downstream stages must be rerun before a production calibration change.

Audit caches include the sampling/model version. Caches predating shared
lens-aware geometry are rejected; choose a new cache directory to resample.
WATO results and limitations: "WATO camera alignment" in
[the measurements](../../docs/semantic_lifting_measurements.md). Its
correspondences come from existing labels, so they can preserve a wrong
surface association: an independent image/ego-motion check found a larger
NN error that this containment proxy scores as worse.

## Inputs

Every cross-component artifact is read through `wato_common.artifacts`, which
owns its format:

| Artifact | Producer | Read through |
|---|---|---|
| `calibration.json` (`K`, `ego_T_cam`) | ingest | `wato_common.artifacts.calibration` |
| `frame_index.parquet`, `poses.parquet` | ingest | `wato_common.artifacts.frame_index.FrameIndex`: ingest's sweep ↔ camera pairing, each frame once with its pose at the camera's own timestamp |
| `lidar_proc_index.parquet`, `lidar_proc/<sweep_id:06d>_world.npz` | lidar_preprocessing | `wato_common.artifacts.lidar_sweeps.ProcessedSweeps` |
| `tracklets_2d.parquet`, `masks_2d/` | perception_2d | `wato_common.artifacts.masklets.MaskletIndex` |
| `depth_2d/<cam>/<camera_seq:06d>.npz` | perception_2d | `wato_common.artifacts.depth` |

A camera frame whose time falls in an untrusted stretch of the pose stream is
skipped, as is one with no depth artifact: perception_2d writes none when its
LiDAR-anchored depth fit failed. Depth `0` (fitted inverse depth ≤ 0)
is farther than the fit can represent and never occludes. Anything else
missing or malformed upstream (a world NPZ, a calibration entry, a mask PNG a
masklet lists) raises and stops the run.

## Outputs

Under `chunks/<chunk_id>/semantic_lifting/`, written through
`wato_common.artifacts.lifted_candidates` and
`wato_common.artifacts.lifted_labels`:

| Artifact | Contents |
|---|---|
| `lifted_candidates/<sweep_id:06d>.npz` | Every distinct candidate `(point_indices, instance_ids)` pair and its `confidences` (int32, unicode, float32). Several instances can claim one point. And each instance's frustum, `(frustum_point_indices, frustum_instance_ids)` (int32, unicode), a superset of its claims. An empty relation is written for sweeps with no claims. |
| `lifted_labels/<sweep_id:06d>.npz` | Provisional unique labels: `point_indices` (int32, into the sweep's world NPZ), `instance_ids` (the instance's smallest masklet_id) and `classes` (unicode string arrays — load without pickle), `confidences` (float32), `n_supporting_cameras`, `n_disagreeing_cameras` (int32). |
| `lifted_instances.parquet` | One `LiftedInstanceRow` per candidate-supported instance: `cls`, its `masklet_ids` and `cam_ids` (to find its 2D masks), `n_points_labeled` (distinct candidate points before ownership), `n_sweeps` (sweeps with candidate support). Instance ids are chunk-local. |
| `lifted_stats.parquet` | One `LiftedStatsRow` per sweep (`sweep_id` int64). Written last: it is the chunk's completion marker. |

The candidates reader rejects missing output, invalid pairs, a claim outside
its frustum or pickled arrays with a rerun instruction; files written before
the frustum existed (2026-11-17) need `semantic_lifting --force` and the
stages after it. Existing owned-mask artifacts cannot reconstruct
losing claims: rerun perception_2d, semantic_lifting and downstream stages with
`--force`. Labels written before 2026-10-11 (pickled object arrays, and empty)
are also rejected by the labels reader.

## Config

`config/semantic_lifting.yaml`: `visibility.*` (Eq. 1 τ, the depth-map patch
and its trusted range, the LiDAR occluder's cells and range tolerance — each
commented with its measurement), `instances.*` (the merge thresholds above).
The sweep ↔ camera window is ingest's
`max_cam_offset_ms`.

## Not done yet

- Dynamic points get no special handling: a moving object's points project
  where it was when the LiDAR hit it, up to ~1 m from where the camera saw it.
  Measured and deferred (`docs/semantic_lifting_measurements.md`).
- A sweep's world NPZ must carry `ground_mask` (ground never occludes and is
  never labeled); a sweep
  without one stops the run.
