# wato_world — Claude project guide

## Prime directive: mirror `wato_monorepo`

Derive everything here — architecture, infrastructure, code style, naming,
shell scripts, Dockerfiles, CI workflows, directory layout — from
`wato_monorepo` (a sibling clone, e.g. `../wato_monorepo`). Before writing a
shell script, Dockerfile, workflow or helper, grep the monorepo for the
equivalent and copy its shape, adapting only where offline batch genuinely
differs. Invented infrastructure has had to be ripped out and re-aligned with
the monorepo before.

Reference points: `watod` (entrypoint shape, flag parsing, `ACTIVE_MODULES`
with `:dev`), `watod_scripts/watod-compose.sh` (pull bases, then build),
`docker/base/inject_*.Dockerfile` (`ARG GENERIC_IMAGE` injection),
`docker/template.Dockerfile` (`source` / `dependencies` / `deploy` / `develop`
stages), `.github/workflows/build_base_images.yml`, `.pre-commit-config.yaml`.

Deliberate divergences: no runtime ROS messaging (no Zenoh, no `network_mode:
host`, no `package.xml` / colcon) — components talk through artifacts on disk;
no `infrastructure`, carla or simulation profiles; config is per component at
`src/<component>/config/<component>.yaml`.

## What this repo is

Offline batch 3D auto-labeling for WATonomous: eight components, one Docker
image each, communicating only through files under `data/artifacts/`
(Parquet / JSON / PNG / NPZ). No runtime messaging, no database.

```
ingest → lidar_preprocessing → perception_2d → semantic_lifting →
proposal_generation → tracking → label_refinement
         lidar_preprocessing → detection_3d ↗ (BEVFusion boxes into proposal_generation)
```

ingest, lidar_preprocessing, perception_2d and semantic_lifting are implemented
end to end; detection_3d runs the car's BEVFusion (camera + LiDAR, int8,
TensorRT) on every frame, with the inputs offline allows (nuScenes' training
frame, earlier sweeps, images at nuScenes geometry); proposal_generation has
its sources (Step F clusters, lifted instances, detection_3d's boxes as
`fusion_detector`, fusion; no LiDAR-only detector); tracking has a v0 (tracks
per chunk over the fused rows and the detector's boxes none of them holds: a box
continues a track only within half a thing of its place, and the track ends once
that place is no longer known to half a thing; re-linked after the pass by
Offline-Poly's STWO under the same rule, then linked across chunks; a parked /
moving state per track; MS3D++'s retroactive confirmation on LiDAR evidence,
with proposal_generation's per-frame LiDAR verification of lifted boxes, on by
default (bags run before them need a rerun from semantic_lifting);
`wato_common.tracking` has Chen's cost for
Step F); label_refinement has a v0 (one box per parked vehicle from its
lifted instance's returns over every frame, one size and a
smoothed path per moving track, or with `estimate.enabled` (on in the WATO
profile) one estimate per vehicle track with a detector box, a parked one's a
single place and heading with a bottom per frame, from the detector's boxes,
the returns, the beams over its roof, the masks' outlines and the ground (an
end something nearer hides only says how far it reaches at least), with noise
measured once from how they disagree (`measure-noise`; `estimate.noise`
names the file); then SLF's box shape and heading fit per
vehicle or two-wheeler track to its masks and points, PyTorch on the GPU,
off by default until its acceptance test ranks labelled boxes above the
current ones (`docs/label_refinement_measurements.md`, "SLF off by default");
pedestrians keep proposal_generation's class-mean boxes). Each component's
README is its reference.
Measurements behind defaults are in `docs/*_measurements.md`; which recordings
are usable is `docs/drive_bag_survey.md`. Scoring against ground truth: get
it into `gt_boxes` (nuScenes annotations from a converted bag or SUSTechPOINTS
boxes via `src/ingest/scripts/`, or labels from `./watod run ingest annotate`),
then run a stage's `scripts/eval_*.py`, which share `wato_common.eval`. Each
also writes the output's symptom profile (`wato_common.eval.symptoms`;
terms in `GLOSSARY.md`): heading modulo 360° with flips (the stages' own
tables score it modulo 180°, which hides a backwards box), false positives
as TIDE's Dupe / Loc / Bkg, jitter, overlaps beside the ground truth's rate,
identity switches, and a half needing no ground truth, which WATO bags get.
The nuScenes scene is
`NuScenes_v1_0_mini_scene_0061_0_mcap`, and the same scene ingested as two
chunks, `NuScenes_v1_0_mini_scene_0061_2chunk`, scores a chunk seam
(`docs/tracking_measurements.md`).

perception_2d's box source is `detection.backend`: `yolo` (default, COCO
YOLO26-x), `grounding_dino`, `ensemble` (each `ensemble.members` backend, YOLO
and SAM 3 by default, boxes every keyframe; Weighted Boxes Fusion's grouping and
fusion, Casado-García & Heras's vote, `unanimous` by default) or `sam3` (the
WATO config's; SAM 3 image mode, one noun phrase per
class; it boxes the vehicles YOLO does and almost none of the bins, signs and
storefronts YOLO starts tracks on, but starts its own on storage containers,
a dumpster and garage openings, so the Nov 24 labels carry about as many false
instants in fewer tracks; ~13× YOLO's time per keyframe; gated weights;
SAM 3's and 3.1's own video trackers were measured and are not used:
`docs/perception_2d_measurements.md`, "Detector" and "`detection.backend:
sam3` end to end").
perception_2d's mask tracker is `segmentation.backend`: `dam4sam` (default;
the authors' source vendored at a pinned commit in `_vendor/d4sm/`, whose two
copied files must stay byte-identical) or `sam2`, both on the same SAM2.1
weights; they score the same on the nuScenes GT scenes, and WATO is
unmeasured. The DAM4SAM adapter sets two memory parameters from its context
subclass (`segmentation.dam4sam`: update spacing 2 images, SAMURAI's RAM gate),
never by editing the vendored files. A box starts a track only past
`tracking.birth_gate` (SAM2MOT's untracked area against tracked masks, or SAM 3's
mask IoU), and each later birth is back-filled backwards from its prompt
(`tracking.backfill_frames`). A third pass, off by default
(`embeddings.enabled`, which `embed` ignores), writes one DINOv2 appearance
descriptor per masklet per image (`masklet_embeddings.npz`, mask-pooled patch
tokens) from the saved masks; `./watod run perception_2d embed` redoes only
that pass, and `./watod run perception_2d depth` only the depth pass (after a
calibration change: masks don't depend on it). CUDA runs need SAM2's compiled `sam2._C` hole-filling kernel,
checked before the depth pass. Mask refinement (`--refine-masks`) and mask
diagnostics (`segmentation.mask_quality`) are off by default. Details:
`src/perception_2d/README.md`.

## Conventions

- Layout: `src/<component>/src/wato_<component>/`, tests in
  `src/<component>/tests/`, config in `src/<component>/config/`; shared code in
  `src/common/src/wato_common/`.
- **One module per cross-component artifact.** Anything one component writes
  and another reads is encoded, written and read by its module in
  `wato_common/artifacts/` (`calibration`, `frame_index`, `lidar_sweeps`,
  `motion_proposals`, `ground`, `masklets`, `depth`, `lifted_labels`, `lifted_candidates`,
  `detections_3d`, `proposals`, `tracks`, `refined_labels`; `gt_boxes` is imported ground
  truth that only evaluation reads),
  round-trip tested in
  `src/common/tests/test_artifacts_*.py`. Producers call the write half,
  consumers the read half; nobody else `np.load`s or re-derives the encoding.
  Consumer images install only `src/common` + their own package, so both halves
  live in common (the monorepo's `*_msgs` packages play this role). Reads raise
  `ArtifactFormatError` instead of defaulting a missing value. A new
  cross-component artifact = a new module + its round-trip test.
- **One artifact layout**: `raw/<bag_id>/...` and
  `raw/<bag_id>/chunks/<chunk_id>/...` from `wato_common.artifact_store`, for
  every component. No version directories; provenance lives in manifests.
  Per-sweep files are named `<sweep_id:06d>`; `sweep_id` is int64 everywhere.
- Docker: `docker/<component>.Dockerfile`, bases
  `docker/base/inject_{cpu,cuda}_base.Dockerfile`; compose
  `modules/docker-compose.yaml` (deploy) + `.dev.yaml` + `.gpu.yaml`.
- **Docs move with code.** A change to observable behaviour, an artifact
  schema, `frame_index` fields, a flag or a cross-component assumption is
  complete only when the component README, this file, config comments and
  docstrings match it. Comments state the constraint and its reason; history
  belongs in commit messages, measurements in `docs/`.

## watod

```bash
./watod build                 # pull bases from ghcr, build ACTIVE_MODULES (watod-config.sh)
./watod up                    # docker compose up -d
./watod -t ingest_dev         # shell into a running dev container
./watod run <component> --bag <bag> [flags]   # also: validate-bag, trim-bag, debug-bag, annotate, export-labels, reduce, viz, ego-mask, compare, embed, depth, camera-angles, measure-noise, laser-path
./watod pipeline --bag <bag> [--profile wato] [--force <stage>,...] [--from|--to <stage>] [--sequential] [--dry-run]
./watod test <component>      # src/common/tests, then the component's, in its dev image
./watod down all
./watod build-base            # only when ghcr lacks the bases (first-time setup)
```

`ACTIVE_MODULES` matches the monorepo: `"ingest:dev"`, `"all"`, `"all:dev"`, or
a list; `:dev` = develop target with source bind-mounts.
`watod pipeline` (`watod_scripts/watod-pipeline.sh`) runs ingest through
label_refinement through `watod-run.sh`, overlapping the stages chunk by chunk
in three lanes after ingest: lidar (Steps A–C per chunk, then the bag-level
D–F), gpu (perception_2d then detection_3d per chunk, once its LiDAR is done)
and labels (semantic_lifting per chunk, then proposal_generation once D–F and
its detection are done); tracking and label_refinement follow on the bag.
Each chunk's work is the stage's own `--chunk` run; `--sequential` restores one
stage at a time. Every stage skips work whose outputs
exist and were made with the settings and inputs it has now, and otherwise
stops naming what changed (`wato_common.made_from`, below; `--accept-existing`
records outputs older than that check, computing nothing) (ingest: each chunk's `manifest.json`; lidar_preprocessing's bag-level
steps: outputs newer than their inputs, so they are never forced), so
`--force <stage>` re-runs that stage and every later one. `--profile <name>` takes each stage's
`<stage>.<name>.yaml`, falling back to the longest existing prefix (`wato_6cam`
→ `wato`) and then `<stage>.yaml`. A stage not active as `:dev` runs its image
as last built. Run tests with
`./watod test`: the images have pyarrow, ROS, numba and pypatchworkpp. On a host
with the Python deps,
`PYTHONPATH=src/common/src:src/ingest/src python3 -m pytest -p no:anyio src/ingest/tests`
runs ingest's suite without ROS (`-p no:anyio`: the host's anyio plugin
doesn't load; the trim-bag end-to-end test skips).

## Cross-component contracts

- **`frame_index` has one row per (LiDAR sweep, camera)**, so an image repeats
  once per sweep it is nearest to (~4.9× on the 3-LiDAR WATO rig). Consumers
  read it only through `wato_common.artifacts.frame_index.FrameIndex`: each
  image once (`by_camera()`, `for_sweep()`), with every sweep it is paired with
  (`sweep_ids`, perception_2d's depth anchors) and its pose at the image's own
  time (`world_T_ego`, None in an untrusted stretch). Feeding rows straight to
  SAM2 got the process SIGKILLed on a 30 s WATO chunk. lidar_preprocessing
  doesn't read it: it checks each sweep's pose with `PoseLookup` itself.
- **Every pose is looked up at its datum's own time**: a sweep's, a deskewed
  point's, a camera frame's, all interpolated from the car's path through
  `wato_common.pose_lookup.PoseLookup`, which honours ingest's per-stretch
  verdicts. frame_index stores no pose; projecting into an image uses
  `FrameIndex`'s `CameraFrame.world_T_ego`, looked up at the image's time, not
  the sweep's (up to 44 ms apart on WATO, 120 ms on nuScenes).
  When a sweep's returns were fired is `wato_common.sweep_times`' to say, for
  every component. nuScenes' points are already at their sweep's stamp
  (`points_at_stamp`), so that profile places them all by the stamp's pose.
  A track's row carries its sweep's stamp, but its box, refined or not, is where
  the laser saw the object, up to a sweep earlier; label_refinement's estimate
  times its frames by that.
- **Our car's path is the one its LiDAR agrees on.** lidar_preprocessing's
  `laser-path` (first thing after ingest in `watod pipeline`) lays sweeps on each
  other, corrects the recorded path by them over the whole recording (and the motion
  within each sweep, which the recorded path can have wrong) and writes
  `poses_laser.parquet`; ingest's `poses.parquet` is never changed.
  `wato_common.pose_lookup.car_path` is the one place that says which file is read:
  use `PoseLookup.load` / `car_path`, never `poses_path`, outside ingest and
  `laser-path`. On for the WATO profiles, off for nuScenes (`laser_path`; its labels
  are written in its own path); never per recording. It changes the world frame, so a
  labelled bag is refused: new `--bag-id`, then `convert_labels.py`. It gives counts of
  the pairs that hold a pose, and no error in cm, as the claimed one was measured
  wrong. Before changing it, read `src/lidar_preprocessing/README.md` ("The path the
  laser agrees on").
- **`sweep_id` is one counter per chunk across all LiDARs**, so per-sweep files
  and joins key on `sweep_id` alone. Chunks ingested before that restart it per
  LiDAR (the three WATO scanners overwrite each other's world files) and must be
  re-ingested.
- **Neighbouring chunks share 6 s, and every id restarts per chunk.** Ingest
  decodes each chunk over `t_overlap_*`, its nominal window ±
  `chunk_overlap_seconds`, and nominal windows start
  `chunk_seconds - chunk_overlap_seconds` apart, so neighbours share
  3 × `chunk_overlap_seconds`. `sweep_id`, `camera_seq`, masklet,
  lifted-instance and `track_hint_id` ids are chunk-local: match a sweep or
  image across chunks by `(lidar_id, reference_timestamp_ns)` /
  `(cam_id, camera_timestamp_ns)` (a sweep decoded into both chunks has
  identical world points in both). Each instant of the span belongs to one
  chunk, split at the midpoint (`wato_common.chunk_spans`): tracking marks its
  rows by it (`owned`), and every `eval_*.py` scores an instant once, in its
  owner. tracking links tracks across the span: `src/tracking/README.md`.
- **The Velodyne driver records some returns in the wrong direction.** Step A
  turns them back when the cloud itself shows it, never by a setting
  (`src/lidar_preprocessing/README.md`, "A — Deskew"). Raw sweeps keep the error.
- **lidar_preprocessing has two dynamic artifacts.** `*_dynamic_mask.npy` /
  `dynamic_map.npz` is Step B's *precision* verdict after its point filter
  (`~mask` is trusted static: perception_2d's depth anchors), read through
  `wato_common.artifacts.lidar_sweeps`, which checks it aligns with the world
  sweep. `*_motion_proposals.npz` / `motion_clusters.parquet` (Step F) is the
  *recall* artifact (per-point `source_bits` + HDBSCAN clusters with soft motion
  features; false positives by design), owned by
  `wato_common.artifacts.motion_proposals`. Step E (`iwu/`, UniLiPs IWU →
  `global_iwu.npz`) evicts floaters from the bag map and feeds Step F;
  `--two-pass` is a one-time log-odds prior, not IWU. Step F's box / Kalman /
  association code is `wato_common/tracking/`, for the `tracking` component to
  reuse.
- **The ground grid is near ground only.** Step C's `ground.npz` (box
  bottoms, Step F's height floor) holds Patchwork++ ground within its first
  zone (12.1 m) of each sweep's sensor, other cells filled from the nearest:
  further out Patchwork++ labels truck sides and walls ground. Of that, only
  returns on the connected surface each sweep sees most of stay
  (`_on_the_road`): Patchwork++ labels a car's bonnet and roof ground too.
  The per-sweep `ground_mask` still includes them. A filled cell's height can come from tens
  of metres away: label_refinement reads the grid `with_measured` and seats a
  box on it only where a ground return lies under the box, else keeps the
  track's own bottoms; proposal_generation still reads the filled grid.
- **Lifted instances are chunk-local merged masklets.** `tracking` (the owner
  of cross-camera identity) runs after semantic_lifting, so lifting merges one
  object's per-camera masklets itself from the LiDAR points they both claim, and
  one a camera tracks twice from masks that match (`duplicates.py`: the second
  mask is dropped in that image). Class is an opinion the instance's masks vote
  on: classes of one kind merge (`wato_common.geometry.objects.CLASS_GROUP`, the
  one table of kinds), kinds never do, so a rider and the bicycle stay two;
  `lifted_labels` name the instance by its smallest masklet_id and
  `lifted_instances.parquet` lists its masklets and cameras.
  Perception saves independent overlapping masks (`mask_semantics: independent`).
  Lifting preserves all visible point-instance claims in `lifted_candidates`,
  beside each instance's 2D box frustum (every non-ground return in its masks'
  rectangles, visible or not; claims ⊆ frustum); `lifted_labels` is a
  provisional unique view. Proposal generation refines
  candidates before exclusive ownership, and only surviving camera seeds
  class motion proposals. label_refinement pools a parked track's candidate
  claims, found through its rows' masklets (`lifted_instances.parquet`), so
  a lifting rerun needs a rerun from proposal_generation. When changing ownership or regenerating old owned
  masks, read `docs/research/deferred_3d_mask_ownership.md` for ordering and reruns.
- **Proposals are per frame and per source.** One `ProposalRow` per object per
  frame_sync frame, keyed on the frame's reference `sweep_id` (the canonical
  LiDAR's; `frame_id` is None for a sweep matched to none). Every source's rows
  (`lidar_mos`, `lifted`, `fusion_detector`; a LiDAR-only `lidar_detector`
  later) stay beside the
  `fused` rows that list them in `member_proposal_ids`, so each source's
  reliability can be measured; tracking reads the fused rows. SLF is not a
  proposal source: it fits one shape per track in label_refinement. `cls` is
  perception_2d's class (`car`, `truck`, ...), else the detector's mapped onto
  that taxonomy, None when neither supports the box. No artifact records lidar_preprocessing's canonical LiDAR,
  so proposal_generation's config restates it (`frames.canonical_lidar`,
  `lidar_cc` in `.wato.yaml`) and `ProcessedSweeps.frames` raises
  `CanonicalLidarError` on a mismatch.
  A matched `fusion_detector` leaves the motion/lifted geometry, class, score
  and support as they are; its own box, directed heading, velocity and score
  ride beside them (`det_*` columns, `wato_common.artifacts.detector_box`) on
  the fused row and the track's row. Unmatched detections add
  objects only at score ≥ 0.6 with ≥ 5 non-ground points. Tracking prioritizes
  independent boxes during duplicate suppression and association; matched
  detector scores never promote their strength. Detector + lift is one
  camera evidence family. The WATO profile enables this supplemental
  policy; older geometry-replacement measurements describe a different policy.
  A class-less lidar_mos box and a lifted box that share too few points to pair
  are joined when one detector box of the lifted box's kind holds more than half
  of each one's points (`fusion._joined_by_detector`).
  A lifted or pair box of a car, truck or bus is fit by Zhang et al.'s
  L-shape closeness criterion as Autoware implements it (`box_fit`,
  `fit_bev_box(..., "closeness")`; label_refinement's parked pool too), any
  other by the minimum-area rectangle, which ties a car's L view with its
  diagonal; Step F keeps minimum area.
  Every box fit to points under a camera class (lifted, a camera-classed
  Step F box, a lidar_mos + lifted pair) passes OpenBox's too-large gate
  (`size_gate`, `wato_common.geometry.objects.ClassSizeGate`: no side over
  1.5 × the class's nuScenes mean), or it is dropped / not paired. Nothing
  else bounds a box: a mask's support bled onto a wall made 10–40 m "cars"
  on the VLS-128, read as parked (the motion test scales with box size) and
  pooled the wall in label_refinement. Pedestrians and bicycles get
  OpenBox's deformable boxes (`lifted.deformable`, `deformable.py`): the
  lifted support is cut to its largest HDBSCAN cluster (the `hdbscan`
  package OpenBox calls), then open3d's statistical outlier removal (ported
  to scipy), since bleed past a narrow mask is a large share of it; once
  gated, every box under those classes is extended to at least the class
  mean, on the ground and up to its own top (where no ground was seen
  under it: the mean's height around its returns). The gate still costs some
  nuScenes pedestrian recall
  (`docs/proposal_generation_measurements.md`, "Size gate").
  Lifted support has opt-in full non-ground scan-cluster matching
  (`scan_clusters`, SAL; combinable with pooled verification): measured end
  to end it more than doubles oversized boxes, since a seed no cluster
  matches keeps its stray returns. When changing
  refinement or point-count evidence, read `docs/research/sal_scan_cluster_refinement.md`
  for SAL fidelity choices; tracking counts retained camera seeds separately
  from recovered geometry. Lifted rows carry `lidar_verified` with
  `lifted.verification` on (the default): whether a distinct LiDAR segment
  backs the instance in that frame (SAL's best-IoU scan cluster > 0.5 lying
  ≥ 0.8 inside its frustum, FGR); and `mask_agrees`: whether the mask shows
  the thing those returns are on (`min_mask_iou`: the detector's box that
  matches the mask in the image holds them, or with no such box the lifted box
  matches it itself; so proposal_generation reads masks and calibration).
  Tracking's confirmation counts a lift only with both; label_refinement's
  geometry (`confident`) needs only the first. Geometry is unchanged. A camera mask's
  visible returns are the object only if the LiDAR hit it — a car behind a
  hedge is otherwise boxed on the hedge. One scan still passes a few points
  of hedge or sign inside a small frustum, so the WATO profile verifies on
  CPD's multi-frame clustering (`verification.aggregate_frames: 5`; 0 on
  nuScenes): the bank pools the 5 frames each side's static returns
  (`~dynamic_mask`), voxel-sampled to one per 0.1 m cube as CPD's code does
  (`aggregate_voxel_m`; the frame's rows stay whole), and is judged on the
  frame's own rows. The bank takes 0.3 s of one core on a VLP-32C frame and
  1–3 s on a VLS-128 one (`--workers` splits the cores among chunks,
  `watod pipeline` runs one chunk at a time beside the GPU lane). When changing verification or
  confirmation, read `docs/research/lidar_verified_lifting.md`
  ("Parking lots"; FGR's segment and MS3D++'s detector evidence were tried
  there and removed).
- **detection_3d keeps every box, raw and in the world.** BEVFusion's 200
  boxes per frame, whatever the score or class, keyed on the frame's
  reference `sweep_id`, with `world_T_model` per frame: thresholds, the
  class map and the car's 2.5 m ego zone are proposal_generation's
  (`fusion_detector`). Vendor z is the box's centre (MIT's loader read
  nuScenes centres as bottoms), not the bottom its decoder implies; heading
  is directed. Frames are anchored on the canonical LiDAR; a frame without
  every configured camera within 200 ms is skipped and recorded as such.
  WATO uses all eight top cameras and only `lidar_cc`, with a native eight-view
  ONNX export and camera-count-aware CUDA binding. When changing sensors,
  exports or detector influence, read `docs/sensor_setup.md`; cached inputs
  must match and sensor changes require an ingest-through-refinement rerun.
- **Tracks are bag-level.** tracking tracks each chunk's fused rows, links
  each chunk's tracks to the next chunk's that agree in their shared span, and
  writes bag-level `tracks.parquet` + `track_summaries.parquet`. A linked
  track (`track_id` `<chunk_id>-<n>`, after its first chunk) has rows from each
  of its chunks, so a shared-span instant can have two rows; `owned` marks the
  one its chunk labels, consumers read only owned rows, and
  `tracks.per_instant` keeps one row per instant. A track's `motion_state`
  (moving / parked / unknown) is judged on the whole linked track, not by
  Step F's per-cluster `motion_score`, but with Step F's test
  (`wato_common.tracking.motion`, Chen et al.: moved further than its
  largest box side; a fixed distance reads a parked car's visible-face drift
  as motion), or by the track's detector boxes having travelled over 1 m
  (`src/tracking/README.md`); label_refinement refines it whole. With `confirmation` on (the default;
  needs `lifted.verification`), a track is kept only with enough confident
  instants — lidar_mos, a verified lift or a detector-only birth-scored box:
  vehicles 7, those that stayed within their own size 3 (also when their
  detector boxes moved), others 1 (MS3D++'s retroactive labelling) — or, for any
  class, with a detector box ≥ 0.3 in 10 instants, and then keeps its whole
  life; `track_confirmation.parquet` lists every judged track's evidence and
  decision. The detector boxes no fused row holds take part: from 0.3 up
  (`association.min_left_over_score`) they may continue or start a track and are
  confident but not confirming; below it they only fill frames a track missed
  (`gaps`, on by default), never confident. Both name a `fusion_detector`
  proposal. Who continues a track is one rule (`wato_tracking/places.py`, half a
  thing along and across), asked again by the re-link, the gaps and the second
  box on one thing: change it there, not per step, and read
  `src/tracking/README.md` and `docs/tracking_measurements.md` ("Half a thing")
  first.
  A confirmed vehicle that was within the detector's range at 7 instants or
  more (`confirmation.min_confident_vehicle`) goes when the detector had no box
  there at any instant (`false_vehicles`, on by default; fewer, or the detector
  didn't run: not judged); when changing it
  or the confirmation, read `src/tracking/README.md` and
  `docs/tracking_measurements.md` ("False vehicles"). Each `tracks.parquet` row
  carries
  that verdict (`confident`), and label_refinement takes a track's geometry
  only from those frames (`frames.confident_only`): an unverified lift is
  boxed on whatever its mask's frustum hit, often the fence or glass in front
  of a car; its row keeps the track's path.
- **Appearance is per masklet per image, compared by closest pair.**
  perception_2d writes `masklet_embeddings.npz` (unit-norm rows, with the
  model and pooling that made them), read only through
  `wato_common.artifacts.masklets.read_embeddings`; rows of different
  model or pooling don't compare. No stage reads the file, so perception_2d
  doesn't write it by default; `embed` does. When changing the descriptor, read
  the measurement behind it in `docs/perception_2d_measurements.md` ("Masklet
  descriptors"); a change needs `embed --force`.
- **Outputs are reused only if this run would make the same ones.** Each
  component records in its manifest (`made_from`) the parsed settings and input
  identities behind each part of its outputs, and checks them before skipping;
  a new setting that can't change an output goes in the component's
  `_UNRELATED`, and a new input in its `_recipe`. Upstream outputs are named by
  the run that made them, never by their manifest's hash: Step F rewrites
  lidar_preprocessing's manifest after its readers ran. A manifest
  that can't be saved fails the run (`ManifestWriteError`). Call `made_from.begin`
  before overwriting, so an interrupted remake is not taken for a finished one.
- **Sensor physics lives in `wato_common/sensor_model.py`** (profiles `vlp32c`,
  `vlp16`, `hdl32e`, `vls128`), never in YAML. It also holds each scanner's
  brightness curve onto the training scanner's scale (`AsTrained`), which
  detection_3d applies to its input (the VLS-128's is empty: measured, no
  help). The car's node passes every scanner through, so the two differ only
  on VLP-32C recordings, not on the VLS-128 the car carries now.
  A new scanner, or another unit of the same model, needs its curve measured
  first (`docs/detection_3d_measurements.md`, "LiDAR brightness") and
  label_refinement's noise checked on it (`./watod run label_refinement
  measure-noise`; `noise.wato.yaml` is the VLP-32C's, checked on the VLS-128).
  Rig geometry
  does live in YAML: lidar_preprocessing's
  `remove_close_m` drops the vehicle's own returns (the nuScenes devkit's
  `remove_close` square; 1.0 m on nuScenes, off on WATO) from every world sweep,
  so changing it means rerunning from lidar_preprocessing.

## Ingest

Details: `src/ingest/README.md`; measurements: `docs/ingest_measurements.md`.

- **Dataset-agnostic: a new recording needs only a new YAML.** Nothing in
  `wato_ingest` names a dataset, vehicle or topic (the `wato_` prefix is the
  repo namespace). A recording's quirk goes in its profile YAML or is rejected
  with a named error. Ingest validates topic types up front, detects the
  rosbag2 storage plugin, and stops rather than write artifacts that look
  complete but aren't.
- **Profiles.** `ingest.yaml` (nuScenes); `ingest.wato.yaml` (8 rectified pano
  cameras, only `lidar_cc`, eidos `liso/odometry_incremental`, `ego_frame:
  base_footprint`); `ingest.wato_6cam.yaml` = `ingest.wato.yaml` without
  `PANO_EE` / `PANO_WW` (`ring_road_corrected`, May 30 tests 2–3);
  `ingest.wato_no_lidar_nw.yaml` is a compatibility alias of `ingest.wato.yaml`; a test
  fails if any other value drifts. lidar_preprocessing's `.wato.yaml` pairs
  with them (`per_lidar`: `lidar_cc` vlp32c;
  `frame_sync.canonical_lidar: lidar_cc`; `header_stamp_at: sweep_end`, from the
  car's `timestamp_first_packet: false`, since WATO Velodyne `time` fields are
  all zero and deskew synthesizes times from azimuth). **From 2026-11-24 the
  car's `lidar_cc` is a Velodyne VLS-128** (128 rings, 10 Hz, ~240k points a
  cloud, real per-point `time`, 20 Hz cameras): `--profile wato_vls128` takes
  `lidar_preprocessing.wato_vls128.yaml` (`vls128` and the Patchwork authors'
  128-beam Patchwork++ values, `uprightness_thr` 0.707 where the car's 0.101
  passed walls as ground; the `.wato` file otherwise, a test fails on any
  other drift) and `detection_3d.wato_vls128.yaml` (every
  4th ring of five sweeps: two whole ones pass BEVFusion's 300k point budget,
  and from one it sees no movement), and `ingest.wato.yaml` and
  every other stage's `.wato` config through the prefix fallback.
  `docs/lidar_preprocessing_measurements.md` ("VLS-128") has what was
  measured; the `.wato` values it inherits are unmeasured on this sensor. The
  recording's `/tf_static` already carries `calibration_rotfix_v2`, so ingest
  takes the bag's calibration, never `--calibration` v2. v2's angles are off by
  up to 2.8° (July 7 uses v3): measure such a recording with `./watod run
  semantic_lifting camera-angles`, which changes nothing and writes a candidate
  file (`src/semantic_lifting/README.md`, "Check camera angles"). So does
  `perception_2d.wato.yaml` = `perception_2d.yaml` + the rig's per-camera
  `ego_mask` polygons (roof rack, hood, antenna) + `detection.backend: sam3`
  (a test fails on any other drift): without the mask the rack is tracked as
  a truck. `./watod run perception_2d
  ego-mask` drafts a new rig's polygons from a run without them and, after a
  run with them, reports body masklets they miss.
- **WATO LiDAR: ingest only `/lidar_cc/velodyne_points`**:
  classify's ray traversal assumes one sensor origin per sweep, and merged
  clouds leak static structure into `dynamic_map.npz`.
- **Pose source: dense and smooth.** `pose_requirements` aborts a chunk whose
  pose span is under `min_dense_fraction` covered by samples ≤ `max_bracket_ms`
  apart, and marks gaps and jumps in `poses.parquet` (`interval_drop_reason`);
  nothing inside them gets a valid pose. Passing is necessary, not sufficient.
  Use eidos `liso/odometry_incremental` (odom frame; per-scan, stamped at the
  scan; only as dense as the recorded `lidar_cc` scans —
  `recording_20261004_185825_1` aborts). Not `liso/odometry`: the same poses in
  the map frame, which step whenever iSAM2 corrects the map (19 times, up to
  4.7 m, on July 7), leaving each side in its own world. It is
  `topics.pose_corrected`, only compared with `topics.pose` to record the
  corrections (manifest `pose_check`); a bag with only it is refused, one with
  nothing to compare warns. The odom frame drifts, so a place revisited minutes
  later doesn't line up. A stream recorded level (roll and pitch exactly 0:
  nuScenes' `/odom`) takes its lean from the full poses on `topics.pose_lean`
  (`/tf` there) or is refused; chunks ingested without it lie in a level world
  and need a rerun from ingest. A pose topic change is a new world frame: ingest a
  labelled bag under a new `--bag-id` and convert its labels with
  `src/ingest/scripts/convert_labels.py` (`src/ingest/README.md`). Not
  `slam/odometry` (newest-keyframe pose: one per 5 m on eidos main; on
  `ring_road_corrected`, LISO poses stamped 244–450 ms late, uncorrectable by a
  shift). Not `/novatel/oem7/odom` (~2° attitude bias vs the LiDAR, mount vs INS
  undetermined; no profile ships). Never `/tf` as the pose (eidos_transform stamps it with
  wall-clock time). A bag without eidos topics: run
  `wato_monorepo/tools/eidos_offline_to_bag.sh` and ingest the
  `<bag>_with_eidos.mcap` it writes.
- **Calibration** comes from the bag (each camera's `info` topic, the first
  PointCloud2 per LiDAR, a BFS over the TF topic) or `--calibration <file>`;
  `require_complete()` aborts on a sensor without intrinsics or extrinsics.
  WATO records the rectify node's output (JPEG `image_rect_compressed` on most
  recordings; raw bgr8 `image_rect` on Feb 15 / Mar 9 — repoint the image
  topics), described by `CameraInfo.P[:3,:3]` with no distortion, so those
  cameras are `rectified: true` and ingest writes `K = P[:3,:3]`,
  `distortion = []` (raw CameraInfo kept). Projection and inverse rays use
  `CameraCalibration.model`, including full K and the stored image's lens
  model. When changing projection, depth anchors, SLF rays or image geometry,
  follow `docs/camera_geometry_contract.md` for supported models and image
  normalization constraints. Accepted SLF boxes use the fitter's evaluated
  positions and headings for every frame without another smoothing pass.
- **Before ingest, `validate-bag` / `trim-bag`.** Judged on log time. trim-bag
  uses the pinned `mcap` CLI (rosbag2's writer would empty custom-type schemas)
  and writes to `data/bags/trimmed/`; with `data/bags/debug/` the only
  read-write mounts under `/data/bags`. One-shot eidos topics must be passed as
  `--static-topic`, or there is no common window.
- **`debug-bag` (ingest) merges the bag's boxes into a copy of the source bag**
  as `visualization_msgs/MarkerArray` topics (`/wato_world/proposals/<provenance>`,
  `/wato_world/tracks`, `/wato_world/refined_labels`,
  `/wato_world/gt_boxes/<source>`: the annotator's after `export-labels`), in the ego frame at
  each frame's reference time (the bag has no usable TF for the pipeline's
  world frame); each instant from the chunk that owns it, or one `--chunk`
  over its decoded window. `--masks` / `--depth` add perception_2d's masklets
  and depth drawn per camera image (`/wato_world/{masks,depth}/<cam>`, JPEG
  `CompressedImage`), stamped with the source image's header stamp, log time
  and `frame_id`. `src/ingest/README.md`.
- **`annotate` (ingest) is the ground-truth labeller**: a browser tool laid
  out after SUSTechPOINTS (`wato_ingest.annotate`; `watod run` publishes its
  port on the host's loopback). It opens one chunk with the refined labels as
  drafts to accept, fix or reject, and detector boxes / fused proposals no
  label covers as possible misses; only the frames the chunk owns are
  editable. Its label store is `<bag>/labelling/annotator/<chunk>/labels.json`
  (world frame), which refuses a chunk whose frames changed. Export
  (`export-labels`) writes done frames as source `annotator`: each done frame
  is a labelled instant (`gt_instants.parquet`, so an empty one still scores
  false positives), with visibility, unsure (ignored in scoring) and ignore
  regions (predictions centred inside aren't scored), all in `gt_boxes`.
  Accepting a draft unchanged makes the pipeline's box its own ground truth.
  With a login — `--teleport-jwks` (Teleport app access: its signed JWT is
  verified, the user is the GitHub login, reviewers hold the `eve-reviewer`
  role, no admins) or `--user-header` (a login proxy's header, trusted as
  sent; the port must be reachable only through the proxy; roles in
  `--users`) — several people label one chunk: each
  object has an owner, annotators change only theirs or unclaimed ones
  (changing one claims it) and no box in a done frame, only reviewers /
  admins (`--users`) mark frames done, the server enforces it (store v2,
  `owner` / `by`, every change in `edits.jsonl`) and pages poll each other's
  changes; the page's export is then off. Object ids come from the server.
  The team's instance runs on WATcloud's cluster (namespace `eve`, Teleport
  app `wato-annotate`) from `deploy/annotator/` (manifests, chunk upload,
  label backups to the gitignored `data/annotator_backups/`, release steps);
  while it serves a chunk, its store is the one people edit.

## CI / ghcr

Three workflows: `build_base_images.yml` (pushes `base:cpu-ubuntu24.04` and
`base:cuda12.8.1-cudnn-runtime-ubuntu24.04` to ghcr, on pushes to main touching
`docker/base/**` or `workflow_dispatch`), `build_and_test.yml` (builds each
component against the published bases and runs pytest, on PRs and main; fails
with `not found` / `403` until the bases exist), `pre-commit.yml`.

First-time setup: Repo Settings → Actions → Workflow permissions = "Read and
write"; the workflows must be on `main`; run build-base-images manually and wait
for both cpu and cuda jobs to log `pushing manifest for
ghcr.io/watonomous/wato_world/base:...`. The `org.opencontainers.image.source`
label links the package to the repo; on 403s, republish the bases, or make the
package public / grant the repo read access.

- `${{ github.repository }}` keeps case (`WATonomous/wato_world`) and ghcr tags
  must be lowercase: keep the workflow's `tr '[:upper:]' '[:lower:]'` step.
- `build_and_test.yml` needs `docker/login-action` before build-push even for
  public packages (buildx tries an anonymous token first, which ghcr 403s for
  org packages).
- 403 = unauthenticated or no such package; `not found` while authenticated =
  never published.
- Ubuntu 24.04 ships Python 3.12; the bases use unpinned `python3`.
- `watod build` pulls bases and never builds them, like the monorepo;
  `watod build-base` (`--build-arg GENERIC_IMAGE=...`) is only a fallback.
- Check: `docker pull ghcr.io/watonomous/wato_world/base:cpu-ubuntu24.04`.
  Private packages: `echo $GH_PAT | docker login ghcr.io -u <user>
  --password-stdin` (PAT scope `read:packages`).

## Reproducibility — pinning and provenance

The output is training data: a rebuild that silently resolves a different
dependency set, model revision or base image is a different labeler, and its
labels aren't comparable.

| Surface | Where | Mechanism |
|---|---|---|
| Python deps | `docker/requirements/{ingest,lidar_preprocessing,perception_2d,semantic_lifting,detection_3d,proposal_generation,tracking,label_refinement}.txt` | exact `==` for the full transitive closure, installed `--no-deps` |
| `sam2`, `sam3` | `docker/perception_2d.Dockerfile` | `ARG SAM2_COMMIT`, `ARG SAM3_COMMIT` (no PyPI release); manifests read the installed packages' commits back, so there is no second pin |
| Model weights | `src/perception_2d/src/wato_perception_2d/model_registry.py` | HF `revision=`, torch.hub `repo:<sha>`, raw `.pt` from an HF commit loaded by path |
| Component bases | `docker/{ingest,lidar_preprocessing,perception_2d,semantic_lifting,detection_3d,proposal_generation,tracking,label_refinement}.Dockerfile` | `base:<tag>@sha256:...` |
| BEVFusion runtime | `docker/detection_3d.Dockerfile` | `ARG WATO_CUDA_BEVFUSION_COMMIT`, `PYBIND11_COMMIT`, `TENSORRT_VERSION` + exact apt versions; `CUDASM` |
| BEVFusion model | `src/detection_3d/config/detection_3d*.yaml` | `model.sha256` per ONNX file; engines rebuilt per (files, TensorRT, GPU) |
| Upstream bases | `docker/base/inject_*.Dockerfile` | `ubuntu` / `nvcr.io` by digest, `ARG UV_VERSION` |
| `mcap` CLI | `docker/ingest.Dockerfile` | `ARG MCAP_CLI_VERSION` + `MCAP_CLI_SHA256` |

Unpinned: ingest's ROS 2 Jazzy apt packages (no apt lockfile;
noted in `docker/requirements/ingest.txt`).

**Lockfiles are generated.** Change the intent in the component Dockerfile,
build its deps stage, re-freeze, and commit both together:

```bash
docker run --rm --entrypoint uv \
    ghcr.io/watonomous/wato_world/<component>:deps_<tag> pip freeze --system \
    | grep -v '^Using Python'
```

Verify a lock still reproduces by diffing that output, sorted, against
`sort docker/requirements/<c>.txt | grep -v '^#'`. perception_2d and
label_refinement (torch) need `--index-strategy unsafe-first-match`:
`download.pytorch.org/whl/cu128` mirrors common packages at its own versions,
and uv's default then refuses PyPI. Adding a dependency, resolve it with the
current lock as constraints (`-c`) so nothing already pinned moves.

**Provenance** (`wato_common/`): `provenance.py` reads `WATO_GIT_COMMIT`,
`WATO_GIT_DIRTY`, `WATO_BUILD_TIME`, `WATO_BASE_IMAGE` and the hash of
`/opt/watonomous/requirements.lock.txt`; `manifest.py` writes one manifest per
(bag, chunk) per component with content-hashed inputs (> 64 MB: size + mtime);
what decides whether outputs are reused is its `made_from`. ingest writes `manifest.json`;
lidar_preprocessing, perception_2d, semantic_lifting, detection_3d,
proposal_generation, tracking and label_refinement write
`manifest_<component>.json` (semantic_lifting, detection_3d and
proposal_generation hash their upstreams' manifests in place of their
per-sweep files; detection_3d also records its model files' hashes, TensorRT,
GPU and fork commit; tracking's and label_refinement's outputs are
bag-level, so each chunk's manifest names the same files).

- `WATO_GIT_COMMIT` is baked in at build time (`watod-setup-env.sh` →
  `modules/.env` → build arg): deploy images have no `.git`.
- `ARG BASE_IMAGE` is global; re-declare it inside the `dependencies` stage or
  `ENV WATO_BASE_IMAGE=${BASE_IMAGE}` expands to empty.
- Build `_source` profiles before the runtime profile: one `docker compose
  build` runs them in parallel and ships stale code. `watod build` orders them.

Known drift frozen into the locks, to fix as separate testable changes:
perception_2d declares `numpy<2` but ships 2.5.3; perception_2d has both
`opencv-python` and `opencv-python-headless`; `depth-anything-v2` pulls in
gradio, fastapi, uvicorn, starlette.

## Pre-commit gotchas

- `PermissionError: '.codex'`: a deleted file still in the index — `git rm .codex`.
- F821 `Undefined name 'reader'` in `rosbag_reader.py` comes from a `del reader`
  in the contextmanager's `finally`; leave the cleanup to refcounting.

## Removed on purpose

Postgres / any database (`psycopg`, `sqlalchemy`, `PG_DSN`, `PG_PORT`,
`docker-compose.infra.yaml` references are stale; the table shapes are
`wato_common.schemas`), `watod bag` / `watod-bag.sh`,
`watod_completion.bash` (port it from the monorepo if wanted),
`watod-config.local.sh.example`. MF-MOS, with `--seg mos|union`, `union/` and
torch/CUDA in the lidar_preprocessing image: Step B is the AW classifier, CPU
only, and bit 3 of Step F's `source_bits` stays unused.
The `traffic_cone` / `barrier` classes: no detector tried finds cones or
barriers on WATO (`docs/perception_2d_measurements.md`), and a class never
detected is labelled absent everywhere.
The `camera_calibration` component (per-bag Koide NID extrinsic fits, the
correspondence picker, `wato_common.artifacts.calibration_refinement` and every
consumer's `calibration_source: recorded|validated`): its WATO fits were
unstable and never qualified. Every stage reads ingest's `calibration.json`;
a corrected calibration enters through `ingest --calibration <file>`.
