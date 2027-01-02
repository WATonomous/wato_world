# ingest

Reads a rosbag2 recording once and writes everything downstream needs —
images, LiDAR sweeps, ego poses, calibration, and the `frame_index` that aligns
them — under `data/artifacts/raw/<bag_id>/`. Nothing downstream touches ROS or
the bag.

## Running

```bash
watod run ingest /data/bags/<bag> --config /ws/src/ingest/config/ingest.wato.yaml
watod run ingest /data/bags/<bag> --chunk 0003          # one chunk
watod run ingest validate-bag /data/bags/<bag>.mcap --config <profile> --static-topic /tf_static
watod run ingest trim-bag /data/bags/<bag>.mcap --static-topic /tf_static
watod run ingest annotate --bag <bag_id> --chunk 0005 --canonical-lidar lidar_cc   # label ground truth
watod run ingest export-labels --bag <bag_id>
watod test ingest
```

`--config` defaults to `ingest.yaml` (nuScenes). `--calibration <file.json>`
replaces calibration from the bag. A chunk is done when its `manifest.json`
exists (the last file its ingest writes): a bag whose every chunk is done is
skipped before anything is written, so a re-run can't replace an authored
calibration with the bag's; otherwise only the missing chunks are decoded.
Completed chunks must match the requested camera image, LiDAR and pose topics,
the other settings (`quality_thresholds` aside: its tags are for a person), the
recording's size and an authored `--calibration`; anything changed or
unrecorded raises before anything is reused ("Reusing outputs" in the root
README). `--force`
re-ingests; sensor changes require regenerating every downstream stage
(`watod pipeline --force ingest`). Individual steps can be rerun with
`python -m wato_ingest <cmd>`: `inspect-bag`, `register`,
`freeze-calibration`, `split`, `decode-chunk`, `build-frame-index`, `quality`,
`manifest`.

| Profile | `topics.pose` | `ego_frame` | Use for |
|---|---|---|---|
| `ingest.yaml` | `/odom` | `base_link` | nuScenes (default) |
| `ingest.wato.yaml` | `/world_modeling/liso/odometry_incremental` | `base_footprint` | Eight top pano cameras and only `lidar_cc`; lower cameras and corner LiDARs are excluded. |
| `ingest.wato_6cam.yaml` | same | same | WATO recordings without `camera_pano_ee` / `camera_pano_ww` (May 30 ring-road tests 2–3, `ring_road_corrected`). Must otherwise match `ingest.wato.yaml`; a test checks it. |
| `ingest.wato_no_lidar_nw.yaml` | same | same | Compatibility alias of `ingest.wato.yaml`; both select only `lidar_cc`. |

Recordings from 2026-11-24 (`lidar_cc` a VLS-128 at ~9.6 Hz, cameras 20 Hz) use
`ingest.wato.yaml` unchanged: its topics are the same, `max_cam_offset_ms` still
admits the nearest camera (at most ~26 ms from a sweep at 20 Hz), and ingest
keeps the per-point `time` field the VLS-128 now fills in.

## Outputs

Under `data/artifacts/raw/<bag_id>/`:

| Artifact | Contents |
|---|---|
| `bag_meta.json` | Source path, duration, per-topic counts and types, detected storage plugin |
| `calibration.json` | Per-bag calibration (format: `wato_common.artifacts.calibration`) |
| `chunks/index.parquet` | Virtual chunk windows: nominal `t_start_ns` / `t_end_ns` and the decoded `t_overlap_start_ns` / `t_overlap_end_ns` |
| `chunks/<chunk_id>/camera_frames.parquet` | One row per decoded image |
| `chunks/<chunk_id>/lidar_sweeps.parquet` | One row per sweep `.npz` (format: `wato_common.artifacts.lidar_sweeps`) |
| `chunks/<chunk_id>/poses.parquet` | Pose samples over the chunk window ± (`max_bracket_ms` + 1 s), each with `interval_drop_reason` for the stretch to the next sample |
| `chunks/<chunk_id>/frame_index.parquet` | One row per (LiDAR sweep, camera): nearest image + whether the sweep's time has a trusted pose (format: `wato_common.artifacts.frame_index`) |
| `chunks/<chunk_id>/quality.json` | Per-chunk metrics and tags |
| `chunks/<chunk_id>/manifest.json` | Provenance, hashed inputs, outputs |

Contracts every consumer relies on:

- **`sweep_id` is one counter per chunk across all LiDARs** (record order), so
  `(bag_id, chunk_id, sweep_id)` names one sweep on a multi-LiDAR rig.
- **Neighbouring chunks share 3 × `chunk_overlap_seconds` of data** (6 s at
  the defaults). Nominal windows start `chunk_seconds - chunk_overlap_seconds`
  apart, and each chunk is decoded over its nominal window widened by
  `chunk_overlap_seconds` on both sides (`t_overlap_*`). An image or sweep in
  the shared span is in both chunks under different `camera_seq` / `sweep_id`
  (each restarts at 0 per chunk): match it across chunks by
  `(cam_id, camera_timestamp_ns)` / `(lidar_id, reference_timestamp_ns)`.
  `tracking` stitches across the span (`src/tracking/README.md`).
- **`frame_index` repeats an image once per sweep it is nearest to** (~4.9× on
  the 3-LiDAR WATO rig). Consumers read it through
  `wato_common.artifacts.frame_index.FrameIndex`, which hands out each image
  once with its `sweep_ids` and the pose at the image's own time; it stores no
  pose itself.

## Ingesting a new bag

Ingest has no per-dataset code: a new recording needs only a new YAML (copy
`config/ingest.yaml`).

1. `python -m wato_ingest inspect-bag --bag <bag>` lists topics and types.
2. Fill in `topics`. Logical names (left) become artifact paths; the right
   side is the bag topic.

   | Config key | Message type |
   |---|---|
   | `cameras.<cam>.image` | `sensor_msgs/CompressedImage` (JPEG/PNG, stored verbatim), or `sensor_msgs/Image` in `rgb8`, `bgr8`, `rgba8`, `bgra8`, `mono8` (stored as PNG) |
   | `cameras.<cam>.info` | `sensor_msgs/CameraInfo` |
   | `lidars.<lidar>` | `sensor_msgs/PointCloud2` with `x`, `y`, `z`; `intensity`, `ring` and a per-point time field (`t`, `time`, `timestamp`, `time_stamp`, `t_offset_us`) are kept when present. One topic per physical LiDAR, never a merged cloud. |
   | `pose` | `nav_msgs/Odometry`, `geometry_msgs/PoseStamped` or `geometry_msgs/PoseWithCovarianceStamped` |
   | `pose_lean` | `tf2_msgs/TFMessage`; only for a `pose` recorded with roll and pitch 0 (see [Poses](#poses)) |
   | `tf_static` | `tf2_msgs/TFMessage` (`/tf_static`; nuScenes uses `/tf`) |

   `info` and `tf_static` only feed calibration; omit them with
   `--calibration <file>`. Set `cameras.<cam>.rectified: true` for an
   `image_rect*` topic (see [Calibration](#calibration)).
3. Set `ego_frame` to the frame the pose describes (an Odometry's
   `child_frame_id`).
4. Leave `pose_requirements` alone unless the vehicle exceeds
   `max_speed_mps` (30 m/s).

The storage plugin (mcap/sqlite3) is detected; `storage_id` only forces one.

Ingest stops with a named error rather than writing artifacts that look
complete but aren't:

| Problem | Where it stops |
|---|---|
| A configured topic is missing or has a type not in the table | before decoding (`inputs/topics.py`) |
| A camera or LiDAR has no intrinsics or no transform from `ego_frame` | after calibration (`calibration.require_complete`) |
| An image is not JPEG/PNG or uses another raw encoding (Bayer, 16-bit, YUV) | at the first such image (`decoders/cameras.py`) |
| The pose stream is too sparse, or its `child_frame_id` isn't `ego_frame` | per chunk, before images and LiDAR (`decoders/poses.py`) |

It can't check whether different sensors' stamps share one clock, whether
pose stamps are measurement times, or the unit of a LiDAR's per-point time
field (that is lidar_preprocessing's `point_time_unit` / `header_stamp_at`).

## Preparing a bag: `validate-bag` and `trim-bag`

Ingest only checks that topics exist. A camera that started 14 s late, or a
recorder dropout, shows up later as `valid_camera=False` rows. These two
commands catch that first. Both judge every topic on **log (record) time**.

`--static-topic` names a topic that can't span a window (`/tf_static`, and the
one-shot eidos `slam/odometry`, `slam/pose`, `liso/submap` messages); it is
excluded from gaps, coverage and the window. Nothing is exempt automatically:
leave a one-shot topic unnamed and there is no common window.

**`validate-bag`** prints, per topic, coverage (first/last time, rate, time
missing at either end), gaps (consecutive messages more than `--gap-factor` ×
the median period apart, default 1.5), header − log skew, image ↔
`camera_info` pairing, unresolved extrinsics for the profile's sensors, and the
same topic/type check `run` does. It exits 1 on a profile mismatch, an
unresolved profile sensor frame, or no common window. Bursty topics (`/tf`,
`/novatel/oem7/oem7raw`) report thousands of gaps; read that as irregular, not
dropped.

**`trim-bag`** writes `data/bags/trimmed/<bag>_trimmed.mcap` (or `--out`;
`--overwrite` to replace), keeping non-static topics inside [latest first
message, earliest last message] and static topics whole at their original log
time. It copies with the pinned `mcap` CLI, not rosbag2, whose writer would
empty custom-type schemas, and checks every topic's message count before the
output takes its final name. MCAP only. `data/bags/trimmed/` and
`data/bags/debug/` are the read-write mounts under `/data/bags`.
Re-validating a trimmed bag shows a slightly narrower window (1 Hz topics);
don't trim again.

## Debugging: `debug-bag`

Copies the source bag (`bag_meta.json`'s `source_path`, or `--source`) with
the bag's boxes added, so Foxglove or RViz shows each box over the LiDAR
returns and images it came from:

```bash
./watod run ingest debug-bag --bag <bag_id> [--chunk <chunk_id>] [--masks] [--depth] [--overwrite]
```

- **Topics**, `visualization_msgs/MarkerArray`, one per layer that exists:
  `/wato_world/proposals/<provenance>` (`lidar_mos`, `lifted`, `fused`;
  coloured by class), `/wato_world/tracks` (tracking's boxes as proposed,
  coloured per track id, so a fragmented object changes colour) and
  `/wato_world/refined_labels` (label_refinement's boxes, coloured by class,
  with an arrow where the heading has a front) and
  `/wato_world/gt_boxes/<source>` (imported ground truth, e.g. the
  annotator's after `export-labels`: coloured by class, ignore regions grey,
  an arrow at the front; each box at the frame with its timestamp, so only
  labels on the pipeline's frames are drawn). One message per frame and
  layer: a DELETEALL per namespace, then a translucent CUBE (`boxes`) and a
  label (`labels`: class, score, what backs the box; the track id and motion
  state for tracks and refined labels; instance, class, motion state,
  visibility and `unsure` for ground truth) per box. A layer with no box in a frame
  still gets a message, which clears the previous frame's.
- **Camera layers** (opt-in), `sensor_msgs/CompressedImage` JPEGs, one per
  camera image ingest decoded, `<cam>` the cam_id in lower case:
  `--masks` → `/wato_world/masks/<cam>`, the camera image with
  perception_2d's masklets tinted in a colour per masklet id (an id switch
  changes colour), outlined and labelled `<class> <masklet_id> <score>`;
  `--depth` → `/wato_world/depth/<cam>`, perception_2d's metric depth on a
  fixed 1–100 m log scale (turbo: red near, blue far and beyond; black = no
  measurement) with the frame's fit status, inliers / anchors and RMSE. Each
  carries its source image's header stamp, log time and `frame_id`, so it
  plays in lockstep with `/camera_*/image_rect_compressed` and pairs with the
  same `camera_info`. Every image gets one (a frame without depth is black,
  "no depth"), so nothing stale stays on screen. Rendered, not raw: Foxglove's
  image panel can't layer one image over another, and raw full-resolution
  depth would add tens of GB to a whole bag; the values stay in the
  artifacts. `--workers` (default 16) processes draw them; the whole
  `sensors_2026_07_07-23_01_24_2` bag (49k images per layer) took 28 min with
  24 workers and `--compression zstd`, and came out 12 GB larger (30 GB).
- **Frame and time.** Boxes are in the ego frame (`calibration.json`'s
  `ego_frame`), at the frame's reference time with the pose interpolated there;
  log time = header stamp = that time. Set the display frame to the ego frame:
  the bag has no usable TF for the pipeline's world frame (WATO's `/tf` is
  stamped with wall-clock time, nuScenes' is 2 Hz). A frame with no valid pose
  is published empty.
- **Which boxes.** The whole bag, each instant from the chunk that owns it
  (`wato_common.chunk_spans`; tracks' and refined labels' `owned` rows), as the
  evals score it; an image by its header stamp, so masklet ids and colours
  change at a chunk seam. `--chunk`: that chunk's rows and images over its
  whole decoded window, the source cut to that window, and `--static-topic`
  copied whole as in `trim-bag` (it stretches the timeline to the source's;
  WATO republishes `/tf_static` at 1 Hz, so the window has it).
- **Output.** `data/bags/debug/<bag>[_<chunk>]_debug.mcap` (or `--out`). As
  `trim-bag`, copies go through the pinned `mcap` CLI, so the source's
  custom-type schemas survive; only the new topics are written by rosbag2, and
  their metadata record is dropped so the output carries the source's. A whole
  WATO bag is copied whole (18 GB); one chunk is ~2.5 GB.

## Calibration

Built from the bag unless `--calibration` is given:

- **Intrinsics** from the first `CameraInfo` per camera. `K` / `distortion`
  always describe the images ingest wrote: `CameraInfo.K` / `D` for a raw
  topic; `CameraInfo.P[:3, :3]` and no distortion for a `rectified: true`
  camera (WATO's `image_rect*` topics — K / D describe the raw sensor image,
  and P's focal length is ~2% lower). A rectified camera with unset `P`, a
  stereo baseline, or a non-identity `R` is refused. The raw CameraInfo is kept
  under `camera_info`.
  Nontrivial CameraInfo binning/ROI is refused until an authored calibration
  describes the stored images. Supported raw lens models and image-size
  checks are in the [camera contract](../../docs/camera_geometry_contract.md).
- **LiDAR frame_id** from the first PointCloud2 per LiDAR.
- **Extrinsics** by a BFS over the `tf_static` topic from `ego_frame` to each
  sensor frame, in either edge direction, composing multi-hop chains.

`require_complete` then stops ingest unless every camera has `ego_T_cam` and
every LiDAR has `ego_T_lidar`. An authored file is parsed by the same reader
and rejected, naming the field, if it lacks one. Camera intrinsics, rigid
extrinsics and declared lens models are validated before image processing.

## Poses

Every pose in the pipeline — a sweep's, a deskewed point's, a camera frame's —
is interpolated (linear translation, SLERP rotation) between the two samples of
the car's path around it, through `wato_common.pose_lookup`, at that
datum's own timestamp. That path is `poses.parquet`, as recorded, or, on our car's
recordings, `poses_laser.parquet`: the same samples, corrected by
lidar_preprocessing's `laser-path`, with ingest's verdicts. Constant velocity is assumed in between, so the stream
must be dense and smooth. Ingest applies the rules once, when it writes
`poses.parquet`, and records a verdict for each stretch between samples; every
component honours those verdicts.

| Rule (`pose_requirements`) | Level | Default | On violation |
|---|---|---|---|
| `min_dense_fraction` | chunk | 0.9 | Share of the pose span lying between samples ≤ `max_bracket_ms` apart. Below it ingest **aborts** with `PoseRequirementError`. Coverage, not median spacing, so a bursty stream can't pass. |
| `max_bracket_ms` | stretch | 250 ms | Stretch marked `pose_gap_<ms>ms`; nothing inside gets a valid pose. At 200–250 ms a point 30 m away moves ~11 cm p95. |
| `max_speed_mps` | stretch | 30 m/s | Implied speed above it is a jump (loop closure, INS reset): `pose_jump_<mps>mps`. Measured over ≥ 50 ms, since stamps jitter by milliseconds. Raise for highway data. |

Two structural checks in `decoders/poses.py`:

- **An Odometry's `child_frame_id` must equal `ego_frame`**, or ingest aborts
  (a mismatch on WATO, `base_footprint` vs `base_link`, offsets every point by
  1.76 m). Pose messages name no body frame and are taken on trust.
- **Held positions are dropped**: a sample repeating the previous position
  bit-for-bit while its twist says > 0.5 m/s is an old fix under a new stamp
  (NovAtel: 100 Hz messages, 50 Hz position).

Poses are never extrapolated, so time before the first sample (SLAM not yet
converged) has no pose.

**Lean.** A recording may publish poses flattened to the ground plane. nuScenes'
`/odom` has the car's x, y and yaw at 50 Hz but roll and pitch of exactly 0, and
z 0. The car leans up to 3.7° there, which puts a return 30 m away up to 2 m too
high or low, and as the lean changes a parked car climbs and sinks in the world.

- `topics.pose_lean` names a TF topic with the full poses of `ego_frame`
  (nuScenes: `/tf`, `map` → `base_link`, at the annotated samples, 2 Hz). Each
  pose keeps its x, y, z and yaw and takes its lean, the full rotation without
  its yaw, SLERPed between the two full poses around it.
- Ingest **aborts** when the two streams differ in x, y or yaw at a full pose
  (> 3 cm or 0.05°: they aren't the same poses), and when a pose has no full
  pose on either side within `max_lean_bracket_ms`.
- A stream with roll and pitch exactly 0 in every message and no `pose_lean` is
  **refused**; one with a lean of its own refuses `pose_lean`.
- z stays the stream's. The climb is lost; on nuScenes, whose maps are flat,
  adding it back from the pitch hardly helps.
- Chunks ingested before `pose_lean` lie in a level world: ingest nuScenes scenes
  again, from ingest on.

**Steps.** A SLAM back end that corrects its map (GNSS, loop closure) moves the
pose without the car moving, and everything on either side of the step is then
in two different worlds: the static map, the ground grid, tracks and labels.
`max_speed_mps` can't find these. A 1.4 m step between two scans 50 ms apart
is under 30 m/s; on the July 7 recording it caught 10 of 19. So:

- `topics.pose` names the stream the corrections don't move (REP 105's *odom*
  frame).
- `topics.pose_corrected` names the same poses with the corrections. It is
  never used as a pose. Ingest compares the two streams' motion between every
  two shared stamps, and each disagreement is one correction, recorded in the
  chunk's `manifest.json` (`pose_check`).
- A bag with only the corrected stream is **refused**, with what to do about
  it. A bag or profile with nothing to compare (nuScenes) is ingested, with a
  warning that its poses were not checked and `pose_check.corrections: null`.
- `max_speed_mps` stays: it is all an unchecked stream has, and it catches a
  source that resets.

The price is drift: nothing pulls the odom frame back, so a place revisited
minutes later doesn't line up with itself. Anything that pools over the bag
(the static map, IWU, the ground grid, one box per parked car) is only as good
as the drift between the passes it pools. World coordinates are not map
coordinates: don't overlay them on an HD map or compare them across bags.

**Changing `topics.pose` changes the world frame**, so chunks posed by
different topics are never mixed, and a bag that has labels can't be re-ingested
in place under another pose topic, `--force` or not. Ingest it under a new
`--bag-id` and convert the labels ("Ground truth" below).

**Which topic.** Passing the checks is necessary, not sufficient — they can't
see a mis-stamped or attitude-biased stream. Measurements:
[docs/ingest_measurements.md](../../docs/ingest_measurements.md).

- `liso/odometry_incremental` (eidos front end, one pose per matched
  `lidar_cc` scan, stamped at the scan) is what `ingest.wato.yaml` reads. It is
  only as dense as the recorded scans: `recording_20261004_185825_1` dropped
  scans and aborts.
- `liso/odometry` is the same poses in the map frame, with every iSAM2
  correction applied as a step (0.57-4.72 m on July 7): `pose_corrected`.
- `slam/odometry` is the back end's newest-keyframe pose: one per 5 m on eidos
  `main` (aborts); on `ring_road_corrected` it is LISO poses stamped 244–450 ms
  late, which no constant shift corrects.
- `/novatel/oem7/odom` is not validated for labeling (~2° attitude bias vs the
  LiDAR; mount vs INS error undetermined). No profile ships for it.
- `/tf` is never read as `topics.pose`: eidos_transform stamps it with wall-clock
  time. As `pose_lean` it is checked against the pose stream first.
- A bag without eidos topics: run `wato_monorepo/tools/eidos_offline_to_bag.sh`
  and ingest the `<bag>_with_eidos.mcap` it writes.

## Frame validity

Ingest never deletes `frame_index` rows; it flags them, with a reason, and
downstream decides. Two independent flags:

- **`valid_camera`** / `camera_drop_reason`: `no_camera_frames_for_camera`
  (none in the chunk), or `offset_<N>ms_exceeds_threshold` (nearest image
  farther than `max_cam_offset_ms`; the image is still recorded).
- **`valid_pose`** / `pose_drop_reason`: `no_pose_samples`,
  `outside_pose_span`, `pose_gap_<ms>ms`, `pose_jump_<mps>mps`, for the
  sweep's time. The same reasons apply when `FrameIndex` looks up a camera
  frame's pose (`world_T_ego` None) and when lidar_preprocessing checks a
  sweep's.

`quality.json` rolls them into tags: `POSE_MISSING` (pose-valid fraction below
`min_pose_availability`), `POSE_JUMPS`, `CAMERA_DROPS`, `STATIONARY`,
`LOW_LIGHT`, `LOW_LIDAR_POINTS`, with pose density and per-reason sweep counts.
The first chunk of a bag is often `STATIONARY` + `POSE_MISSING` (idling while
SLAM converges).

## Code layout

`pipeline.py` sequences; `cli.py` parses options and prints. Bag-level
validation and discovery go in `inputs/`, message decoding in `decoders/`,
tables derived from decoded artifacts in `artifacts/`.

## Ground truth (evaluation only)

The annotator (below) and the scripts under `scripts/` write labels into
`gt_boxes.parquet` (`wato_common.artifacts.gt_boxes`), which only evaluation
reads. Each object's parked / moving state is judged from its boxes over time
(`wato_common.eval.motion`) unless its labeller set it.

### The annotator: `annotate`

A browser tool for labelling one chunk's 3D boxes, laid out after
SUSTechPOINTS: the frame's LiDAR in 3D, top / side / rear views of the
selected box to edit it, the eight camera images with every box projected, an
object list, an inspector and a timeline. It reads the chunk's artifacts in
place (no export step) and starts from the pipeline's labels:

- **Drafts.** On first open, `refined_labels.parquet`'s rows that the chunk
  owns become draft boxes, one object per track (`--no-drafts` starts blank).
  Accept them, fix them (which makes them edited), or reject them as false
  detections, per frame or for the whole track; fix ID switches by moving
  frames to another object, splitting or merging.
- **Possible misses.** Detector boxes (`detections_3d`, above a score slider)
  and fused proposals that no label in the frame covers are drawn in purple:
  adopt them as new objects or dismiss them. Any other object is drawn by
  pressing `N` and clicking one of its points: the connected returns there
  are boxed, grown to the class size away from the ego where only the near
  face was seen.
- **Through time.** One size per object for its whole life (as nuScenes
  labels). `P` carries a box to the next frame at its velocity (held down, it
  stops at a frame where the carried box holds under 3 LiDAR returns: the
  object has left or is hidden); `H` boxes the selected object in the frame
  on show; `I` interpolates between reviewed boxes, never past the last one.
  “Delete later / earlier boxes” ends or starts an object at the frame on
  show (the pipeline's own boxes there become rejected, the rest go).
- **Extra fields** (exported to gt_boxes): visibility (nuScenes' four bins),
  unsure (evaluation ignores the box), ignore regions (class
  `ignore_region`: predictions centred inside one aren't scored; copy a static
  one over a frame range), a parked / moving override, and a note per box.
- **Done frames.** A frame marked done is completely labelled; its remaining
  drafts must be accepted first. Only done frames are exported, each as a
  labelled instant (`gt_instants.parquet`), so a done frame with no boxes
  still counts every prediction there as a false positive.

```bash
watod run ingest annotate --bag <bag_id> --chunk 0005 --canonical-lidar lidar_cc [--port 8770]
# then open http://localhost:8770 (VS Code / ssh -L forwards the port)
```

`watod run` publishes the port on the host's loopback only. Press `?` in the
page for the shortcuts and the workflow. The page loads three.js (pinned) from
jsdelivr, so the browser needs internet access; the server doesn't.

The page is built for a browser at the far end of an SSH tunnel: a frame is
one request of ~0.13 MB (gzipped JSON and points packed to 1 cm, 8 bytes
each), camera thumbnails are 320 px JPEGs scaled by the server, and the full
image of the camera on show loads once you stay on a frame. The next three
frames are fetched ahead, and loads for frames you have moved past are
cancelled, so holding `.` doesn't queue images ahead of where you stop.
Browsers keep frames and images for a day. Their addresses hold a version of
the served data (each file's path, size and time, and the code that packs
it), so another chunk, or the same one re-ingested, at the same URL is fetched
afresh. A page still open on what was served before is told to reload and can
change nothing: its frame and object ids mean something else in the new
chunk's labels. A file replaced while the server runs is refused until the
server restarts.

Only frames the chunk owns (`wato_common.chunk_spans`) can be edited; the
shared span's other half is labelled in the neighbouring chunk, so labelling
neighbours never labels an instant twice, but an object crossing the seam is
two objects (one per chunk). Frames are the canonical LiDAR's: every WATO
`lidar_cc` sweep, 20 Hz.

Labels are saved as you edit to
`<bag>/labelling/annotator/<chunk>/labels.json` (`wato_ingest.annotate.store`
documents the layout; positions in the world frame), with a copy under
`backups/` on every start and every 10 minutes, and every applied change
appended to `edits.jsonl` (who, what, the store's change count `rev`). A
store records its chunk's frames: after re-ingesting or rerunning
lidar_preprocessing the server refuses it rather than mis-attach boxes. One
server per chunk: two servers on one chunk overwrite each other's saves.
Stores from before ownership (v1) open with every object unclaimed.

The page's Export button, or `export-labels --bag <bag_id>`, writes every
chunk's done frames to gt_boxes as source `annotator`, replacing its earlier
export and keeping other sources' rows. Accepting a draft unchanged makes it
ground truth equal to the pipeline's own box, which then scores perfectly
against it: check each draft against the points and images before accepting.

#### Labelling a chunk together

Behind a login proxy several people label one chunk at once, each owning
objects:

```bash
python3 -m wato_ingest annotate --bag <bag_id> --chunk 0005 --canonical-lidar lidar_cc \
    --host 0.0.0.0 --user-header X-Forwarded-Email --users users.yaml
```

- **Who.** Each request's user is the proxy's header (oauth2-proxy's
  `X-Forwarded-Email`); a request without it gets 401. The header is trusted
  as sent, so the port must be reachable only through the proxy. `users.yaml`
  lists `admins:` and `reviewers:` (emails); everyone else is an annotator.
- **Ownership.** Every object (its size, class and every box) has an owner.
  Claim an object, or change an unclaimed one, and only you (and reviewers)
  change it; Release gives it back, and an admin gives any object to anyone.
  The server refuses anything else (403) and the page reloads its labels.
- **Review.** Only reviewers mark frames done or reopen them, and a done
  frame's boxes are locked for annotators until a reviewer reopens it (its
  objects' size and class are not). Reviewers change any object without
  claiming it.
- **Live.** Each page polls the server's changes every 2 s; edits it hasn't
  saved yet stay as they are. Object ids are handed out by the server in
  blocks of 32 per page, so two people never create the same id (ids a page
  doesn't use are skipped).
- **Export** is off in the page; run `export-labels` on the host.

**Behind Teleport** (WATcloud's cluster) the user comes from Teleport app
access's signed JWT instead of a trusted header:

```bash
python3 -m wato_ingest annotate --bag <bag_id> --chunk 0005 --canonical-lidar lidar_cc \
    --host 0.0.0.0 \
    --teleport-jwks https://watonomous.teleport.sh/.well-known/jwks.json \
    --teleport-issuer watonomous.teleport.sh \
    --teleport-audience http://<service>.<namespace>.svc.cluster.local:<port>
```

- Each request's `Teleport-Jwt-Assertion` is verified (RS256, the key picked
  by the token's `kid` from the JWKS, refetched for a new `kid`; `exp`, `iss`
  and `aud` required); anything else gets 401, so a forged header is refused
  even from inside the cluster.
- The user is the token's `username` (a GitHub login through the GitHub
  connector), lowercased. Reviewers hold `--reviewer-role` (default
  `eve-reviewer`) among its `roles`, so who reviews is a GitHub team, not a
  file; there are no admins (nobody reassigns objects; reviewers change any
  object).
- `aud` is the app URI Teleport built for the app (for a discovered
  Kubernetes Service, its cluster DNS name and port). A wrong
  `--teleport-audience` or `--teleport-issuer` is logged with the token's own
  value.
- It doesn't combine with `--user-header` / `--users`.

Without a login there is one local user who may do everything, as before.
The team's deployment (WATcloud's cluster behind Teleport: manifests, data
upload, label backups, releasing an app change) is `deploy/annotator/`.

### Converting labels to another ingest's poses

Labels are world coordinates of the poses they were drawn on. After ingesting
the same bag again under a new `--bag-id`, with another pose topic or to take the
laser's path (run `laser-path` on the new one first):

```bash
# in the ingest_dev container
python /ws/src/ingest/scripts/convert_labels.py <old_bag_id> <new_bag_id> \
    [--store <labels.json>]     # an annotator store backed up elsewhere
```

Each box goes to the same place relative to the car at its own instant
(`wato_ingest.label_frames`), in copies under the new bag: `gt_boxes`,
`gt_instants` and the annotator's stores. Scoring the new bag then reads the
copies. Steps are looked for in the recorded paths, as the laser's moves a little
everywhere and steps nowhere. The old bag is only read, and a new
bag that already has labels is refused. A box drawn in a frame at a step (its
sweep was deskewed through the step, so its points were smeared), or
interpolated between reviewed boxes on either side of one, can't be carried
across: it is marked `unsure`, which scoring ignores, and listed in
`labelling/converted_labels.json` to be redrawn.

### Importers

- `import_nuscenes_gt.py <bag.mcap> --bag <bag_id>`: a converted nuScenes bag
  carries every sample's boxes on `/markers/annotations` (CUBE markers in
  `map`, the frame the nuScenes profile's `/odom` is in). The category isn't in
  the message, so it is read back from the devkit colour; an unknown colour
  stops the import. Needs ROS (the ingest image).
- `export_sustechpoints.py <bag_id> --chunk <id>` writes a chunk as a
  [SUSTechPOINTS](https://github.com/naurril/SUSTechPOINTS) scene (points in
  the ego frame at each frame's time, every 10th frame by default) under
  `<bag>/labelling/sustechpoints/`; `import_sustechpoints.py <bag_id>` reads the
  drawn boxes back into the world frame. Keep one `obj_id` per object across
  frames, and label chunks that don't neighbour each other.

The world sweeps' paths in `lidar_proc_index.parquet` are container paths, so
run the SUSTechPOINTS scripts in a dev container.
