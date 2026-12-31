# label_refinement

Per-track refinement of tracking's tracks: one box per parked vehicle from its
points over every frame, one size, a corner anchor and a smoothed path per
moving track (Phase 3, training-free; or, in the WATO profile, one estimate from every
measurement), then SLF: a box shape fit to a
vehicle's or two-wheeler's camera masks and LiDAR points, which replaces the
size where it explains the masks better (off by default). It runs in PyTorch on the GPU (a CPU path for
tests and GPU-less hosts); a learned refiner (LabelFormer) and a car mesh
prior for SLF come later. Measurements: `docs/label_refinement_measurements.md`.

## How a track is refined

What a track is comes from tracking (`track_summaries.parquet`): parked,
moving or unknown, and its class. A track linked across chunks is refined
whole, over one frame per instant (`tracks.per_instant`: the owned frame where
both chunks of a shared span saw it), each frame against its own chunk's world
sweeps, poses and ground grid (a parked box: its chunk with the most frames).

A track's geometry comes only from its *confident* frames (`frames.confident_only`,
on): those tracking marks `confident` in `tracks.parquet`, where Step F motion,
a LiDAR-verified lift or a detector box backs the box. Confirmation keeps a
confirmed track's whole life (MS3D++'s retroactive labelling, whose boxes come
from LiDAR detectors), but a lift no LiDAR segment backs is boxed on whatever
its mask's frustum hit first: the fence, shelter glass or railing in front of
a car, or the wall behind a distant one. Such a frame adds no points to a
parked box, no size, heading or path to a moving one, and is no SLF view; its
row stays. Between confident frames it takes the track's path at its time;
before the first or after the last, its own corner-anchored centre with the
track's size and heading (no motion model bounds an extrapolation). A track
with no confident frame (confirmation off) uses every frame.

- **Parked vehicle** (car, truck, bus; 3D Auto Labeling's static path). Every
  frame sees the car from another side, and it doesn't move, so its points over
  all frames are one cloud. They are gathered from each frame's returns
  inside that frame's own box grown by 0.3 m (3DAL crops each frame's
  object points by its box; one region can't fit every frame, since a parked
  car's box centre drifts up to its size as its visible faces change), only
  those the frame's lifted instance claims (`parked.points: lifted`: the
  row's masklets' instance in semantic_lifting's `lifted_candidates`; 3DAL
  segments the cropped points with a network here). Over hundreds of frames
  in a row of parked cars, every non-ground return of the grown boxes
  (`region`) took in the neighbours, which chained to the car: two cars came
  out as one square box, turned 90°. A frame no lift supports (a
  detector-only row) adds nothing. The pool is deduplicated on a 5 cm grid,
  and the largest group chained within 0.5 m is the car. One box is fit to it
  by Zhang et al.'s L-shape closeness criterion (`parked.fit`, as
  proposal_generation's `box_fit`), lowered to the ground if some was measured
  under it, and used on every frame. With fewer than 30 points it
  is refined like a moving track. Every confident frame's box is trusted: the
  boxes too big for their class, which pooled a whole wall into one parked car
  on the VLS-128 drive, are dropped before tracking (proposal_generation's
  `size_gate`). Two opt-in gates here, both off, would apply OpenBox's
  too-large gate again: `size_gate` distrusts frames too big for the track's
  class (it judges boxes already lowered to the ground, and on nuScenes it
  only removed real trucks' tall frames), and `parked.size_gate` refines a
  track whose pooled box comes out too big as a moving one (OpenBox doesn't
  gate its aggregated boxes)
  ([measurements](../../docs/label_refinement_measurements.md), "Size gate").
- **Every other track** (moving, unknown, parked pedestrians and two-wheelers:
  a standing person still moves).
  - One size: the 90th percentile of l, w, h over its denser half of frames
    (far frames see one face, so their boxes are small); the median for
    pedestrians, bicycles and motorcycles, whose high percentile is bleed.
  - One heading model per track. A frame where the track moves ≥ 0.5 m/s,
    and that speed is ≥ 3 standard errors of a local linear fit's velocity
    over 1 s, gives the heading from that velocity. The second test rejects a
    parked car's jitter: as its visible faces change, its box centre moves
    back and forth faster than 0.5 m/s, giving headings tens of degrees off.
    A velocity heading obtuse to the previous one is turned by π (3DAL's
    rule), and the front is the one most of those frames travel towards
    (LabelFormer's majority vote), so a reversal keeps it. The track's other
    frames take the heading interpolated in time between their moving
    neighbours, held before the first and after the last (a vehicle turns
    only while it moves), and the whole track is `heading_directed`. A track
    with no such frame takes the mean of its denser frames' headings, mod π,
    on every frame. Switching frame by frame between the two turned boxes by
    tens of degrees and flipped their front at every switch.
  - Each frame's box is placed on the observed box's corner nearest the ego
    and extends away from it (OYSTER, CPD); along an axis the observed box
    already spans at full size, its centre is kept. A pedestrian's box keeps
    its observed centre: a person's returns surround it.
  - Centres are smoothed by the same 1 s local linear fit over the confident
    frames, a frame between them placed linearly between their smoothed
    centres; `residual_smoothness` is the RMS distance it moved the confident
    frames' centres. A mover's points
    are not stacked: 3DAL found aligning them by noisy boxes hurt.
  - A box's bottom is the ground grid's height where a ground return was
    measured under its footprint (`GroundGrid.measured_under`). Elsewhere it
    is the track's own bottom, smoothed over the confident frames as the
    centres are. Step C keeps ground within 12.1 m of a sensor and fills the
    rest of the grid from the nearest measured cell, so a far box used to be
    seated on a height from tens of metres away
    ([measurements](../../docs/label_refinement_measurements.md), "Box
    bottoms"). Measured is not always right: where the recording's poses step
    vertically, ground measured before the step is off for a box after it.

### Whole-track estimate (`estimate.enabled`, on in the WATO profile)

The steps above decide a size, then place each frame's box, then smooth. With
`estimate.enabled`, a car, truck or bus with a detector box gets one
estimate instead (`estimate.py`): the size and path that best explain, all at
once, everything that measured it.

- **Measurements.** The detector's box beside each frame's row
  (`TrackFrame.detector`), the returns on the frame's box, the ground where some
  was measured under it, the laser beams that passed over it, and the outlines
  of its masks. Each says where some of the box's faces are. Only confident
  frames' boxes and returns measure; the path carries the box through the
  others, and across gaps of any length.
- **Outlines** (`outlines.py`, `estimate.outlines`). Where the object's mask
  starts and ends across an image, at the image's own time: two planes the box
  must touch. A mask cut by the image, against another mask or in two pieces
  isn't one. A car's corners are round and its bumpers bowed, so the box is
  compared with its corners rounded by 0.655 m and 5 cm shorter than the
  vehicle: a vehicle's shape, the same on every rig (measured on cars of
  published size, `estimate.ROUNDED_M`, `BOWED_M`).
- **The detector's boxes are too long and too wide,** by 17 and 16 cm
  (`estimate.DETECTOR_EXCESS_M`), taken off before anything is compared. The
  same for every scanner: its cars are as long on both recordings (4.80 and 4.83
  m in the mean). It isn't measured with the noise: outlines of partly hidden
  cars are cut, and the boxes then look longer than they are.
- **The roof** (`roof.py`). The highest return is below the roof by however far
  apart the beams are, and the detector's box is too tall, more so further out.
  The beams bracket it instead: one that came back from the vehicle's middle
  says the top is above it, one that came back from behind the vehicle that the
  top is below. A return before the vehicle, none at all, or one near it that
  isn't on its observed box (a branch, a wall close behind) says nothing. A beam
  counts by the top of its light: a roof is grazed and sends back little, so one
  that is partly over it comes back from behind. Below the roof a beam hits 9
  times in 10 (windows let some through), above it 2 in 1000. This is where the
  top is, not how high the vehicle is: with a wrong bottom under it, the bottom
  moves. The detector's top counts less how far it sits above the roofs, a
  straight line in range, so it decides only for a vehicle no beam passed over.
- **What something nearer hides** is a bound, not an end: the vehicle reaches at
  least that far. An outline's edge is covered where at least half of the returns
  just beyond it, at the vehicle's heights, are nearer than its own
  (`outlines.covered`); its other edge still counts. The end facing the scanner is
  hidden where at least half of the beams on their way to it stopped before it
  (`hidden.py`). The noise isn't measured on either.
- **Parked.** A track tracking calls parked is the same estimate with one place,
  heading and size for every frame and no motion. As the ego passes, the returns
  show one side and then another; that drift is each face's own error, not a
  path. It starts from the middle of the detector's boxes: a box fit to the
  pooled returns can be a quarter turn off. Its bottom is each frame's own,
  tied to the next by what the world drifts under standing things (4 cm per
  root second, measured): poses that sink while a parked car is passed take it
  down with them, by over 1 m in 10 s on one recording, and with one bottom for
  all frames it came out 0.8 m high.
- **Whose returns.** A return another track's masks claim in the same frame is
  not the track's, here and in the parked pool above, nor is one Step B found
  moving a parked track's: a cyclist riding past stretched a parked car's box
  by 1.9 m on a synthetic scene.
- **Bottoms.** The ground measured under the box, and the detector's bottom less
  how far that sits above such ground, a straight line in range. The observed
  box's own bottom isn't asked: over measured ground it was set on it, and
  elsewhere its lowest return is only somewhere above.
- **Path.** Constant velocity with a white-noise acceleration, velocity along
  the heading, one size with a weak pull to the class's mean. It starts from
  the steps above, which also give the front.
- **Errors that stay.** A detector box 0.3 m too long is so again 50 ms later,
  so 100 frames are not 100 looks: each source's error on each face fades over
  a measured time, and an outlying box is discounted (Student's t).
- **Everything at its own time.** A sweep takes 50 ms (VLP-32C) or 100 ms
  (VLS-128) to fire, and which part of it holds a car changes along a track. A
  frame's time is therefore when the laser passed the car: the mean time of its
  own returns, or of the return nearest in azimuth to the box's middle where it
  has none. Each return and each outline keeps its own time and is compared
  with the box moved there by its velocity, since a car at the seam between two
  sweeps is in one of them twice, a rotation apart. The times are the raw
  sweep's, by the settings lidar_preprocessing recorded (`wato_common.sweep_times`).
  **The written box is where the laser saw the car**, in the row of the frame's
  `reference_timestamp_ns`: at 14 m/s up to 0.7 m from where the car is at that
  instant, as are the sweep's own points. A parked car has no velocity, so
  nothing of it is moved.
- **Wheels don't go sideways,** at the rear axle: in a turn a box's middle
  moves out ahead of its heading, by several degrees in a tight one. The rear axle is
  0.284 of the length behind the middle (Transport Canada's vehicle
  specifications), behind the front that most of the detector's boxes give, so
  a reversing car is right too.
- **Noise** (`noise.py`): how far off each measurement is, and for how long.
  It is measured once and read from a file, so a car gets the same box
  whichever clips it is processed with (see "Noise file").
- **Who gets it.** A track with at least one detector box; without one there
  is no second source to weigh the returns against, and the steps above stay.
  Frames without returns, or without a detector box, are fine. Pedestrians and
  two-wheelers are left out by `estimate.classes`: pedestrians came out no
  better, and there are too few two-wheelers to measure.

It needs a `tracks.parquet` that carries detector boxes and stops on an older
one. On the labelled WATO chunk slow and parked cars gain 31 points at IoU 0.5
and fast ones neither gain nor lose. At IoU 0.7 fast cars score lower against
the hand labels. Many of those are shorter than the real cars, and against the
real sizes the change is undecided, but a pickup did get worse: the detector's
car box for it is too short
([measurements](../../docs/label_refinement_measurements.md), "Slow and parked
cars"). It is off in the nuScenes profile, which runs no detector.

Every row of a track has one size. `confidence` is the median score of the
track's proposals, an uncalibrated ranking until labels calibrate it.

### Noise file

`estimate.noise` names the file. Without it the run stops before anything is
read, naming the command that makes one:

```bash
./watod run label_refinement measure-noise --bag <bag> --config <config> \
    [--leave-out <bag>:<chunk>] --out <file>
```

It takes tracked bags (`--bag` more than once for several of one scanner) and no
labels. `--leave-out` keeps every instant of a chunk out, so that its labels can
judge the values. The file's head says when it was measured, by which commit,
from which clips and how many tracks.

- **Measured:** a face's error, from how far the detector
  and the returns disagree about it, with the outlines, a third opinion, saying
  whose error that is; the detector's top against the beams and its bottom
  against the ground; the motion's by expectation-maximization.
- **Set in the code** (`estimate.py`), each with its reason: a vehicle's shape,
  what the detector's boxes are too long and too wide by,
  the rear axle's slip, how fast the world sinks under a parked vehicle, and the
  chance that a beam hits.

No file is written, and the values and recordings are named, when the tracks

- don't show every value, or
- can't say whose error a disagreement is: drawing the tracks again gives shares
  over half of all there could be apart (95 % interval). Four VLS-128 clips stop
  there, so WATO's one file, from the VLP-32C, serves both scanners
  ([checked](../../docs/label_refinement_measurements.md), "One file for both
  scanners").

## SLF: a shape fit per track

**Off by default** (`slf.enabled: false`). A fit is kept only if it explains the
masks better than Phase 3's box by `min_silhouette_gain` 0.15, and the true
boxes don't pass that: on the labelled WATO chunk the hand-labelled boxes'
silhouette residual is 0.38 against 0.36 for Phase 3's, and 1 of 42 gains
0.15. So few fits are kept, and passing says little about a fit. It comes back
on when labelled boxes score clearly better on the acceptance measure than the
boxes they would replace
([measurements](../../docs/label_refinement_measurements.md), "SLF off by
default"). With `slf.enabled: true` it works as follows.

An adaptation of Segment, Lift and Fit (Li et al., ECCV 2024), with a rounded box for the shape, on
tracks of `slf.classes`: cars, trucks, buses, bicycles and motorcycles.
Pedestrians are left out: proposal_generation's deformable boxes already
extend each person's box to the class mean, and SLF only shrank them, which
cost pedestrian IoU on both nuScenes scenes
([measurements](../../docs/label_refinement_measurements.md), "SLF without
pedestrians"). The pedestrian rules below apply only with `pedestrian` added
back to `slf.classes`.

- **Views.** The images in which one of the track's masklets has a mask, at
  the camera's pose at the image's own time; up to 16 spread over the track's
  life (the largest projected box in each stretch), at least 3. Each is a
  48 × 48 grid of rays over the box's and the mask's bounding rectangle. Pixels
  of a nearer tracked object's mask are left out (the track may continue
  behind it); a mover's box moves by its velocity to the image's time.
  Projection and inverse rays use the shared full-intrinsic/lens model:
  [camera contract](../../docs/camera_geometry_contract.md).
- **Shape and pose.** One length, width and height for the track. Each
  frame starts at Phase 3's smoothed position and follows size changes from a vehicle's
  near corner (the far faces are what the LiDAR doesn't see and the
  silhouette does), a parked box's or a pedestrian's centre. One small offset
  along the box's axes is shared by the track; the bottom is Phase 3's.
- **Heading.** Phase 3's plus a fitted correction (≤ 30°), for cars, trucks,
  buses and two-wheelers: with the heading fixed, a box turned 10° fits the
  silhouette only by growing wider. A parked vehicle's one box gets one
  angle; any other track a correction linear in time between knots ≤ 2 s
  apart. Weak priors pull each knot to Phase 3's heading and neighbouring
  knots together. The near-corner anchors' extents follow the corrected
  axes; which end is nearer the ego stays Phase 3's, or the box would jump
  sideways as the heading crossed it. A pedestrian's near-square footprint
  says nothing about its heading, which stays Phase 3's.
  Fitting uses a local origin per track before float32 conversion, so large
  map coordinates retain centimetre precision.
- **Fit.** Adam over log size and the offset, 150 steps at lr 0.1 (SLF's),
  and the heading knots at 0.02 rad, 32 tracks per fit, each on its own loss
  and keeping its lowest-loss step (Adam at a fixed rate doesn't settle) (the GPU's cost is launching each
  step, so a batch takes about as long as one track), minimising: Dice between each view's soft silhouette (the SDF's minimum
  along each ray) and its mask; a robust |SDF| at the LiDAR returns on the
  observed boxes (they lie on a vehicle's surface; a pedestrian's need only be
  inside its box); a weak pull to the class's mean size (nuScenes', as
  CenterPoint's anchors) and of the offset to zero.
- **Gates.** The fit replaces Phase 3's geometry (`size_source` `slf`, the
  exact fitted size and evaluated poses for every frame) only if it lowers the silhouette
  residual (mean 1 − IoU over the views) by ≥ 0.15: where Phase 3's box
  already matches the masks the fit mostly shrinks it to masks drawn tight. A
  pedestrian's fit is kept whatever the gain: its masks are a few pixels wide
  and its returns a sliver, and the prior gives the depth and width neither
  shows. Every kept fit needs a silhouette residual ≤ 0.8 and a median |SDF| ≤
  0.3 m, and must pass OpenBox's too-large gate (`slf.size_gate`: no side
  over 1.5 × the class's nuScenes mean). SLF bounds a shape by its learned
  shape space, which isn't implemented, so only `max_size_m` (20 m) bounds
  the fit: a mask of something else stretches it there, as a storefront 95 m
  away that YOLO called a bus did on the VLS-128 drive
  ([measurements](../../docs/label_refinement_measurements.md), "SLF size
  gate"). `residual_silhouette` and `residual_lidar_fit` are the written box's
  on the views, kept or not; null where SLF didn't run.

Accepted positions and headings are written directly: another smoother or
ground lookup would change the geometry the quality gates evaluated. The
bottom remains Phase 3's constraint. The learned shape space, a free
per-frame pose and the first-intersection LiDAR term of the paper are not
implemented; the
[primary-source review](../../docs/research/slf_projection_implementation_review.md)
separates these adaptations from implementation bugs.

## Run

```bash
./watod run label_refinement --bag <bag_id> [--force] \
    [--config /ws/src/label_refinement/config/label_refinement.wato.yaml]
python /ws/src/label_refinement/scripts/eval_refined.py <bag_id> [--canonical-lidar lidar_cc]
```

tracking must have run. The bag is skipped if `refined_labels.parquet` exists
unless `--force`; labels made with other settings or inputs stop the run
("Reusing outputs" in the root README). Each chunk gets `manifest_label_refinement.json`.
`eval_refined.py` scores the owned refined boxes and the track boxes they came
from against `gt_boxes.parquet`, side by side, each labelled instant once, in
the chunk that owns it. It also writes both sources' symptom profile
(`wato_common.eval.symptoms`, `GLOSSARY.md`) under `symptoms`: heading modulo
360° and flips, false positives as TIDE's Dupe / Loc / Bkg, jitter against the
ground truth, overlapping boxes beside the ground truth's own rate, identity
switches, and a half that needs no ground truth (track jitter, declared fronts
and their agreement with BEVFusion, overlaps). A bag without ground truth gets
that half only.

## Inputs and output

Reads `tracks.parquet` + `track_summaries.parquet`
(`wato_common.artifacts.tracks`), the world sweeps
(`wato_common.artifacts.lidar_sweeps`), `ground.npz` and `poses.parquet`,
for the estimate ingest's raw sweeps, whose returns' times the world sweeps don't
keep (`wato_common.sweep_times`),
for the parked pool semantic_lifting's `lifted_instances.parquet` and
`lifted_candidates` (`wato_common.artifacts.lifted_labels` /
`lifted_candidates`), and
for SLF perception_2d's masklets and masks (`wato_common.artifacts.masklets`),
`frame_index.parquet` (`FrameIndex`) and `calibration.json`.
The config's `frames.canonical_lidar` must be the one lidar_preprocessing ran
with (`lidar_cc` in `.wato.yaml`): a track frame's points are its frame's
sweeps.

Writes bag-level `refined_labels.parquet` through
`wato_common.artifacts.refined_labels`: one `RefinedTrackRow` per
tracks.parquet row, with `owned` carried from it; the two rows of an instant
both chunks saw get the same box. `size_source` is `aggregate` (parked, from
its points), `percentile`, `estimate` or `slf`.

Configuration: `config/label_refinement.yaml` and `.wato.yaml` (the canonical
LiDAR only; a test fails on any other drift); every field is documented in
[`config.py`](src/wato_label_refinement/config.py). `slf.enabled: true` adds
SLF to Phase 3; `slf.device` picks the GPU (`auto`) or the CPU.
