# tracking: measurements behind the defaults

The measurements behind tracking's defaults. The behaviour itself is in the
component README. Scored with `src/tracking/scripts/eval_tracks.py` against
nuScenes ground truth (`gt_boxes.parquet`, imported from the converted bags):
scene-0061 (ego driving; 42 objects with a motion state) and scene-1100 (ego
stationary; 25), each one chunk, proposals from `proposal_generation.yaml`.
Matching is within 2 m at the annotated instants (37 and 38 of them, 2 Hz).
WATO is scored by the instance-split proxy. Sections dated before 2027 were
measured with SimpleTrack's GIoU gate or Chen's in place of half a thing; the
parts they are about haven't changed. WATO's only ground truth, the
annotator's labels for July 7 chunk 0005 (555 instants, 6,021 boxes in
`gt_boxes`, 2026-12-03), scores the tracker's rule, gap filling and
false vehicles below.

nuScenes numbers from before 2026-12-24 were measured without the car's lean
([ingest_measurements.md](ingest_measurements.md#what-nuscenes-odom-lacks)).

Paths under `data/artifacts/eval_runs/` name local, gitignored run
directories that no longer exist; the text records what their scripts and
tables showed.

## Half a thing (2027-01-01)

The tracker's rule (README, "How a track is made") against a tracker that took
the cheapest pair under SimpleTrack's GIoU gate, never ended a track and filled
gaps afterwards from every detector box. Same proposals. Four nuScenes scenes
(0061, 0553, 1077, 1100; the detector was trained on all but 0553), labels
matched within 2 m; HOTA is the mean over the scenes with labels of the kind.
"Goes to another object" counts tracks' steps from one labelled object to
another (one to one, within 2 m, people 0.5 m). The labelled clip is July 7
chunk 0005, cars. Written boxes are owned rows, whole recordings.

| | | before | after | what gets worse |
|---|---|---:|---:|---|
| nuScenes, vehicles | labels found | 48.6 % | 71.4 % | |
| | HOTA | 0.518 | 0.728 | |
| | false boxes | 129 | 121 | |
| | goes to another object | 11 | 1 | |
| | ID switches per 100 found | 1.8 | 0.2 | |
| nuScenes, people | labels found | 48.8 % | 78.8 % | |
| | HOTA | 0.639 | 0.797 | |
| | false boxes | 47 | 40 | 4 in scene 1077, which had none |
| | goes to another object | 18 | 4 | |
| | ID switches per 100 found | 4.3 | 2.4 | |
| labelled clip | labels found | 90.7 % | 92.2 % | |
| | ID switches | 5 | 0 | |
| | boxes on no label | 1,238 | 1,715 | more: most of the new ones are on real vehicles nobody labelled (below) |
| | HOTA | 0.798 | 0.784 | lower: real vehicles count as false |
| July 7 | vehicle boxes | 56,143 | 59,497 | one car of 7 frames lost |
| | people boxes | 5,132 | 5,524 | |
| November 24 | vehicle boxes | 23,575 | 24,350 | three, perhaps four, cars of 11 to 21 frames lost |
| | people boxes | 4,822 | 4,308 | about 200 boxes of 13 real people lost, mostly beyond 40 m |

What it costs:

- **Distant people without a detector box.** Of the 24 tracks of people that
  only the earlier tracker has on November 24, 13 are real people, about 200
  boxes, 10 of them beyond 40 m. The detector has no box on any of them.
  Twelve have boxes at other moments; the thirteenth, a worker in a lift's
  bucket, is gone. The other 11 are false: an advertising bench (297 boxes), a
  lift truck (86), a bus shelter and posts.
- **New false boxes.** Looked at in the images, one box per track that only the
  rule gives: July 7, 58 of 60 are real (false: a bus shelter as a truck, a
  person at an advertising bench as a motorcycle); November 24, 20 of 24
  vehicles and 8 of 9 people (false: a skip, two bus shelters, a house, a person
  as a car).
- **Cars of strips alone.** None of the lost cars has a detector box of 0.3 or
  more, and their strips jump further than half a car, so the pieces are too
  short for `confirmation`.
- **Right gaps.** 3 of 9 long gaps known to be one car's are no longer bridged;
  so are 11 of 13 known to join two cars.
- **The two-wheelers' noise** while moving comes from one cyclist, in scene 1100.

The labelled clip's labels hold only vehicles that drive, so its HOTA counts
real parked vehicles as false. 571 of the boxes on no label are new (one to one,
2 m), 405 of them on parked vehicles. 16 tracks hold 536 of them. Looked at in
the images, 14 of the 16 stand on a real vehicle nobody labelled (parked cars
behind a hedge, a car hidden behind a pickup, a bus), two can't be told, and
none is clearly false.

## Motion state

Per object, its dominant track's state against the ground truth's (3DAL's
rule over the object's life: parked iff < 1 m net and never > 1 m/s). Objects whose track has < 7 frames are
"unknown" under every rule and left out (1 of 67).

| Rule (moving iff …) | scene-0061 | scene-1100 | both |
|---|---|---|---|
| MS3D: net ≥ 1 m (pedestrian 2 m) or centre variance ≥ 0.1 m² | 28 / 41 | 22 / 25 | 0.76 |
| net ≥ 0.5 m at ≥ 0.5 m/s | 35 / 41 | 19 / 25 | 0.82 |
| net ≥ 1 m | 32 / 41 | 22 / 25 | 0.82 |
| **net ≥ 1 m, or ≥ 0.5 m at ≥ 0.5 m/s** | 32 / 41 | 22 / 25 | 0.82 |

- MS3D's variance term reads parked cars and trucks as moving: a one-sided
  box's centre shifts as its visible face changes (variance 0.15-0.26 m² on
  parked vehicles tracked for 5-6 s).
- Its 2 m pedestrian threshold misses walkers on fragments: 0.6 m in 0.4 s.
- The speed rule alone misses objects that crept (a car at a light, 1.26 m in
  19 s, 0.06 m/s), which the ground truth calls moving.
- The 1 m rule (shipped until 2026-11-23) tied for best on 66 objects and
  was the most even across the two scenes. Remaining errors on scene-0061: 6
  parked objects read as moving, 3 movers as parked.

### Further than its own size (Chen; shipped 2026-11-23)

The fixed distances above are tests for a detector's amodal boxes (3DAL's
and MS3D's boxes come from one). These boxes are fit to the visible points,
and a parked vehicle's box centre drifts with its visible faces: the four
parked vehicles the 1 m rule called moving on scene-0061 drifted 1.5-8.9 m,
and their velocity headings set label_refinement's heading wrong
(`docs/label_refinement_measurements.md`). The drift stays on the object, so
Chen et al.'s test (§III-D, Step F's: net displacement > the largest box side
the track showed) is what the boxes support. Same proposals, tracking at HEAD
against the change:

| | scene-0061 | scene-1100 | both | vehicles |
|---|---|---|---|---|
| net ≥ 1 m, or ≥ 0.5 m at ≥ 0.5 m/s | 32 / 42 | 24 / 25 | 56 / 67 | 20 / 24 |
| **net > largest box side** | 37 / 42 | 21 / 25 | 58 / 67 | 22 / 24 |

- Fixed: all 8 parked objects read as moving on scene-0061 (trucks
  `0000-27`, `0000-59`, cars `0000-81`, `0000-100`, a bicycle, three
  pedestrians).
- New errors, all movers that went less than their own size: pedestrians
  (0.85-1.81 m), truck `0000-70` (1.58 m in 5.2 s) and scene-1100's car
  `0000-5` (1.6 m in 19 s, which the 1 m rule also took from drift). Box
  centres can't tell a creep shorter than the object from visibility drift.
- What else was tried, on the same objects: registering each track's points
  (ICP-Flow's histogram initialisation and ICP, 2D + yaw, as UNION measures
  motion) chained every 0.4 s drifted (a parked car with 640 points a frame
  read 1.12 m), its per-step speeds voted by majority dropped intermittent
  movers (20 / 25 on scene-1100), and registering the first second against
  the last failed ICP-Flow's quality checks on exactly the parked vehicles
  whose views changed, so they fell back to box centres. No frame of any of
  these objects had a `lidar_mos` proposal (`frac_lidar_mos` 0), so Step F's
  point evidence couldn't decide either.
- Pedestrians' state feeds nothing downstream (label_refinement aggregates
  vehicles only; confirmation counts them the same either way); 3DAL calls
  every pedestrian moving.
- Parked vehicles need 3 confident instants, not 7, so more are kept:
  68 → 73 tracks on scene-0061 (frame precision 0.787 → 0.779, recall
  0.330 → 0.331), 208 → 221 on May 30, 555 → 595 on July 7.
- WATO, no ground truth: kept vehicle tracks moving / parked went 80 / 41 →
  14 / 120 on May 30 and 358 / 100 → 279 / 219 on July 7. May 30's were the
  tracks whose smoothed centre path was 3.1× their net displacement (back and
  forth); July 7's mostly 2 s tracks drifting ~2 m, as a parked car passed at
  speed shows.

### Shorter than its own size, by the detector's boxes (2026-12-31)

A car that drives less than its own length in view is parked by the test above
and gets one fixed box, metres off. Since the tracks carry the detector's boxes
(`det_*`), which are the whole object, 3DAL's and MS3D's 1 m can be asked of
those. It adds to the test above and needs 7 such boxes. Two conditions came
from looking at where 1 m on the centres alone goes wrong, on these same
recordings: front and rear must both go (scene-0061's `0000-26` stands while
the guess of its length grows from 0.7 to 9 m and its centre moves 2.9 m), and
the metre must remain without the largest step (scene-0553's `0000-8` stands
and jumps 3.3 m to its neighbour). So only the November clips below are a test
of them.

nuScenes, detector on, objects whose state is wrong (each object's dominant
track, `eval_tracks.py`, all classes):

| | 0061 | 0553 | 1077 | 1100 | all |
|---|---:|---:|---:|---:|---:|
| own size only | 8 of 51 | 0 of 19 | 3 of 51 | 5 of 28 | 16 |
| or its detector boxes went 1 m | 7 of 51 | 0 of 19 | 2 of 51 | 4 of 28 | 13 |

Right now: a car in 0061 and one in 1100, the bus in 1077. BEVFusion was
trained on all of these scenes but 0553.

July 7 (11 chunks, no ground truth; the finished box against the detector's in
each frame): 14 vehicles with one fixed box drove, by their detector boxes and
on the camera images. All 14 are called moving, none of the 55 that stand, and
no track is lost or gained (412).

| finished box against the detector's, median frame | own size only | or its detector boxes went 1 m |
|---|---:|---:|
| `0001-43` | 0.25 m | 0.10 m |
| `0004-93` | 1.66 | 0.14 |
| `0004-101` | 1.06 | 0.04 |
| `0004-109` | 2.87 | 0.10 |
| `0005-18` | 1.20 | 0.05 |
| `0005-41` | 2.25 | 0.66 |
| `0005-44` | 0.98 | 0.28 |
| `0008-229` | 2.03 | 0.07 |
| `0009-71` | 2.24 | 5.19 |
| `0009-152` | 1.48 | 0.32 |
| `0009-160` | 0.46 | 0.21 |
| `0009-219` | 1.02 | 0.12 |
| `0009-226` | 0.87 | 0.04 |
| `0009-247` | 0.79 | 0.21 |

`0004-101`, `0005-44` and `0009-152` were refined in a run of those three
tracks alone. A pedestrian is also called moving; its boxes don't change. The
other 397 tracks' boxes are the same to 1 cm.

November (4 VLS-128 clips, 240 tracks, 196 of them vehicles, no ground truth):
no state changes, and no track is lost or gained. So they show no harm, and
nothing about cars it should find. Nine standing vehicles have detector
centres that moved over 1 m (1.1-3.7 m); on the images all nine are parked or
wait in a queue, and the two conditions keep them parked. Seven jump between
two cars. The other two are close to the metre: `0005-9` at 0.98 m, over 62 s,
and `0002-122` at 0.99 m.

What it makes worse: `0009-71` holds two cars that pass one after the other.
Its path follows the second, and over the frames of both it is 5.2 m (median)
off, where the fixed box was 2.2 m off. `0005-41` stays 0.66 m from its
detector boxes, which are 7 to 9 m long there with scores near 0.1; on the
images the finished box fits the car better than they do.

How many confirming instants a vehicle needs stays with the own-size test. Had
it followed the new state (7 for a moving vehicle), six tracks would have gone,
three on nuScenes and three on July 7, all cars that really drive and have 4 to
6 confirming instants.

## Linking across chunks

### What a shared span looks like in both chunks

The WATO bag, 10 seams, 6 s shared span each. 22 shared sweeps per seam
sampled: every one has the same point count and identical world points in
both chunks (max |Δxyz| 0), so data matched across chunks by
`(lidar_id, reference_timestamp_ns)` is the same data, point for point.

The proposals on those sweeps mostly agree. Per source, the share of chunk k's
rows at shared instants with a same-source row of chunk k+1 within 5 cm
(identical) / within 1 m:

| source | rows | ≤ 5 cm | ≤ 1 m | per-seam range ≤ 1 m |
|---|---|---|---|---|
| lifted | 11,941 | 0.76 | 0.94 | 0.85-0.99 |
| lidar_mos | 3,603 | 0.41 | 0.62 | 0.24-0.86 |
| fused | 14,026 | 0.66 | 0.88 | 0.69-0.91 |

Step F differs most: it runs on each chunk's own accumulated evidence, so its
tracks, motion scores and gates differ near a window edge. Of the 520 kept
per-chunk tracks with frames in a span, 464 (0.89) agree with a track of the
next chunk at ≥ half the shorter one's span instants (425 at ≥ 0.8); 44 share
no instant with any.

### Linking

A seam break here is a track whose owned frames end within 0.5 s before a seam
and one whose owned frames start within 0.5 s after it, ≤ 1.5 m apart: one
object, two ids (no ground truth needed).

| WATO | crossings kept in one track | breaks |
|---|---|---|
| per-chunk tracks | 0 | 117 |
| linked, cost 1 − share of the shorter track's instants | 114 | 10 |
| **linked, most instants agreed on** | 124 | 5 |

The first cost let a short fragment that agreed at all of its few instants
take the link from the long track of the same object (a bus agreeing at 99 of
100 instants stayed unlinked). Of the 5 breaks left, three are a second track
one chunk kept on the same object at the same time, one is a break inside a
chunk just before the seam, and one is a 2-frame fragment, under the
3-instant floor. Linking made 427 tracks span chunks; 8 now last over
30 s (none could before), and 401 parked vehicles are boxed from one cloud
instead of 482 from half clouds (`docs/label_refinement_measurements.md`).

On nuScenes (one chunk each) nothing changes.

### A seam against ground truth

scene-0061 ingested again as two chunks (`ingest.yaml` with `chunk_seconds:
12`, `--bag-id NuScenes_v1_0_mini_scene_0061_2chunk`; shared span 8-14 s, seam
at 11 s) and run through every stage with the default configs, against the
same scene as one chunk:

| scene-0061 | one chunk | two chunks, linked |
|---|---|---|
| frame recall / precision | 0.32 / 0.72 | 0.32 / 0.73 |
| true / false tracks | 61 / 46 | 65 / 43 |
| tracks per object (in one) | 1.79 (0.45) | 1.83 (0.40) |
| objects on both sides of 11 s kept in one track | 4 / 13 | 5 / 13 |
| parked / moving accuracy | 0.78 | 0.85 |
| refined IoU, all (car) | 0.17 (0.34) | 0.18 (0.37) |

Linked, the seam is no worse than the same instant inside one chunk. The
continuity there is low either way: objects fragment inside a chunk too
(1.8 tracks per object). The motion-state gain is 3 parked objects on 42, not
a measured effect of linking.

The midpoint rule, checked on the same span: each chunk's own track boxes,
owned or not, scored per half. Each chunk is about as good near its data
edge as where it owns the instants (recall 0.41 / 0.40 before 11 s, 0.50 /
0.50 after; IoU 0.11-0.13 throughout). Edge effects are small on nuScenes; the
rule's job here is labelling each instant once.

### Duplicate tracks

The second track on one object is a precision cost too: at the labelled
instants, 59 of scene-1100's 138 false-positive track frames (0.43) sat within
2 m of an object another track already matched, 5 of 133 on scene-0061. Most
were lifted slivers (0.2 × 0.1 m "cars" beside a car's box): a small mask
beside a big one claiming a few of its edge returns. proposal_generation now
drops those fragments (`docs/proposal_generation_measurements.md`,
"Fragments"): 8 duplicates left on scene-1100, 5 on scene-0061, mostly
pedestrian boxes 0.5-1.3 m apart, which may also be two people walking
together.

## Confirmation (nuScenes, 2026-11-17)

MS3D++ retroactive labelling (`confirmation`, counts 7 / parked 3 / other 1,
no static-pedestrian exclusion) over proposals with `lifted.verification`,
against the same run with confirmation off. Off reproduces the baseline
exactly (both scenes' `eval_tracks.py` reports identical).
`eval_tracks.py`, 2 m; refined = `eval_refined.py` on label_refinement's
boxes:

| Scene | | Frame P / R | Tracks true / false (precision) | HOTA | IDF1 | IDSW | Refined P / R |
|---|---|---|---|---|---|---|---|
| 0061 | off | 0.74 / 0.34 | 51 / 37 (0.58) | 0.38 | 0.41 | 25 | 0.76 / 0.35 |
| 0061 | on | 0.80 / 0.33 | 48 / 16 (0.75) | 0.38 | 0.43 | 20 | 0.82 / 0.34 |
| 1100 | off | 0.82 / 0.62 | 30 / 12 (0.71) | 0.64 | 0.66 | 8 | 0.84 / 0.62 |
| 1100 | on | 0.84 / 0.61 | 29 / 6 (0.83) | 0.65 | 0.66 | 7 | 0.86 / 0.61 |

Confirmation removes more than half the false tracks for one to three true
ones; the recall it costs is at 30–50 m (1100: 0.05 → 0.00 on few objects).
The planning prototype on the older artifacts predicted the same direction
(0061: P 0.72 → 0.79, R 0.319 → 0.313). Per-run JSONs:
`data/artifacts/eval_runs/2026-11-17_gate_a/` (git-ignored).

## Confirmation on WATO (2026-11-17)

`sensors_2026_07_07_23_01_24_2` (rotfix v2 calibration), rerun from
semantic_lifting with `lifted.verification`, tracking with confirmation off
and on. Off reproduces the earlier run's 1,160 tracks exactly; on keeps 565.
By the evidence in most of a track's frames:

| Evidence | Kept | Unconfirmed |
|---|---|---|
| camera lift only | 271 | 573 |
| lift + detector | 186 | 15 |
| with lidar_mos | 103 | 3 |
| detector only | 5 | 3 |

Of 16 hand-checked tracks, 9 of the 12 false ones go. Three stay:
- a car behind a hedge (0008-227), verified on exactly the 3 frames a
  parked vehicle needs;
- a wall poster (0005-201);
- a pedestrian placed by a passing van (0010-182).

Three of the 4 plausible tracks stay; the fourth (0009-372) has 5 frames,
none verified.

Camera-only tracks are dropped most often near the car and far from it:

| Median range | Unconfirmed / judged |
|---|---|
| < 20 m | 101 / 115 (0.88) |
| 20–40 m | 207 / 315 (0.66) |
| 40–60 m | 111 / 201 (0.55) |
| 60–80 m | 71 / 120 (0.59) |
| ≥ 80 m | 83 / 93 (0.89) |

Overlays (`eval_runs/2026-11-17_gate_a/overlays/`, judged by eye, no GT):
- **Near drops:** 14 of 16 sampled near (< 20 m) drops are false. Their
  boxes sit on hedges, signs, trees, the car's own body, or a pole behind a
  real car.
- **Far drops:** beyond about 50 m, real cars with a handful of returns go
  along with the false tracks.
- **Dropped pedestrians:** 45 pedestrian tracks are dropped and 78 kept. Of
  16 sampled drops:
  - about 5 are real people in front of a hedge or storefront;
  - 6 are false (drivers inside cars, a mannequin, glare, a canopy, a
    façade).

  The real people fail on IoU (0.1–0.3), for two reasons seen in their
  points (`phase_d_ped_points.py`, `phase_d_mask_offset.py`):
  - their returns merge with the hedge or bush they stand against at every
    SAL scale, down to 0.32 m: the cluster holding them is 2–8 times wider
    than their mask in the image, and 0–30 % of it falls inside the mask;
  - their seeds (6–18 returns) also hold returns several metres behind them.

  Where a person does form their own cluster (0002-97, 7–9 returns), 86–100
  % of it falls inside the mask, so mask-to-LiDAR alignment is not the
  cause. On nuScenes, confirmation keeps 51 of 53 true non-vehicle tracks
  and drops 7 of 12 false ones.

## Filling gaps (2026-12-22)

proposal_generation lets in a detector box nothing else matched only at score
≥ 0.6. Lowering that cutoff lets the rest start tracks of their own: ID
switches 23 → 95 on the labelled WATO chunk. `gaps` instead fills the frames a
track missed from those boxes.

Labelled WATO chunk (2026-07-07 bag, chunk 0005, 43 cars; chunks 0004–0006 on
step-free poses; refined labels, SLF off, 2 m matching). Differences are
paired over objects, 95% intervals:

| | recall | IoU ≥ 0.5 | IoU ≥ 0.7 | unmatched boxes | IDSW | AssA |
|---|---:|---:|---:|---:|---:|---:|
| before | 86.5 | 72.4 | 39.9 | 999 | 16 | 0.830 |
| `gaps` | 89.1 | 74.0 | 40.2 | 1,060 | 16 | 0.847 |
| `gaps` − before | +2.6 [+1.3, +4.4] | +1.6 [+0.6, +3.1] | +0.3 [0.0, +0.7] | | | |

nuScenes, recall / IoU ≥ 0.5 / unmatched (BEVFusion was trained on these
scenes, which flatters its boxes):

| | 0061 | 1100 |
|---|---:|---:|
| before | 69.5 / 43.4 / 104 | 60.3 / 19.2 / 71 |
| `gaps` | 73.5 / 44.8 / 112 | 62.0 / 19.7 / 76 |

Its tracks there (`eval_tracks.py`, every class), before → `gaps`:

| | recall | precision | IDF1 | AssA | IDSW | of them vehicles | pedestrians |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0061 | 0.36 → 0.42 | 0.81 → 0.82 | 0.45 → 0.50 | 0.51 → 0.52 | 21 → 30 | 6 → 7 | 12 → 20 |
| 1100 | 0.65 → 0.71 | 0.88 → 0.89 | 0.72 → 0.77 | 0.78 → 0.80 | 9 → 10 | 1 → 1 | 5 → 6 |

- **`gaps` is on.** It adds recall on all three scenes, and no ID switch on
  the WATO chunk. On 0061 pedestrian switches rise, mostly in one crowd whose
  tracks already changed places: the frame where they did had no box, and now
  has one to count. Offering leftover boxes to tracks that have a box too, so
  none goes to a neighbour, didn't change that (30, and 12 on 1100). `gaps`
  also gives the false tracks that remain a few more boxes. Fit to the cars'
  2D boxes in the images is unchanged (mean IoU 0.711), which is expected: the
  filled frames are seldom ones that check can use.

## False vehicles (2027-01-01)

The rule: a confirmed vehicle track goes when it was within the detector's
range at 7 instants or more and the detector had no box there at any (README,
"False vehicles"). Every such track was judged from the images, most of them before
the rule was run; boxes are those the chunks own.

| | tracks that go | boxes on no vehicle | on a vehicle | unclear |
|---|---:|---:|---:|---:|
| July 7 (VLP-32C, 11 chunks) | 17 | 705 | 63 | 25 |
| Nov 24 (VLS-128, 4 chunks) | 8 | 510 | 0 | 14 |
| nuScenes 1077 | 3 | 89 | 0 | 12 |
| nuScenes 0061, 0553, 1100 | 0 | | | |

No labelled vehicle of chunk 0005 or of scene 1077 loses its last box. The
false ones are bus shelters, hedges, signs, benches, bins, containers and shop
fronts.

- **It reaches under half of July's false boxes.** 847 more lie on five tracks
  that were never within the range, most of them on a sign and a shelter.
  Judging such tracks too is no way out: all 18 of them in November are real
  vehicles, 915 boxes.
- **The 7 instants** are confirmation's number for a vehicle not known to be
  parked (a parked one needs 3, which would take one of the two below), taken after seeing that without
  one two more real cars went, on 1 and 4 instants within the range (48 boxes).
  It rests on those two. 5, 6 and 7 give the same tracks; 8 also keeps a real
  trailer (8 boxes) and every false one still goes; from 9 a false one stays.
- **One detector box keeps a false vehicle.** Of the false boxes
  known within the range, 110 of 815 on July 7 (a sign) and 96 of 606 in
  November (a shelter and a skip) stay. That is a lower bound: only chunk 0005
  was searched for them.
- **Weighing the evidence didn't add to it.** Dawid & Skene's
  expectation-maximization over the detector, the lift, Step F's motion, the
  share of LiDAR beams ending in the box and the masks' scores, with rates
  measured on July 7, differed from the rule without the 7 instants in one
  track of 7 boxes.
  Used on every vehicle track instead, in place of confirmation's count, it
  halved chunk 0005's unmatched boxes and lost 7 or 8 labelled cars half hidden
  behind others: few beams reach them, which is also what a hedge looks like.

## Riders (2027-01-01)

A person and the bicycle or motorcycle they ride become one track (README,
"Riders"). The whole basis is seven riders: three on nuScenes, four on July 7.
The marks were written down before the first run.

| | mark | result |
|---|---|---|
| July 7 | four cyclists, one bicycle track each, no second track beside them | met |
| nuScenes | at least 14 of 27 labelled two-wheelers that were called pedestrian get the right class, none of the 87 right ones is lost | **missed: 12**, none lost |
| people | nobody who is right today becomes a cyclist | met; on July 7 one who pushes, then rides (below) |
| length error of the matched two-wheelers, nuScenes | goes down | **missed** by the first version: 0.452 → 0.454 m |
| every other class | its rows don't change | met on all six recordings |

nuScenes counts labelled instants (2 Hz) over scenes 0061, 0553, 1077 and 1100;
114 labelled two-wheelers have a box of a person or two-wheeler within 2 m, one
to one. By object, of the 27: the cyclist of 0553 4 of 4; the two scooters of
1100 8 of 8 and 0 of 6; a bicycle standing among people in 0061 0 of 9, which
the rule isn't meant to reach (it doesn't move, and no camera mask shows a
bicycle there). The 8 hang on one motorcycle mask 0.9 s long.

- **The scooter that stays two:** its own two-wheeler track is cut by a gap of
  1.9 s, and beside either piece the person moves no further than their own size.
  Over both pieces they move 8.7 m together. No border was loosened for it.
- **The size was changed after the first result.** The first version gave a
  joined box at least its class's mean size. 1100's scooter then got 2.11 m; it is
  labelled 1.28 m, and its own two-wheeler rows measure 1.83 m. Its finished box
  overlapped the label less than before. Now a box takes the size measured on the
  two-wheeler itself. The track boxes' length error falls to 0.422 m (change
  −0.029 m, −0.101 to 0.000 when whole objects are redrawn): two objects.
- **Where a length comes from.** The class mean is never used directly. 434 of
  the 1,051 rows saw only the person and take the median of the two-wheeler's.
  Of the 617 rows with a two-wheeler, 291 are a bicycle's that
  proposal_generation had already extended to the mean, 1.70 m.

Finished boxes (label_refinement), before → after, 55 labelled instants of 4
objects in 0553 and 1100, ranges from redrawing whole objects:

| | before | after | change |
|---|---:|---:|---|
| length error | 0.398 m | 0.332 m | −0.066 (−0.186 to 0.000) |
| width error | 0.240 m | 0.213 m | −0.027 (−0.071 to 0.000) |
| heading error, modulo 180° | 4.4° | 3.8° | −0.6 (−1.5 to 0.0) |
| too short by more than 0.3 m | 18 | 6 | |
| too long by more than 0.3 m | 11 | 20 | |

The cyclist of 0553 overlaps its label better (0.45 → 0.56, 13 instants). The
scooter of 1100 is one object of 13 instants (0.44 → 0.47, 0.55 m too long where
it was 0.55 m too short), which says nothing in general. July's four finish
1.95, 1.90, 1.70 and 1.70 m long; no independent length is known there. Each
finished box holds at least as large a share of the person's and of the
two-wheeler's own returns as the two boxes before did, and no other track's
finished box changes in those scenes and clips.

- **Pushing looks like riding.** One of July's four pushes the bicycle for about
  the first half of the track, then gets on. It counts as a cyclist throughout,
  since the verdict is the whole track's. Person and bicycle lie 0.13 m apart
  sideways while it is pushed, and up to 0.12 m for somebody who rides. So
  someone who only ever pushes would become a cyclist too; no recording has one,
  so that is untested.
- **Without a two-wheeler's track nothing is joined.** The detector alone isn't
  believed: it also calls someone on a bench and someone with a pushchair a
  bicycle.
- **A mobility scooter** on July 7 stays a person and a motorcycle: they are seen
  together over only 1.3 m.
