# tracking: measurements behind the defaults

The measurements behind tracking's defaults. The behaviour itself is in the
component README. Scored with `src/tracking/scripts/eval_tracks.py` against
nuScenes ground truth (`gt_boxes.parquet`, imported from the converted bags):
scene-0061 (ego driving; 42 objects with a motion state) and scene-1100 (ego
stationary; 25), each one chunk, proposals from `proposal_generation.yaml`.
Matching is within 2 m at the annotated instants (37 and 38 of them, 2 Hz).
WATO is scored by the instance-split proxy. Its only ground truth, the
annotator's labels for July 7 chunk 0005 (555 instants, 6,021 boxes in
`gt_boxes`, 2026-12-03), scores the class gate, gap filling and whole-track
existence below ("Class gate", "Whole-track existence").

Paths under `data/artifacts/eval_runs/` name local, gitignored run
directories that no longer exist; the text records what their scripts and
tables showed.

## Association, duplicates and re-linking

The methods and their sources: `docs/research/tracking_improvements.md`.
Scored with TrackEval's association metrics (`eval_tracks.py` "association",
matched within 2 m): AssRe falls when one object is split over several
tracks, AssPr when one track covers several objects; IDSW counts an object
changing track. On WATO: tracks kept, and the lifted instances' mean tracks
each (SAM2's identity as weak ground truth; it misses splits where the new box
carries a new instance, and by construction favours the instance bonus).
Every change alone on the previous defaults (Chen's gates, 2 s coast), then
stacked:

| | 0061 AssRe / AssPr | IDF1 | IDSW | tracks per object | 1100 AssRe / AssPr | IDF1 | IDSW | WATO tracks | per instance |
|---|---|---|---|---|---|---|---|---|---|
| previous defaults | 0.42 / 0.96 | 0.36 | 33 | 1.79 | 0.69 / 0.98 | 0.61 | 15 | 2,757 | 2.39 |
| circle NMS, every CenterPoint head | 0.42 / 0.96 | 0.36 | 28 | 1.69 | 0.68 / 0.97 | 0.62 | 13 | 2,584 | 2.36 |
| GIoU cost | 0.48 / 0.93 | 0.40 | 22 | 1.50 | 0.74 / 0.98 | 0.64 | 10 | 2,039 | 2.24 |
| never terminate | 0.42 / 0.96 | 0.36 | 33 | 1.79 | 0.70 / 0.98 | 0.62 | 14 | 2,732 | 2.42 |
| STWO re-linking | 0.46 / 0.93 | 0.39 | 26 | 1.57 | 0.74 / 0.98 | 0.64 | 11 | 2,372 | 2.31 |
| GIoU + never terminate | 0.48 / 0.93 | 0.40 | 22 | 1.50 | 0.78 / 0.98 | 0.66 | 9 | 1,982 | 2.26 |
| + circle NMS, vehicle heads | 0.48 / 0.92 | 0.40 | 18 | 1.48 | 0.77 / 0.97 | 0.66 | 9 | 1,815 | 2.21 |
| **+ STWO (shipped)** | 0.49 / 0.93 | 0.41 | 17 | 1.43 | 0.77 / 0.97 | 0.66 | 9 | 1,746 | 2.21 |

Shipped against previous: HOTA 0.34 → 0.37 and 0.60 → 0.63; false tracks
46 → 35 and 19 → 11; frame recall unchanged (0.32, 0.60), precision
0.72 → 0.74 and 0.81 → 0.82; parked / moving accuracy 0.78 → 0.80 and 0.88
both. On WATO the median owned span is 1.5 s (0.7 s before), p90 8.2 s
(3.6 s), and 16 tracks last over 30 s (9). Tracking the 11 WATO chunks takes
80 s instead of 30 s, on CPU.

- **GIoU** (SimpleTrack's −0.5 for every class) is the largest single gain: a
  one-sided sliver beside its track's whole box has IoU 0 but a GIoU that
  still ranks it. It costs 0.03 AssPr on scene-0061 (tracks that now cover a
  neighbour at times).
- **Never terminating** does nothing alone: a coasting track's drifted
  prediction still fails Chen's IoU and volume gates. With GIoU it raises
  scene-1100's AssRe 0.74 → 0.78 (ego stationary: objects occluded and seen
  again near where they were).
- **Circle NMS.** CenterPoint's pedestrian head (0.42 m) costs scene-1100
  frame recall 0.60 → 0.58: it removes real pedestrians walking side by side.
  Its truck and bus heads cut scene-0061's switches (22 → 18). Shipped with
  the car, truck and bus heads only, it suppresses 205 of 5,500 fused boxes on
  scene-0061, 71 of 4,867 on scene-1100, and 5,504 of 90,800 (6%) on WATO,
  without changing frame recall. The motorcycle / bicycle head is left out
  untested (too few boxes).
- **STWO** on the previous tracker recovers about half of GIoU's gain. On top
  of GIoU and never terminating, few sequential splits are left for it: it
  fuses 15 of 173 tracks on scene-0061, 5 of 79 on scene-1100, and 2-55 per
  WATO chunk. Its metric (BEV IoU, 3D IoU or GIoU), class gate and
  shared-instance admission change nothing measurable on the two scenes.
- **The instance bonus** on the GIoU cost: 0 or 1 score the same on the
  ground truth (AssRe 0.49 / 0.48, 0.74 / 0.75); kept at 1.0.

### What is left

For each ground-truth object in several tracks, its tracks in time order:
pairs alive at once (concurrent) or one after the other (sequential, by the
gap between them).

| | 0061 split objects | concurrent | sequential (≤ 1 s / 1-2 s / > 2 s) | 1100 split objects | concurrent | sequential |
|---|---|---|---|---|---|---|
| previous defaults | 23 / 42 | 12 | 21 (10 / 5 / 6) | 11 / 25 | 8 | 8 (5 / 0 / 3) |
| GIoU + never terminate + NMS | 13 / 42 | 14 | 6 (2 / 0 / 4) | 11 / 25 | 14 | 1 |
| shipped | 13 / 42 | 13 | 5 (1 / 0 / 4) | 11 / 25 | 15 | 0 |

Sequential splits are gone but for gaps over 2 s, beyond STWO's two 1 s
horizons. The concurrent pairs are long-lived (the shorter track 52 frames at
the median on scene-0061, 71 on scene-1100), 2.2-2.6 m apart at the median
with IoU 0, mostly pedestrians and motorcycles: largely neighbours in a
group, which the eval's 2 m match (all fused scores tie) assigns to one
object at some instants and the other at others. Only the closest tenth
(≤ 0.5 m apart) look like one object's duplicate tracks.

## Chen's gates (cost `chen`)

Measured with a 2 s coast, before GIoU became the default. Step F still uses
these gates.

A track is *true* when most of its matched instants hit one object, *false*
when most hit nothing. Purity is the share of a track's matches on its main
object; "switched" counts tracks under 0.9.

| scene-0061 | frame R / P | true / false tracks | tracks per object (in one) | switched |
|---|---|---|---|---|
| Chen's gates (IoU ≥ 0.05, volume ratio ≥ 0.3) | 0.30 / 0.74 | 91 / 58 | 2.59 (0.33) | 0.02 |
| no volume gate | 0.31 / 0.72 | 70 / 54 | 2.32 (0.37) | 0.15 |
| no shape gates | 0.32 / 0.71 | 47 / 45 | 1.50 (0.69) | 0.09 |
| **shared lifted instance opens the shape gates** | 0.32 / 0.72 | 61 / 46 | 1.79 (0.45) | 0.06 |
| same, instance bonus 3 | 0.32 / 0.72 | 64 / 46 | 1.83 (0.45) | 0.04 |

| scene-1100 | frame R / P | true / false | tracks per object (in one) | switched |
|---|---|---|---|---|
| Chen's gates | 0.58 / 0.74 | 56 / 28 | 2.64 (0.32) | 0.03 |
| no shape gates | 0.60 / 0.73 | 32 / 21 | 1.58 (0.62) | 0.11 |
| **shared instance opens the shape gates** | 0.60 / 0.73 | 38 / 21 | 1.68 (0.52) | 0.00 |
| same, instance bonus 3 | 0.60 / 0.73 | 41 / 21 | 1.80 (0.44) | 0.00 |

Chen's IoU and volume gates split tracks of one-sided and thin boxes (a 0.3 m
shift between two pedestrian slivers is IoU 0); dropping them halves the
fragmentation but lets tracks jump between neighbours. Letting SAM2's identity
(a shared lifted instance) open them keeps most of the gain without the jumps.
"True / false" counts shrink as fragments merge; compare false counts.

## Motion state

Per object, its dominant track's state against the ground truth's (3DAL's
rule over the object's life: parked iff < 1 m net and never > 1 m/s), with the
shared-instance association above (Chen's gates; with the shipped
association, 33 / 41 and 22 / 25). Objects whose track has < 7 frames are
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
against the change, shipped association and confirmation:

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

## Defaults on all three bags

| | scene-0061 | scene-1100 | WATO (11 chunks, linked) |
|---|---|---|---|
| tracks kept / short weak dropped | 98 / 60 | 52 / 22 | 1,746 / 1,187 |
| moving / parked / unknown | 48 / 39 / 11 | 29 / 17 / 6 | 1,097 / 351 / 298 |
| frame recall / precision | 0.32 / 0.74 | 0.60 / 0.82 | — |
| fused proposals' recall / precision | 0.32 / 0.71 | 0.60 / 0.81 | — |

63% of WATO's kept tracks read as moving (53% under the previous
association, whose shorter tracks were more often "unknown"). Whether that is
the traffic or one-sided far boxes drifting more than 1 m needs the WATO track
tags. WATO also drops 174 tracks only the non-owning chunk saw. Its tracks are
short: the owned span is 1.5 s at the median and 8.2 s at p90, linked or not,
so on WATO fragmentation inside a chunk matters more than the seams.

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

Measured with Chen's gates and a 2 s coast.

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

On nuScenes (one chunk each) nothing changes: every number above the WATO
column is the same before and after.

### A seam against ground truth

Measured with Chen's gates and a 2 s coast.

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

## Appearance

2026-11-12. Both nuScenes GT scenes and scene-0061 as two chunks, on the
2026-11-07 `*_new` arms' masks and proposals (isolated roots, scripts and
results: `data/artifacts/eval_runs/2026-11-12_appearance/`). Two small
scenes, one of them at night (scene-1100): not WATO accuracy.

### Which descriptor

How well a descriptor tells one object's masklets (another camera, or a new
masklet after SAM2 lost it) from those of same-class objects that come
within 3 m of it. AUC over masklet pairs labelled through nuScenes GT (106
same / 258 different pairs on scene-0061, 59 / 51 on scene-1100), 16 images
per masklet, DINOv2 ViT-L/14 throughout
(`descriptor_variants/`):

| Descriptor | Compared by | scene-0061 | scene-1100 |
|---|---|---|---|
| CLS of the bbox crop, Resize(224) + CenterCrop(224) (before) | mean per masklet (before) | 0.65 | 0.66 |
| same | closest pair | 0.73 | 0.78 |
| CLS of the crop resized to a 224 square | mean per masklet | 0.72 | 0.71 |
| same | closest pair | 0.83 | 0.89 |
| patch tokens under the mask, 224 square (FFA; now) | mean per masklet | 0.80 | 0.70 |
| same | closest pair (now) | 0.90 | 0.87 |
| FFA at 336 (the papers' size) | closest pair | 0.90 | 0.89 |
| CLS of the crop with the background zeroed, 336 | closest pair | 0.81 | 0.80 |

- Keeping every image's descriptor and comparing by the closest pair is
  worth more than any change of descriptor (+0.08 to +0.18).
- The centre crop cost about 0.1: it cuts the ends off a wide or tall object.
- FFA and the square crop's CLS are level over the two scenes (FFA's paper
  finds the same split on its own data). FFA is kept because the mask picks
  its tokens: two overlapping masks in one bounding box get different
  descriptors, and the CLS of the crop cannot tell them apart.
- 224 and 336 are level; 224 costs 2.25× fewer tokens.
- Across cameras the descriptors are much weaker at night: against every
  same-class object of the scene, cross-camera pairs score 0.96 on
  scene-0061 and 0.70 on scene-1100, same-camera pairs 1.00 and 0.89.

### The threshold

θ_emb calibrated from the bag's own pairs (`appearance.calibrate`), against
the same equal-error rule on GT-labelled pairs (16 images per masklet, class
groups): 0.135 against 0.151 on scene-0061, 0.153 against 0.150 on
scene-1100. The pipeline's own labels put the threshold where ground truth
does. As tracking runs it (every image, up to 100 per masklet, same class
only):

| | scene-0061 | scene-1100 | scene-0061, two chunks |
|---|---|---|---|
| θ_emb | 0.116 | 0.126 | 0.114 |
| same-object / different-object pairs | 80 / 1,003 | 29 / 251 | — |
| pairs on the wrong side, each kind | 19% / 18% | 31% / 31% | — |

At that threshold a fifth (scene-0061) to a third (scene-1100, night) of
different objects sharing an image look alike, which is why appearance only
counts inside the distance gate.

### What it changes

Current tracker (GIoU cost, never-terminating tracks, circle NMS, STWO),
appearance off against on in each place:

| scene-0061 | off | re-link (default when on) | association | both |
|---|---|---|---|---|
| IDSW | 25 | 25 | 26 | 25 |
| IDF1 | 0.411 | 0.412 | 0.404 | 0.407 |
| AssRe / AssPr | 0.481 / 0.925 | 0.483 / 0.920 | 0.469 / 0.917 | 0.470 / 0.915 |
| tracks per object (in one) | 1.51 (0.65) | 1.51 (0.65) | 1.47 (0.65) | 1.44 (0.67) |
| tracks switching objects | 0.086 | 0.105 | 0.089 | 0.091 |

| scene-1100 | off | re-link | association | both |
|---|---|---|---|---|
| IDSW | 7 | 6 | 15 | 15 |
| IDF1 | 0.667 | 0.675 | 0.667 | 0.667 |
| AssRe / AssPr | 0.780 / 0.974 | 0.791 / 0.974 | 0.781 / 0.953 | 0.781 / 0.953 |
| tracks per object (in one) | 1.42 (0.62) | 1.38 (0.65) | 1.58 (0.58) | 1.58 (0.58) |
| tracks switching objects | 0.061 | 0.062 | 0.121 | 0.121 |

| scene-0061, two chunks | off | re-link | association | both |
|---|---|---|---|---|
| IDSW | 25 | 24 | 24 | 23 |
| IDF1 | 0.415 | 0.416 | 0.413 | 0.418 |
| AssRe / AssPr | 0.485 / 0.924 | 0.485 / 0.924 | 0.491 / 0.919 | 0.492 / 0.915 |
| seam crossings kept in one track | 11 / 13 | 11 / 13 | 11 / 13 | 11 / 13 |

Frame recall and precision don't move (appearance changes identities, not
boxes). In the re-link it is within noise of off; in the per-frame
association it doubles scene-1100's switches, by handing a track a
look-alike neighbour inside the 2 m gate. Hence off by default, and
association off when on.

### Why it changes so little

Each ID switch of the appearance-off run, by whether the old and the new
track ever exist at once, and what their masklets say (`switch_diag.py`):

| | scene-0061 | scene-1100 |
|---|---|---|
| ID switches | 25 | 7 |
| between two tracks alive at once | 19 | 7 |
| … that share a masklet / look alike / look different | 6 / 6 / 7 | 2 / 5 / 0 |
| one track after the other | 6 | 0 |
| … that share a masklet / look alike / look different | 2 / 2 / 2 | — |

Re-identification joins a track that ended to one that starts later. Three
quarters of scene-0061's switches and all of scene-1100's are instead
between two tracks running side by side on one object, which neither the
association nor the re-link may fuse (their lives overlap). In 19 of those
26 the two tracks share a masklet or look alike: the evidence that they are
one object is there, but the step that would use it (fusing concurrent
duplicate tracks) does not exist. The four sequential switches appearance
or a shared masklet could join have gaps of 1.3-2.9 s and 1.6-3.4 m, outside
the re-link's 1 s horizon or its 2 m gate.

### With confirmation (2026-11-22)

The re-link mode re-scored on the tracker with MS3D++ confirmation and
lifted-instance verification on (the defaults since 2026-11-17), same
proposals, isolated roots (`data/artifacts/eval_runs/2026-11-22_speedups/`):

| | scene-0061 off | re-link | scene-1100 off | re-link |
|---|---|---|---|---|
| re-link fusions | 5 | 12 | 2 | 3 |
| IDSW | 19 | 18 | 8 | 8 |
| IDF1 | 0.432 | 0.433 | 0.667 | 0.666 |
| AssRe / AssPr | 0.503 / 0.922 | 0.503 / 0.920 | 0.786 / 0.977 | 0.786 / 0.977 |
| HOTA (DetA) | 0.382 (0.301) | 0.382 (0.301) | 0.651 (0.546) | 0.651 (0.545) |

Still within noise of off: of the seven extra fusions on scene-0061 one
removes a switch. `eval_tracks.py` calls 14 of its 18 remaining switches
(7 of scene-1100's 8) early terminations; the section above is why
appearance doesn't join them. Off by default stands.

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

## Symptom profile baseline (2026-11-25)

Tracks as of 2026-11-23, scored by the symptom profile
(`wato_common.eval.symptoms`, `GLOSSARY.md`; per-bag output in
`data/artifacts/eval_runs/2026-11-25_symptom_profile/`), 2 m matching. Its
IDSW events and their cause are the ones `eval_tracks.py`'s switch causes
describe.

| | 0061 | 1100 | May 30 | July 7 |
|---|---|---|---|---|
| IDSW (early termination / wrong association) | 20 (16 / 4) | 8 (7 / 1) | – | – |
| false positives: Bkg / Loc / Dupe | 68 / 32 / 2 | 26 / 45 / 3 | – | – |
| frames with overlapping boxes (GT 27.0%, 0%) | 11.1% | 5.1% | 10.4% | 2.3% |
| centre second difference p90 (m / frame) | 1.16 | 1.10 | 1.13 | 1.23 |
| heading change p90 (° / frame, modulo 180°) | 42.1 | 63.5 | 54.9 | 41.6 |

Tracks store each frame's box as proposed (the visible-face fit), not the
filtered state, so their jitter is the proposals'; refined labels remove it
(`docs/label_refinement_measurements.md`, "Symptom profile baseline").

## Class gate (2026-11-27)

Association used to ignore class: a box could continue any track its
geometry fitted. On the 2026-11-24 VLS-128 drive, 87 of 492 tracks mixed
boxes of two known classes (35 car + pedestrian, 34 car + truck). In one of
them, a pedestrian's track beside a parked truck took the truck's lifted
box for 61 frames. Its class voted pedestrian, and it was refined at
7.0 × 3.4 × 4.2 m.

`association.class_consistent` (on when this was measured, off since
2026-12-22: last part of this section) never matches a box to a track of
another known class, the per-class association of AB3DMOT and SimpleTrack
(one tracker per class) and of CenterPoint (a pair of different classes is
infeasible). A class-less box (lidar_mos only) may continue any track, and
a class-less track takes the first class it is given. The re-link already
kept known classes apart.

Same proposals (`2026-11-25_size_gate/ext` on nuScenes, the real tree's on
Nov 24), the shipped label_refinement
(`data/artifacts/eval_runs/2026-11-26_class_gate/`, `base` vs `cls`):

| | 0061 off | 0061 on | 1100 off | 1100 on |
|---|---:|---:|---:|---:|
| HOTA / DetA / AssA | 0.366 / 0.281 / 0.475 | 0.359 / 0.274 / 0.471 | 0.643 / 0.542 / 0.763 | 0.650 / 0.543 / 0.777 |
| IDF1 | 0.410 | 0.402 | 0.684 | 0.690 |
| IDSW / Frag | 18 / 54 | 16 / 51 | 6 / 42 | 6 / 42 |
| objects in one track | 0.675 | 0.725 | 0.760 | 0.800 |
| tracks true / false | 43 / 20 | 43 / 20 | 28 / 5 | 28 / 5 |
| refined recall / precision | 0.345 / 0.830 | 0.338 / 0.823 | 0.598 / 0.883 | 0.598 / 0.885 |
| tracks mixing known classes | 11 | 0 | 5 | 0 |

- **0061's loss is one pedestrian.** It had two tracks at once, from two
  lifted boxes on it from 9.45 s. Without the gate, a car box pulled the
  second track off the person after 9 frames. With it, the second track
  stays on the person and takes the one LiDAR-verified frame, at the end.
  The first track's 99 frames before then are unconfirmed and dropped
  (12 → 4 hits on that object). Every other object's hits are within one.
- **The objects stay in one track more often** on both scenes, and 0061
  has two fewer identity switches.

On Nov 24 (no ground truth), 492 → 501 tracks and 1 track mixing classes
(rows of another class 1,060 → 38). That track is a vehicle called car in
chunk 0000 and truck in the next two, joined by the cross-chunk link, which
doesn't compare classes. The truck and the pedestrian beside it are now two
tracks. The pedestrian (188 frames) has no LiDAR-verified frame of its own,
so confirmation drops it: the old track's 32 confident frames were all
the truck's.

**Off by default since 2026-12-22.** On the one labelled WATO chunk
(2026-07-07 bag, chunk 0005: 28 s, 45 objects, 43 of them cars, 5,804 scored
boxes; refined labels, SLF off, 2 m matching) the gate takes ID switches from
23 to 93 and AssA from 0.773 to 0.750. Recall is unchanged at 86.7% and
IoU ≥ 0.5 moves −0.2 points [−0.6, 0.0]. Most of the added switches are two
objects whose class alternates between car and truck from frame to frame: each
change ends the track. nuScenes didn't show it, having few such objects.

The case the gate was written for, a pedestrian's track taking a parked
truck's box, is therefore possible again. The labelled chunk has no
pedestrians, so it doesn't measure that side. Turn the gate back on once each
track's class is stable before association.

## Whole-track existence (2026-12-22)

proposal_generation lets in a detector box nothing else matched only at score
≥ 0.6. Lowering that cutoff lets the rest start tracks of their own: ID
switches 23 → 95 on the labelled WATO chunk. Two changes instead ask the
question of a track: `gaps` fills the frames a track missed from those boxes,
and `existence` judges a vehicle track on everything seen over its life, in
place of confirmation's count of good frames.

Labelled WATO chunk (2026-07-07 bag, chunk 0005, 43 cars; chunks 0004–0006 on
step-free poses; refined labels, SLF off, 2 m matching). Differences are
paired over objects, 95% intervals:

| | recall | IoU ≥ 0.5 | IoU ≥ 0.7 | unmatched boxes | IDSW | AssA |
|---|---:|---:|---:|---:|---:|---:|
| before | 86.5 | 72.4 | 39.9 | 999 | 16 | 0.830 |
| `gaps` | 89.1 | 74.0 | 40.2 | 1,060 | 16 | 0.847 |
| `gaps` + `existence` | 85.6 | 72.3 | 39.9 | 481 | 0 | 0.859 |
| `gaps` − before | +2.6 [+1.3, +4.4] | +1.6 [+0.6, +3.1] | +0.3 [0.0, +0.7] | | | |
| `existence` − `gaps` | −3.5 [−7.6, −0.6] | −1.7 [−4.5, 0.0] | −0.3 [−1.0, 0.0] | | | |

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
- **`existence` is off.** It halves the unmatched boxes. Looked at in the
  images, about 550 of the boxes it drops are on hedges, signs, poles, a tree
  and a rock. But about 150 are on real cars nobody labelled, and it loses 7
  or 8 labelled cars, all half hidden behind others: the detector never saw
  them and few beams reached them, which is also what a hedge looks like.
  Judging separately by the share of the beams at a box that something nearer
  stopped changed nothing (one box of 5,594).
- **nuScenes can't measure `existence`**: 86 and 29 vehicle tracks are under
  `min_tracks`, so confirmation decided there.
- Letting low-scored boxes also start tracks, judged by `existence`, was
  prototyped: about 0.1 points of recall, not worth the tracks.
