# label_refinement: measurements behind the defaults

The measurements behind label_refinement's defaults. The behaviour itself is in
the component README. Scored with `src/label_refinement/scripts/eval_refined.py`
against nuScenes ground truth: scene-0061 (ego driving) and scene-1100 (ego
stationary), tracks from tracking's defaults. Owned frames only, matched within
2 m at the annotated instants. "Tracked" is the track's box as proposed;
errors are medians on matched boxes, prediction − ground truth.

Paths under `data/artifacts/eval_runs/` name local, gitignored run
directories that no longer exist; the text records what their scripts and
tables showed.

## Before and after

Tracks from the current defaults (proposal_generation's fragment filter
included). Phase 3 is the training-free refinement (`slf.enabled: false`), the
shipped default since "SLF off by default" (at the end); the SLF rows are with
it on.

| scene-0061 | recall | precision | IoU | centre | Δl | Δw | Δh | Δz |
|---|---|---|---|---|---|---|---|---|
| tracked, all | 0.32 | 0.72 | 0.12 | 0.28 | −0.51 | −0.51 | −0.30 | −0.29 |
| Phase 3, all | 0.35 | 0.77 | 0.17 | 0.25 | −0.31 | −0.40 | −0.18 | −0.12 |
| SLF, all | 0.34 | 0.77 | 0.34 | 0.28 | −0.22 | −0.16 | −0.09 | −0.18 |
| tracked, 30-50 m | 0.08 | 0.31 | 0.13 | 0.65 | −2.11 | −0.93 | −0.22 | −0.46 |
| Phase 3, 30-50 m | 0.10 | 0.42 | 0.26 | 0.50 | −0.68 | −0.21 | −0.15 | −0.13 |
| SLF, 30-50 m | 0.10 | 0.42 | 0.38 | 0.27 | −1.11 | −0.27 | +0.07 | −0.33 |
| tracked, car | 0.52 | – | 0.19 | 0.80 | −0.61 | −0.36 | −0.28 | −0.28 |
| Phase 3, car | 0.64 | – | 0.34 | 0.61 | −0.07 | −0.22 | −0.06 | −0.08 |
| SLF, car | 0.64 | – | 0.35 | 0.49 | −0.07 | −0.22 | −0.06 | −0.06 |
| tracked, pedestrian | 0.25 | – | 0.07 | 0.18 | −0.37 | −0.52 | −0.34 | −0.24 |
| Phase 3, pedestrian | 0.25 | – | 0.11 | 0.17 | −0.32 | −0.44 | −0.34 | −0.23 |
| SLF, pedestrian | 0.25 | – | 0.31 | 0.18 | −0.15 | −0.10 | −0.09 | −0.15 |
| tracked, truck | 0.53 | – | 0.38 | 0.55 | −0.76 | −0.56 | −0.21 | −0.76 |
| Phase 3, truck | 0.60 | – | 0.26 | 0.43 | −0.22 | +0.25 | −0.10 | −0.09 |
| SLF, truck | 0.60 | – | 0.44 | 0.43 | −0.89 | −0.40 | −0.10 | −0.63 |

| scene-1100 | recall | precision | IoU | centre | Δl | Δw | Δh | Δz |
|---|---|---|---|---|---|---|---|---|
| tracked, all | 0.60 | 0.81 | 0.15 | 0.23 | −0.33 | −0.37 | −0.19 | −0.41 |
| Phase 3, all | 0.60 | 0.83 | 0.21 | 0.23 | −0.26 | −0.32 | −0.13 | −0.38 |
| SLF, all | 0.60 | 0.83 | 0.27 | 0.27 | +0.09 | −0.04 | −0.12 | −0.38 |
| tracked, car | 0.70 | – | 0.25 | 1.00 | −1.81 | −0.23 | −0.29 | −0.04 |
| Phase 3, car | 0.72 | – | 0.29 | 0.58 | −0.86 | −0.07 | +0.06 | +0.24 |
| SLF, car | 0.72 | – | 0.29 | 0.52 | −0.86 | −0.18 | −0.07 | +0.24 |
| tracked, pedestrian | 0.61 | – | 0.12 | 0.11 | −0.12 | −0.39 | −0.17 | −0.49 |
| Phase 3, pedestrian | 0.62 | – | 0.13 | 0.11 | +0.04 | −0.38 | −0.14 | −0.49 |
| SLF, pedestrian | 0.62 | – | 0.24 | 0.22 | +0.22 | +0.07 | −0.14 | −0.49 |

Phase 3 fixes cars' length (−0.6 / −1.8 m to −0.1 / −0.9 m). SLF then gives
pedestrians their width (Δw −0.44 → −0.10 m, IoU 0.11 → 0.31 on scene-0061,
0.13 → 0.24 on scene-1100) and trucks their extent (0.26 → 0.44), and
recentres far boxes (30-50 m centre error 0.50 → 0.27 m). Recall and precision
don't move: SLF reshapes boxes, it doesn't add or drop any. Cars barely change
on these scenes: most are near enough that Phase 3's box already matches their
masks, and the gate leaves those alone. 38 trucks' length error goes the wrong
way while their IoU rises: a few long trucks dominate the median.

## SLF

Measured before proposal_generation's deformable boxes made pedestrians
person-sized; pedestrians have since left `slf.classes` ("SLF without
pedestrians", below).

Per-track comparison: the boxes with and without the track's fit, against the
same ground-truth box at each labelled instant (the one nearest the Phase 3
box), mean IoU over the matched instants, every fit kept (no gate):

| class (both scenes) | tracks | Phase 3 | SLF, every fit | better / worse (±0.02) |
|---|---|---|---|---|
| pedestrian | 63 | 0.13 | 0.25 | 56 / 2 |
| car | 32 | 0.33 | 0.30 | 9 / 16 |
| truck | 17 | 0.31 | 0.34 | 7 / 8 |
| bus | 1 | 0.08 | 0.28 | 1 / 0 |
| bicycle, motorcycle | 8 | 0.21 | 0.24 | 2 / 3 |

With the shipped gate: pedestrians 0.13 → 0.25 (57 fits kept), vehicles
0.32 → 0.34 (9 kept), two-wheelers unchanged (1 kept).

- **The gate.** A vehicle whose Phase 3 box was one-sided (2.2 × 0.9 m,
  1.4 × 0.1 m) grows to car size and gains most (IoU 0.18 → 0.59,
  0.01 → 0.47); its silhouette residual falls by 0.3-0.6. One whose box was
  already full-size is mostly shrunk to masks drawn tight (height 2.1 → 1.7 m,
  width 2.1 → 1.5 m) and loses; its residual moves by under 0.1. Keeping a
  vehicle's fit only when the residual falls by ≥ 0.15 takes vehicles from
  0.323 to 0.344 (9 of 50 kept; 0.329 at a 0.25 m point gate, which dropped a
  truck that gained 0.19); 0.1 does the same with 12 kept.
- **Pedestrians keep every fit.** Their silhouette residual barely moves
  (median gain −0.03), yet 56 of 63 gain: the boxes grow from 0.48 × 0.22 m
  (a sliver of returns) to 0.74 × 0.64 m. Without the mask term (points and
  prior only; measured before the two placement fixes below) pedestrians
  reached 0.249 on scene-0061 but dropped to 0.109 on scene-1100 (0.118
  before), against 0.263 and 0.140 with it: the prior does most of the work
  on the driving scene, the masks keep the stationary one from going wrong.
- **A pedestrian's box keeps its observed centre and encloses its returns.**
  Grown from its near corner, as a vehicle's, it landed 0.28 m too far from
  the ego radially on scene-1100 and 0.19 m sideways (the observed box: 0.01
  and 0.05 m), and pedestrian IoU there stayed 0.13. Centred, then with
  returns only needing to be inside the box, it reaches 0.24 (centre error
  0.22 m): the returns are on the person's front, inside the ground truth's
  box, not on its faces.
- **Synthetic check** (`tests/test_slf.py`): a 4.5 × 1.8 × 1.5 m car seen by
  the LiDAR only on its rear face and by four cameras comes out 4.44 × 1.98 ×
  1.61 m, silhouette residual 0.54 → 0.09.
- **Runtime.** One track at a time, a fit took 0.64 s and building its views
  0.14 s (RTX 4090, 16 views of 48 × 48 rays, 32 samples per ray, 150 steps):
  the GPU sat at 15%, each step's cost being its launches. Fitting 32 tracks
  at once (`batch_tracks`), each on its own loss, gives the same boxes (same
  fits kept, same scores) in 48 s instead of 110 s on scene-0061 (133 fits)
  and 28 s instead of 67 s on scene-1100 (71); building the views is most of
  what is left.

## Heading

`eval_refined.py`'s `yaw`: |heading − ground truth's| mod π, median / p90 in
degrees, on the cached tracks of both scenes (of 2026-11-03); vehicles split
by the ground truth's motion state. "Fixed" is SLF with Phase 3's heading (the previous
behaviour), "fit" the heading correction (`fit_yaw_classes`), "+ gate" with
`heading_speed_z: 3` too (the shipped defaults).

| scene-0061 | GT boxes | tracked | fixed | fit | fit + gate |
|---|---|---|---|---|---|
| parked vehicles | 190 | 3.6 / 25.0 | 14.4 / 65.9 | 1.3 / 65.9 | 1.3 / 57.8 |
| moving vehicles | 89 | 22.3 / 86.4 | 3.2 / 14.2 | 3.4 / 12.9 | 3.4 / 12.9 |
| truck | 113 | 3.5 / 19.1 | 14.4 / 36.5 | 1.4 / 36.5 | 0.8 / 16.8 |
| car | 160 | 15.8 / 55.5 | 3.1 / 35.8 | 3.1 / 35.8 | 2.9 / 24.5 |

| scene-1100 | GT boxes | tracked | fixed | fit | fit + gate |
|---|---|---|---|---|---|
| parked vehicles | 76 | 4.7 / 33.3 | 2.4 / 2.4 | 3.2 / 3.2 | 3.2 / 3.2 |
| moving vehicles | 158 | 11.2 / 46.1 | 3.2 / 14.8 | 3.2 / 14.8 | 4.0 / 14.8 |
| car | 196 | 6.9 / 47.3 | 2.4 / 14.8 | 3.2 / 14.8 | 3.2 / 14.8 |

- **A fixed heading made the size absorb its error.** Scene-0061's parked
  truck (`0000-54`, 25 labelled instants) was boxed 14.4° off from its
  accumulated points; the fit turns it to 0.3°, truck IoU 0.44 → 0.50 and
  centre error 0.43 → 0.35 m. On the synthetic car of `tests/test_slf.py`, a
  10° heading error left fixed fits 4.06 × 2.39 m (silhouette residual
  0.126); fitted, the heading returns to 0.7° and the box to 4.47 × 1.97 m
  (0.088), and a correct start stays within 0.2°. Moving vehicles' centre
  error on scene-0061 fell 0.63 → 0.50 m. Scene-1100's one parked car moved
  2.4° → 3.2°.
- **One angle per track** (`yaw_knot_spacing_s: null`) did about as well:
  scene-0061 cars 3.9° and movers 3.6° against 3.1° and 3.4° with 2 s knots,
  scene-1100 identical.
- **Stepping and keeping the best step.** At Adam's fixed rate the heading
  and size kept moving: started at the correct heading, the last step was 4°
  off and its loss 13% above the best. Each track keeps its lowest-loss step,
  and which end of the box is nearer the ego stays Phase 3's (letting it
  flip as the heading crossed zero jumped the box sideways).
- **The gate.** Parked vehicles that tracking called moving took velocity
  headings 25-80° off: their box centres jitter as their visible faces
  change, path length 15-50× net displacement, local speeds 0.5-1.9 m/s.
  Requiring the speed to be ≥ 3 standard errors of the local fit's velocity
  cut scene-0061's truck p90 36.5 → 16.8° and car p90 35.8 → 24.5°, and cost
  scene-1100's moving vehicles 0.8° at the median (a car crawling at
  0.26 m/s median over 19 s). At 2 standard errors the tails didn't move.
- **What is left.** The parked-vehicle p90 is one parked car tracked as
  moving (`0000-154`) whose heading is 67° off: undirected, it is the mean of
  its denser frames' headings mod π, and those mix boxes whose length and
  width are swapped (a one-face view's minimum-area fit), which a mod-π mean
  can't undo. Its SLF fit isn't kept, and its error exceeds the 30° cap. A
  pedestrian's heading isn't fitted (its median error is 38-69°: its
  footprint is near-square).

These are 12-19 matched vehicles per scene.

**Where the heading errors came from** (diagnosed 2026-11-05, before the fit):

- *The minimum-area rectangle fits the observed envelope.* An L-shaped view
  of a 4.5 × 1.8 m car (corners (−2.25, −0.9), (2.25, −0.9), (−2.25, 0.9))
  fits at 0°; one more return at (2.45, −0.5), 0.45 m from the edge, turns
  it to −16.6°. MODEST's edge-closeness criterion (its released code, 0.1°
  steps) keeps 0° there.
- *But the criterion wasn't the parked truck's problem; its points were.* On
  `0000-54`'s accumulated cloud (25,172 points over 264 frames, after the
  region, voxel and largest-group selection) the minimum-area fit is 14.43°
  off, MODEST closeness 14.42°, LISO's 5° closeness 13.32°, and minimum area
  on the cloud cropped to the ground-truth box (15,517 points) 1.12°: other
  structure connected to the truck survives the largest-group filter. The
  silhouette fit corrects it without touching the points.
- *A velocity heading follows the visible centre.* A car moving straight at
  1 m/s whose observed box centre also drifts 0.3 m/s sideways (its visible
  faces changing) gets a 16.7° heading from `refine_moving`'s local fit; a
  longer window can't remove a systematic drift.
- On the cached WATO bag, all 44,700 directed rows (of 62,234 owned
  car / truck / bus rows) are velocity headings; WATO has no heading ground
  truth.

Not done: better parked support (lifted instances' own points rather than
everything in the region), closeness seeds, LISO-style trajectory smoothing
before the velocity heading.

### One heading model per track (2026-11-23)

Before, each frame of a non-parked track took its velocity heading when it
passed the motion test and the track's mean box heading (mod π) otherwise. On
the two WATO bags, 93% (May 30) and 91% (July 7) of the > 20° frame-to-frame
heading changes on non-parked vehicles were at a switch between the two, and
so were all but six of the 180° front flips. Now a track with any frame
passing the test takes its heading from those frames: obtuse steps turned by π
(3DAL), the front by majority vote (LabelFormer, our reading; its details are
in its unread supplement), other frames interpolated in time or held at the
ends. Same tracks, HEAD's `refine.py` against the new one, SLF on.

Owned consecutive frames (< 0.25 s apart), all tracks:

| bag | frame pairs | > 20° | 180° flips | tracks with a flip |
|---|---|---|---|---|
| May 30 | 19,763 | 556 → 93 | 469 → 0 | 87 → 0 of 208 |
| July 7 | 59,889 | 629 → 93 | 495 → 0 | 140 → 0 of 555 |
| scene-0061 | 4,746 | 89 → 16 | 92 → 0 | 28 → 0 of 68 |
| scene-1100 | 4,585 | 78 → 10 | 77 → 0 | 14 → 0 of 37 |

Heading error mod π (median / p90, degrees) against nuScenes ground truth,
`eval_refined.py`:

| group | scene-0061 | scene-1100 |
|---|---|---|
| all | 10.8 / 77.7 → 11.4 / 76.9 | 17.4 / 81.5 → 15.9 / 63.7 |
| pedestrian | 43.3 / 82.7 → 20.3 / 75.1 | 54.7 / 81.5 → 40.6 / 73.1 |
| car | 9.4 / 77.7 → 9.0 / 77.7 | 3.2 / 14.7 → 3.2 / 35.5 |
| truck | 1.8 / 20.7 → 3.3 / 35.3 | – |
| vehicle, GT moving | 3.5 / 12.2 → 3.5 / 11.4 | 3.7 / 14.7 → 3.2 / 39.3 |
| vehicle, GT parked | 9.4 / 77.7 → 12.8 / 77.7 | – |

Per vehicle track matched to ground truth, every regression is a vehicle that
barely moves and that tracking calls moving, whose "moving" frames are box
centre jumps as its visible faces change:

- scene-0061: four parked vehicles (ground truth) tracked as moving,
  `0000-100` 26.4 → 45.7°, `0000-59` 13.2 → 30.6°, `0000-27` 7.7 → 13.2°,
  `0000-81` 14.6 → 18.4°, with 24-59% of frames passing the motion test and
  1.6-8.6 m net displacement from centre drift. Before, their box mean set
  most frames.
- scene-1100: `0000-5`, a car creeping 1.6 m in 19 s (ground truth −37.4°
  throughout) whose centre path is 154 m; 8% of its frames pass the test,
  with velocity headings from −78° to −2°, and the track now holds them
  (14.7 → 24.8°).

Ground-truth movers pass the test on 75-100% of frames and are unchanged or
better (truck `0000-10` 20.7 → 3.8°, `0000-70` 8.4 → 5.2°). The share of
moving frames doesn't separate the two groups (a moving truck at 21%, a
parked one at 59%); the regressions are tracking's motion state and the
centre-jump velocity evidence, not the heading model.

### With tracking's size-relative motion test and per-frame crops (2026-11-23)

tracking now calls a track moving only if it moved further than its largest
box side (`docs/tracking_measurements.md`), so those parked vehicles reach
the parked path. That path gathered points inside one rectangle around the
boxes centred within 1 m of their median, a rule written for the old 1 m
motion test: a parked 10 m truck's box centre drifts up to its length, half
its boxes fell outside, and the rectangle cut the truck or took the structure
beside it (`0000-59` aggregated 11.3 × 6.3 × 5.5 m against 10.1 × 2.85 ×
3.6 m). Each frame's points inside its own box (3DAL's static path), merged:

| aggregate box before SLF, IoU | rectangle | per-frame crop |
|---|---|---|
| truck `0000-27` | 0.40 | 0.62 |
| truck `0000-59` | 0.26 | 0.42 |
| car `0000-100` | 0.15 | 0.23 |
| car `0000-81` | 0.70 | 0.72 |
| car `0000-4` (scene-1100) | 0.44 | 0.41 |

`eval_refined.py`, step 1 alone → with the motion test → with the crop too:

| scene-0061 | IoU | centre | yaw med / p90 | recall |
|---|---|---|---|---|
| vehicle, GT parked | 0.32 → 0.16 → 0.46 | 0.67 → 1.02 → 0.29 | 12.8 / 77.7 → 1.1 / 77.7 → 1.1 / 28.2 | 0.53 → 0.58 → 0.66 |
| truck | 0.44 → 0.32 → 0.46 | 0.43 → 0.65 → 0.29 | 3.3 / 35.3 → 0.5 / 3.6 → 1.2 / 3.5 | 0.58 → 0.61 → 0.73 |
| car | 0.34 → 0.38 → 0.38 | 0.71 → 0.65 → 0.65 | 9.0 / 77.7 → 5.3 / 77.7 → 1.8 / 28.2 | 0.62 → 0.66 → 0.66 |
| all | 0.31 → 0.31 → 0.35 | 0.31 → 0.28 → 0.28 | 11.4 / 76.9 → 7.3 / 76.7 → 4.6 / 62.4 | 0.34 → 0.34 → 0.36 |

| scene-1100 | IoU | yaw med / p90 |
|---|---|---|
| car | 0.34 → 0.37 → 0.37 | 3.2 / 35.5 → 2.2 / 3.8 → 2.2 / 3.6 |
| vehicle, GT moving | 0.36 → 0.44 → 0.47 | 3.2 / 39.3 → 2.2 / 4.0 → 2.2 / 4.0 |
| vehicle, GT parked | 0.27 → 0.27 → 0.26 | 3.2 / 3.2 → 3.2 / 3.2 → 3.0 / 3.0 |

Precision on scene-0061 0.80 → 0.81 → 0.82 with five more parked tracks
confirmed. GT-moving vehicles on scene-0061 move 3.5 / 11.4 → 3.5 / 13.7:
truck `0000-70` (1.58 m in 5.2 s) now reads parked and gets one box.
Frame-to-frame > 20° heading changes on vehicles, from the shipped code
before step 1: May 30 461 → 8, July 7 542 → 32 (0 front flips), with 101 and
182 vehicle tracks from the parked path (37 and 79 before).

## Symptom profile baseline (2026-11-25)

The four bags' artifacts as of 2026-11-23, scored by the symptom profile
(`wato_common.eval.symptoms`, `GLOSSARY.md`), 2 m matching. The per-script
JSON and printouts are in
`data/artifacts/eval_runs/2026-11-25_symptom_profile/`.

Against nuScenes ground truth, tracked → refined:

| | 0061 tracked | 0061 refined | 1100 tracked | 1100 refined |
|---|---|---|---|---|
| flips, all matches | 65.8% | 47.9% | 53.8% | 33.9% |
| flips, parked vehicles | 96.9% | 98.4% | 94.7% | 100% |
| false positives: Bkg / Loc / Dupe | 68 / 32 / 2 | 66 / 16 / 1 | 26 / 45 / 3 | 21 / 43 / 2 |
| jitter vs GT, centre p90 (m) | 0.97 | 0.26 | 0.76 | 0.27 |
| jitter vs GT, heading p90 (°) | 62.8 | 14.4 | 66.0 | 12.0 |
| instants with overlapping boxes (GT: 27.0%, 0%) | 10.8% | 43.2% | 2.6% | 71.1% |
| IDSW (early termination) | 20 (16) | 15 (15) | 8 (7) | 6 (5) |

- **Refined parked vehicles all face one way.** A parked track's heading is
  undirected and wrapped into (−90°, 90°] (`refine.py`), so every one facing
  the other half-plane is written backwards; the modulo-180° yaw above
  reports their median error as 1–3°.
- **Refinement makes overlaps.** Instants with overlapping boxes, at DetZero's
  merge thresholds, rise from 10.8% to 43.2% (0061) and from 2.6% to 71.1%
  (1100, whose ground truth has none). It is mostly pedestrian/pedestrian,
  car/car and truck/truck: boxes grown into their neighbours. Without ground
  truth: May 30 10.4% → 28.0% of frames, July 7 2.3% → 7.5%.
- **Jitter is the tracker's.** Refined boxes' centre second difference is
  p90 0.03–0.06 m a frame on all four bags; tracked boxes' is 1.10–1.23 m.

Without ground truth, the refined boxes that declare a front (May 30 45.9%,
July 7 82.8%) agree with the best BEVFusion box of their class group on
96.1% and 96.5% of frames. On nuScenes, 75.2% (0061) and 69.2% (1100):
pedestrians with a velocity front against a detector whose pedestrian
heading is weak.

## Choices

- **Small classes take the median size and aren't aggregated.** With every
  class at the 90th percentile and every parked track aggregated, pedestrian
  boxes came out too long (Δl +0.76 m on scene-0061, +1.34 m on scene-1100,
  IoU 0.07 → 0.16 and 0.12 → 0.05, centre error 0.11 → 0.69 m on scene-1100):
  a standing person still moves, a small object's region collects its
  neighbours, and its high-percentile frames are the ones with most bleed.
- **The parked region ignores stray boxes.** Enclosing every box of a track,
  one parked truck's region took in its neighbour and came out 7.2 × 7.1 m
  (ground truth 6.5 × 2.5; truck IoU 0.17). Only boxes within 1 m of the
  median centre now shape the region: truck IoU 0.26. Still below the tracked
  boxes' 0.38, on 3-4 trucks; recall 0.53 → 0.61.

## Size gate (2026-11-25)

Oversized boxes on the VLS-128 drive came out of proposals: a camera
mask's support bled onto a wall, boxed 10-40 m long. Three things in this
stage then trusted them:
- The parked pool took every point inside every frame's box. One car
  (0003-269) was a 3 × 1.4 m car in 18 of its 22 frames, and 4 frames at
  40 m made its one box 41 × 2.8 × 10 m.
- The bled frames have the most points, so they set the size percentile.
- SLF's views prefer the largest projected box.

proposal_generation's OpenBox gate (`size_gate`) now drops those boxes
before tracking. Applying the same gate here as well (`size_gate`: frames
too big for the track's class give no points, size or SLF view; with
`parked.size_gate`, a pool that fails is refined from the boxes) was measured
on the gated nuScenes
tracks (`data/artifacts/eval_runs/2026-11-25_size_gate/`,
`gate` vs `gate_lr0`):

| | 0061 with | 0061 without | 1100 with | 1100 without |
|---|---:|---:|---:|---:|
| refined recall / precision | 0.319 / 0.782 | 0.333 / 0.817 | 0.559 / 0.880 | 0.559 / 0.880 |
| refined truck recall / IoU | 0.584 / 0.195 | 0.743 / 0.481 | – | – |

- **Here it only took real trucks' evidence.** Of the 222 track frames it
  distrusted on 0061, 138 were trucks over 4.26 m tall only after their
  bottom had been lowered to the ground grid; this stage sees no other
  height. Most of the rest were mis-associated frames.
- **The pool gate was not OpenBox's.** It sent the two 10.1-10.2 m parked
  trucks, whose pools came out just over 1.5 × the truck mean (10.4 m), to
  the per-frame path. OpenBox gates per-frame fits only; its aggregated
  static boxes are not gated.

So both are opt-in and off (`size_gate.max_ratio: null`,
`parked.size_gate.max_ratio: null`).

### The pool gate alone (2026-11-27)

`parked.size_gate` at 1.5 without the frame gate, on the parked pool as it
is now (each frame's lifted returns, L-shape fit), the same proposals and
tracks as the shipped run (`data/artifacts/eval_runs/2026-11-26_class_gate/`,
`base` vs `pool`):

| | 0061 off | 0061 on | Nov 24 off | Nov 24 on |
|---|---:|---:|---:|---:|
| pools rejected | – | 3 | – | 3 |
| refined recall / precision | 0.345 / 0.830 | 0.334 / 0.798 | – | – |
| refined truck recall / IoU | 0.726 / 0.584 | 0.602 / 0.190 | – | – |
| oversized tracks (of them parked pools) | 5 (3) | 2 (0) | 29 (13) | 26 (10) |

On 1100 it rejects nothing. On 0061 it rejects two trucks' pools (truck
0000-59 came out 4.7 m tall, the truth is 6.5 × 2.5 × 3.2 m) and a 7.9 m
sliver of a car. The fallback sizes truck 0000-59 better (5.9 × 2.2 × 3.0 m)
but places it worse: a parked truck's per-frame boxes follow its visible
faces, and truck IoU falls from 0.58 to 0.19. On Nov 24 it shortens three
cars' pools (7.7 → 4.4 m long, 3.9 → 2.8 m and 3.3 → 1.6 m wide). Still off.

Nov 24's 9-11 m parked aggregates are mostly gone without it. On the same
proposals, 13 of 167 parked pools come out oversized, against 28 of 149 on
2026-11-26, since three changes in this stage: each frame's lifted returns
rather than every return in its grown box (`parked.points`), the L-shape fit
(`parked.fit`) and `frames.confident_only`.

## SLF without pedestrians (2026-11-26)

proposal_generation's deformable boxes now extend every pedestrian box to the
class mean (0.73 × 0.67 × 1.77 m), so Phase 3's pedestrians start
person-sized, not as the slivers SLF used to widen ("SLF", above). The
same proposals and tracks (`2026-11-25_size_gate/ext`, the shipped configs)
were refined three ways (`data/artifacts/eval_runs/2026-11-26_contrib/`):
SLF on every class, SLF off, and SLF without `pedestrian`.

Per track SLF reshaped, the SLF box and the SLF-off box against the same
ground-truth box (nearest the SLF-off box, within 2 m):

| tracks SLF reshaped | tracks | IoU, SLF off | IoU, SLF | better / worse (±0.02) | l × w: SLF off · SLF · truth |
|---|---:|---:|---:|---:|---|
| pedestrian, 0061 | 24 | 0.34 | 0.28 | 2 / 19 | 0.73×0.67 · 0.64×0.57 · 0.91×0.75 |
| pedestrian, 1100 | 14 | 0.34 | 0.25 | 0 / 11 | 0.73×0.67 · 0.55×0.58 · 0.80×0.56 |
| car, 0061 | 5 | 0.09 | 0.26 | 3 / 1 | 3.1×0.3 · 4.0×1.5 · 4.7×1.9 |
| car, 1100 | 2 | 0.16 | 0.15 | 0 / 1 | 2.2×1.2 · 3.9×1.6 · 4.5×1.8 |
| truck, 0061 | 3 | 0.37 | 0.48 | 2 / 0 | 10.2×3.8 · 9.2×2.0 · 10.1×2.9 |

SLF shrinks a person-sized box toward masks drawn tight, while the
annotations are wider than the class mean. It still gains where Phase 3's
vehicle box is broken: a sliver, or a pool that took in a neighbour.

`eval_refined.py`, owned frames, within 2 m (recall and precision don't
move: SLF reshapes boxes only):

| | IoU | centre | pedestrian IoU | car IoU | truck IoU |
|---|---:|---:|---:|---:|---:|
| 0061, SLF on every class | 0.36 | 0.22 | 0.32 | 0.53 | 0.48 |
| 0061, SLF off | 0.43 | 0.27 | 0.37 | 0.53 | 0.47 |
| 0061, SLF without pedestrian | 0.44 | 0.22 | 0.37 | 0.53 | 0.48 |
| 1100, SLF on every class | 0.30 | 0.20 | 0.28 | 0.37 | – |
| 1100, SLF off | 0.39 | 0.13 | 0.39 | 0.41 | – |
| 1100, SLF without pedestrian | 0.37 | 0.13 | 0.39 | 0.37 | – |

- **Pedestrian boxes are exactly the SLF-off ones** (1,689 and 2,309 rows);
  every other box is the SLF-on one (one truck differs by 2 mm, a changed fit
  batch on the GPU).
- **The symptom profile only improves.** 0061: moving pedestrians' centre
  jitter p90 0.19 → 0.15 m, heading jitter p90 14.8 → 10.9°, flip rate
  0.22 → 0.21; overlapping pairs 22 → 20. 1100: overlapping pairs 21 → 3.
- **Cars on 1100 still lose 0.04 IoU to SLF**, from its 2 kept car fits;
  0061's 5 kept car fits gain. Vehicles keep SLF until more labelled
  vehicles decide it.

On the 2026-11-24 VLS-128 drive (no ground truth) SLF had reshaped 76 of 82
pedestrian tracks the same way (0.73 × 0.67 → 0.63 × 0.56 m, centre moved
0.06 m); its vehicle fits there mostly shrank parked pools that had taken in
a neighbour (median 5.0 × 2.7 → 4.0 × 1.7 m; 22 of 24 oversized tracks
brought under the gate's limit).

## Geometry from confident frames only (2026-11-26)

`frames.confident_only` (on): a track's size, heading, path, parked pool and
SLF views come only from the frames tracking marks `confident`. Same
proposals and tracks in both arms (`eval_runs/2026-11-26_trusted`, one frozen
copy of the source, parked pinned to `points: region`, `fit: area`); with it
off, both nuScenes scenes reproduce the shipped refined labels exactly.

| scene | non-confident instants | refined R / P | vehicle 3D IoU (instants matched in both) | car centre err (m) | car yaw (°) | truck centre / yaw |
|---|---|---|---|---|---|---|
| 0061 off | | 0.343 / 0.827 | 0.473 | 0.27 | 2.1 | 0.29 / 2.0 |
| 0061 on | 1690 of 4712 | 0.345 / 0.830 | 0.478 | 0.22 | 1.1 | 0.22 / 0.7 |
| 1100 off | | 0.598 / 0.883 | 0.357 | 0.50 | 2.2 | |
| 1100 on | 1281 of 4412 | 0.598 / 0.883 | 0.357 | 0.50 | 2.2 | |

- eval_refined's car median IoU on 0061 falls 0.528 → 0.496 because two
  more cars come within the 2 m match, with poor boxes (0.09, 0.12); on the
  instants both arms match, vehicles go 0.473 → 0.478. Bicycles on 0061:
  centre 0.44 → 0.17 m, yaw 64° → 5°.
- nuScenes has few occluders in front of its objects, so little moves.
- Nov 24 VLS-128 drive (no ground truth): 28% of owned instants are not
  confident. Those frames' vehicle boxes move a median 0.21 m (19% over
  1 m; confident frames 0.03 m). In 8 sampled tracks' most-moved frames,
  drawn in the camera with the mask, the new box sits on the masked car
  where the old one sat beside it in 4, 3 can't be judged (a car beside the
  camera, a small mask by a pole, a box on neither), 1 barely moved; none is
  clearly worse. Vehicle tracks with a side under half the class mean:
  34 → 40 of 388, the refined sizes of the reviewed fence / shelter cars
  were already car-sized with it off.
- It leaves SLF fewer views: Nov 24 track 0002-86, a storefront ~95 m away
  that YOLO called a bus (0.46, 0.55), has 4 confident frames of 32. Its
  parked box shrinks 11.1 → 8.2 m, SLF gets 4 views from one camera within
  0.3 s, and the fit stretched to the 20 m size limit passes (silhouette
  residual 0.60 → 0.37); with every frame it was rejected (0.54 → 0.46,
  gain under 0.15). Keeping the unconfident frames' masks as views, without
  their LiDAR, still accepted 18.9 m (the smaller starting box makes the
  relative gain) and moved scene-0061 car centres 0.22 → 0.28 m, so it was
  not kept. What bounds this fit is the class: nothing caps SLF's size but
  `slf.max_size_m`.

## SLF size gate (2026-11-27)

`slf.size_gate` (on): OpenBox's too-large gate (`ClassSizeGate`: no side
over 1.5 × the class's nuScenes mean) on the fitted box; a fit that fails
keeps Phase 3's box. Same tracks in both arms (`eval_runs/2026-11-27_slf_gate`,
one frozen copy of the source; nuScenes proposals and tracks rerun on it);
with the gate off, Nov 24 reproduces the shipped labels (≤ 2 mm, same size
sources).

| bag | SLF fits kept, off → on | rejected |
|---|---|---|
| 0061 | 11 → 9 | two parked trucks |
| 1100 | 2 → 2 | |
| Nov 24 VLS-128 | 41 → 38 | the storefront "bus", two "cars" |

Every rejected fit:

- 0061 trucks 0000-28 and 0000-29 (ground truth 10.1 × 2.9 × 3.6 and
  6.5 × 2.5 × 3.2 m), each the only box on its truck. SLF made them 5.3 m
  tall, over the truck bound of 4.26 m; Phase 3's box is a one-face sliver
  (3.4 × 0.20, 4.0 × 0.14 m). 3D IoU at their labelled instants
  0.39 → 0.02 and 0.06 → 0.04; eval_refined's medians don't move (113 truck
  instants).
- Nov 24 0002-88, the storefront: 20.0 × 2.0 × 5.0 → 8.2 × 0.85 × 5.0 m,
  still a false bus.
- Nov 24 0001-236, a "car" that is a person beside a utility cabinet 66 m
  away, its mask cut by the NW image's edge: 2.2 × 1.1 × 2.9 →
  0.35 × 0.30 × 2.6 m, a false car either way.
- Nov 24 0002-304, a car whose boxes both sit beside its mask:
  4.3 × 1.4 × 3.0 → 5.3 × 2.4 × 1.9 m.

On the ground truth the gate costs two trucks; on Nov 24 it trades one wrong
box for another, and no box reaches the 20 m cap.

Near-identical views (`viewspan.py`): with `frames.confident_only` a fit's
views come only from its confident frames. On Nov 24, 9 of the 41 kept fits
had every view within 1 s, 8 of them from one camera; such fits were kept
more often (15% of 62 vs 10% of 316), and 7 of the 9 have a side under
0.7 × the class mean (11 of the other 32). nuScenes: 1 of 11 on 0061 (truck
0000-29, 14 views in 0.26 s), 0 of 2 on 1100. The gate rejects 2 of the 9
(the bus, 0001-236): the rest are undersized cars, and OpenBox gates only
boxes too large.

## Box bottoms (2026-12-22)

Every refined box used to be seated on the ground grid. The grid is measured
only within 12.1 m of a sensor (11.6 % of the cells of WATO chunk 0005) and
filled elsewhere from the nearest measured cell. It is now used only where a
ground return lies under the box's footprint; elsewhere a moving track keeps
its own bottoms, smoothed over 1 s, and a parked box its points' bottom.

Hand-labelled chunk 0005 of the 2026-07-07 drive (45 objects, 5,804 labelled
boxes with LiDAR points, matched within 2 m), points gained over the old rule.
Intervals are 95 %, paired, the wider of resampling objects and 3.5 s blocks.
"Own everywhere" ignores the grid for every moving track.

| | old | now | own everywhere |
|---|---|---|---|
| IoU ≥ 0.5, YOLO masks | 67.4 % | +2.1 [+0.4, +4.5] | +4.3 [+1.9, +7.0] |
| IoU ≥ 0.5, SAM 3 masks | 67.7 % | +2.1 [+0.3, +4.5] | +4.2 [+1.9, +7.0] |
| IoU ≥ 0.7, YOLO masks | 39.9 % | +0.0 [−0.5, +0.6] | +0.4 [−0.4, +1.5] |
| 2D IoU against SAM 3's boxes, no labels used | 0.649 | +0.009 [+0.002, +0.018] | +0.023 [+0.009, +0.040] |
| recall, centre, yaw | | unchanged | unchanged |

SLF off in the table. With SLF on (its default), on YOLO masks, IoU ≥ 0.5 gains 2.2
[+0.4, +4.5] over 67.5 % and IoU ≥ 0.7 +0.0 [−0.5, +0.6]. nuScenes, vehicle
median IoU, SLF off: 0061 0.595 → 0.600 (own everywhere 0.596), 1100 0.437 →
0.457 (0.452); recall, precision and identity switches unchanged.

On measured ground own bottoms gain 2.7 points that the new rule doesn't. It
gets 0.6 of them back from parked boxes on unmeasured ground, which "own
everywhere" left on the grid. 2.1 of the 2.7 are at places the car drove past on the other
side of a pose step: this chunk's LISO poses jump at 13.2 and 22.6 s, and the
returns under one car form two road layers 1 m apart. That ground was measured,
but not in the world frame the box is in. Ground kept per time, or poses
without steps, would fix that; choosing own bottoms everywhere on this evidence
would fit the rule to one recording's pose fault.

## Whole-track estimate (2026-12-22)

`estimate.enabled`: one estimate per vehicle track from the detector's boxes,
the returns and the ground, in place of the size, anchor and smoothing steps.
This section and the next are the version that left parked tracks out and was
off; "Slow and parked cars" is what runs now.

proposal_generation to label_refinement on chunks 0004-0006 of the 2026-07-07
drive, scored on chunk 0005 as in "Box bottoms", SLF off. Step-free poses are
`liso/odometry_incremental` (`docs/ingest_measurements.md`).

| | today's steps | estimate | change |
|---|---|---|---|
| IoU ≥ 0.5, step-free poses | 72.4 % | 75.4 % | +3.1 [−0.2, +6.9] |
| IoU ≥ 0.7, step-free poses | 39.9 % | 33.8 % | −6.1 [−12.5, +1.0] |
| IoU ≥ 0.5, recorded poses | 68.8 % | 73.4 % | +4.7 [+0.7, +8.4] |
| IoU ≥ 0.7, recorded poses | 39.9 % | 33.3 % | −6.6 [−12.7, +0.1] |
| 2D IoU against SAM 3's boxes, no labels used, step-free | 0.704 | 0.715 | +0.011 [−0.006, +0.028] |
| the same, recorded poses | 0.657 | 0.682 | +0.025 [−0.003, +0.053] |
| median centre error, step-free | 0.181 m | 0.229 m | worse |
| 90th percentile yaw error, step-free | 10.9° | 6.9° | better |
| IoU ≥ 0.5, step-free poses, SLF on | 72.3 % | 75.1 % | +2.8 [−0.3, +6.6] |
| IoU ≥ 0.7, step-free poses, SLF on | 39.9 % | 33.8 % | −6.1 [−12.5, +1.1] |

By group, step-free poses:

| | boxes | IoU ≥ 0.5 | IoU ≥ 0.7 |
|---|---|---|---|
| 15-30 m | 1,506 | 92.7 → 97.8 [+0.6, +12.4] | 60.9 → 57.3 [−11.1, +2.3] |
| past 30 m | 3,558 | 59.8 → 60.9 [−2.2, +5.0] | 29.5 → 20.9 [−15.2, −3.2] |
| over 100 returns | 1,481 | 94.1 → 99.8 [+0.7, +10.4] | 57.1 → 55.2 [−16.5, +16.1] |
| under 20 returns | 1,955 | 45.3 → 45.4 [−2.9, +4.4] | 19.7 → 11.5 [−15.9, −2.0] |
| no detector box in the frame | 1,076 | 64.7 → 62.2 [−8.4, +5.0] | 26.4 → 14.7 [−19.3, −5.1] |
| stationary | 469 | 24.3 → 36.9 [+0.0, +29.7] | 3.4 → 5.1 [+0.0, +4.0] |

43 of the 45 objects are cars; one truck and one bus say nothing about theirs.

**The labels lean towards today's steps at 0.7.** They were drafted from an
earlier run's boxes, and 892 of them (11 objects) kept that draft's size
within 2 mm. There 0.7 falls 77.6 → 51.7 [−40.7, −12.2]; on the 4,912 whose
size was changed by hand, 33.0 → 30.5 [−8.8, +4.8], and 0.5 gains 69.4 → 73.1
[−0.0, +8.5]. A draft is kept because it looked right, so this is a reason to
doubt the size of the loss, not to dismiss it.

**nuScenes**, vehicles, against its own annotations, SLF off. The detector is
on (`fusion_detector.enabled`, off in the shipped nuScenes config) and was
trained on both scenes.

| | IoU ≥ 0.5 | IoU ≥ 0.7 |
|---|---|---|
| 0061 (279 boxes, 19 objects) | 43.4 → 44.4 [−1.7, +5.7] | 11.5 → 6.5 [−22.1, +9.6] |
| 1100 (234 boxes, 14 objects) | 19.2 → 18.8 [−3.0, +2.8] | 3.0 → 4.7 [+0.3, +4.3] |

- Pedestrians, estimated the same way: 0061 7.0 → 6.1 [−4.8, +2.2], 1100
  11.0 → 5.7 [−19.1, +4.0] at IoU 0.5. They keep today's steps. The two scenes
  have 8 two-wheeler tracks, too few to judge; they keep them too.
- With no detector at all, estimating from the returns alone was worse: 0061
  cars 29.4 → 23.1 at 0.5 and 18.1 → 0.0 at 0.7. A track without a detector
  box therefore keeps today's steps.

### Noise

A hand-set noise did better, and isn't shipped. The prototype gave both
sources about 0.3 m on every face and scored +5 to +7 at IoU 0.5 and +6 at 0.7
on the same chunk. Its gain came from two errors cancelling: on WATO the
detector's boxes are about 0.3 m too long and the returns stop short by about
as much, so weighing them equally lands near the middle. Nothing in the data
says that weighting is right.

What was tried to measure the noise instead, all without labels:

| noise from | IoU ≥ 0.5 | IoU ≥ 0.7 |
|---|---|---|
| today's steps, on the same tracks | 70.8 | 40.2 |
| expectation-maximization on every scale | 71.6 | 31 |
| disagreement, weights divided by the errors' correlation time | 37.6 | |
| disagreement split evenly, errors correlated in time | 70.5 | 33.5 |
| the same, returns only a bound on unseen faces | 71.2 | 21.3 |
| **the same, returns' error on unseen faces by their number (shipped)** | 73.8 | 34.5 |

Expectation-maximization puts all its trust in whichever source agrees best
with itself. The shipped one was chosen for its reasoning before it was
scored, but it is the last of five, so its own gain is a little flattered.

**Sensitivity.** Halving or doubling any one scale, or every correlation time,
moves IoU 0.5 within 70.5-75.5 and 0.7 within 30.9-37.0 (74.3 and 35.2 as
measured). Neither end reaches today's 40.2 at 0.7: no value of the noise is
the missing piece.

**What was missing** is a third source. The detector and the returns disagree
about the far side of a car, and their difference can't say which is biased.
On nuScenes 1100 the back of one car, seen for 389 frames with 638 returns a
frame, spans 1.7 m of length where the detector says 4.7. An even split blames
the detector for half of that.

### Outlines: the returns are wrong, not the detector

`outlines.py` adds where each mask starts and ends across the image. Chunk
0005, step-free poses, images whose mask shows both edges and which have a
detector box and returns: 1,522 of 37 cars. Beyond the outline, per face, by a
robust fit with 95% intervals over cars:

| | length, each end | width, each side |
|---|---|---|
| detector | +0.01 m [−0.05, +0.09] | −0.01 m [−0.05, +0.02] |
| returns | −0.23 m [−0.32, −0.16] | −0.07 m [−0.11, −0.02] |
| returns, under 30 of them | −0.45 m [−0.60, −0.35] | −0.13 m [−0.17, −0.07] |

- **The detector's boxes are not too long.** They stick out of the outline by
  0.24 m head-on and 0.25 m side-on but by 0.64 m from a corner: the car's
  corners are round and the box's aren't. A corner radius explains it, 0.84 m
  here and 0.75 m on nuScenes 1100, measured separately.
- **Of what the two disagree by, the detector's part is 5-10 %**, not half, by
  the three-cornered hat (`noise.shares`). On the shipped even split it was
  given 50 %.

Scored on chunk 0005 as above, cars, step-free poses, SLF off:

| | today's steps | estimate, even split | estimate, outlines |
|---|---|---|---|
| IoU ≥ 0.5 | 73.6 % | 76.8 % | 77.1 %, +3.5 [−0.2, +8.0] |
| IoU ≥ 0.7 | 40.6 % | 34.3 % | 33.9 %, −6.7 [−14.4, +1.8] |
| median width error, all classes | 0.168 m | 0.201 m | 0.141 m |
| 2D IoU against SAM 3's boxes | 0.704 | 0.715 | 0.713 |
| nuScenes 0061, 0.5 / 0.7 | 43.4 / 11.5 | 44.4 / 6.5 | 44.4 / 6.5 (171 outlines, too few to use) |
| nuScenes 1100, 0.5 / 0.7 | 19.2 / 3.0 | 18.8 / 4.7 | 17.9 / 4.7 |

Better sizes, and still no better at 0.7, so the estimate stayed off then. It was
0.22 m longer than the labels at the median and its centre 0.16 m further from
the car, which is what a label drawn on returns that stop short looks like:

- The largest losses are on labels of a size few cars have: one 3.65 m long
  (detector 4.40 m), one 1.52 m wide (1.8 m).
- Against the outlines, the labels' own widths are off by 0.16 m at the median,
  today's steps' by 0.14 m and the estimate's by 0.06 m; but the estimate was
  fit to them, so that is a hint and not a score.
- Most of what either misses at 0.7 is height, not length: with the labels' heights,
  today's steps score 65 % and the estimate 69 %. The masks put the estimate's
  heights (0.06 m past the mask) nearer than the labels' (0.12 m).

These labels can't decide 0.7. Labels drawn from nothing can.

### Slow and parked cars (2026-12-23)

The estimate now covers parked tracks too, as one pose for every frame, and is
on in the WATO profile. Same run and chunk as above (2026-07-07, chunk 0005,
step-free poses, SLF off), all 5,804 labelled vehicle boxes. The noise was
measured on what chunks 0004 and 0006 own, so no frame of 0005 set a weight.
Label bottoms are on the measured road; as drawn, the changes at IoU 0.5 are
the same within a point, and at 0.7 smaller (all −5.1 [−12.7, +3.7], fast −8.0
[−17.0, +2.1]).

| | boxes | IoU ≥ 0.5 | IoU ≥ 0.7 |
|---|---|---|---|
| all | 5,804 | 78.1 → 82.8, +4.7 [+0.3, +10.2] | 48.3 → 39.2, −9.1 [−16.8, −1.3] |
| under 0.5 m/s | 713 | 45.4 → 76.4, +31.0 [+8.0, +47.2] | 17.3 → 27.1, +9.8 [+1.4, +15.0] |
| 0.5-2 m/s | 491 | 65.0 → 78.2, +13.2 [+4.7, +22.9] | 44.8 → 33.6, −11.2 [−31.7, +4.6] |
| over 2 m/s | 4,600 | 84.5 → 84.3, −0.3 [−2.5, +1.9] | 53.5 → 41.7, −11.8 [−19.5, −3.3] |

Per car under 1.5 m/s, share at IoU ≥ 0.5. Two more slow cars are never
detected or tracked, before or after.

| car | boxes | before | after | why |
|---|---|---|---|---|
| 0005-15, waiting | 248 | 33 | 80 | heading 14° off → 3° |
| 0005-1, waiting | 123 | 3 | 72 | heading 21° → 4° |
| 0005-25, stopping | 177 | 68 | 79 | heading 7° → 4° |
| 0005-80, stopping | 77 | 79 | 79 | |
| 0005-49, parked | 56 | 0 | 41 | a quarter turn off → 1°; found in 46 % of frames |
| 0005-43, parked | 56 | 0 | 43 | a quarter turn off → 3°; found in 48 % |
| 0005-44, parked | 64 | 84 | 88 | |
| 0005-53, parked | 59 | 56 | 54 | behind a hedge, 0.58 → 0.30 m off centre, its height unmeasured |
| 0005-85, parked | 30 | 97 | 97 | at 0.7, 7 → 0: labelled 6.26 m long, the model is 4.81 m |

**The loss at 0.7 is partly the labels' length, and partly real.** 28 of the 43
cars are models that can be recognised in the images, so their real sizes are
published. Mean absolute and median error over those cars, and how well the
lengths follow the real ones:

| length against the real model | mean absolute | median | correlation |
|---|---|---|---|
| hand labels | 0.34 m | −0.27 m | 0.63 |
| today's steps | 0.39 m | −0.38 m | 0.64 |
| estimate | 0.17 m | −0.13 m | 0.78 |
| one fixed length for every car | 0.17-0.18 m | | |
| the detector's median over the track | 0.17 m | −0.13 m | 0.83 |

The mean error alone doesn't show that the boxes measure each car, since one
fixed length does as well; the correlation does. The estimate's lengths are no
better than the detector's own, which is where they come from. Width errors, mean absolute: labels 0.16 m,
today's steps 0.12 m, estimate 0.05 m.

Most labels were drawn on returns that stop short, as today's boxes are, so the
two agree with each other and not with the car. With each label given its
model's size, over the 4,335 boxes of those cars:

| | near corner kept as drawn | centre kept as drawn |
|---|---|---|
| all, IoU ≥ 0.7 | 59.6 → 61.7, +2.1 [−4.2, +8.1] | 65.9 → 63.3, −2.6 [−11.5, +5.7] |
| under 0.5 m/s, ≥ 0.7 | +11.3 [+6.7, +13.7] | +15.5 [+3.3, +22.0] |
| 0.5-2 m/s, ≥ 0.7 | +8.4 [−7.0, +27.3] | +12.9 [+2.9, +27.8] |
| over 2 m/s, ≥ 0.7 | +0.4 [−6.7, +7.2] | −6.2 [−14.8, +2.9] |
| over 2 m/s, ≥ 0.5 | −0.3 [−2.8, +2.3] | +0.9 [−1.5, +3.2] |

So 0.7 is undecided, for all cars together and for the fast ones. The near
corner is the better guess, since that is where the returns are. On cars over
2 m/s the estimate's near end stays where the label has it (−0.05 m, today's
steps −0.09 m) and the extra length goes to the far end (+0.18 m, was
+0.02 m). Without any label, returns stick out more than 0.15 m past the
visible end in 37 % of frames, against 47 % before.

**One loss is real: a pickup.** 0005-5, a Toyota Tacoma double cab with the long
bed, is 5.73 m long and its label 5.37 m. Its box got worse, 5.00 → 4.79 m, and it
fell from 47 % to 3 % at IoU 0.7: 141 of the net 528 boxes lost there. The
detector finds it both as a car (4.99 m, median score 0.36) and as a truck
(5.37 m, score up to 0.65). The estimate reads the car box because the track is
a car, while nuScenes, which trained the detector, counts pickups as trucks.
The size prior plays no part: without it the length is still 4.79 m. This is a
known limit.

The detector pulls the other cars to the usual length too: a 3.95 m hatchback
comes out 4.30 m and a 4.87 m sedan 4.50 m, and the estimate follows it most of
the way.

**Synthetic scene**, exact truth, error along the car / of its length. The
detector's boxes are exact, or (three draws) carry a real detector's errors:

| | today's steps | exact detector | with detector errors |
|---|---|---|---|
| `lead`, followed from behind at 9 m/s | −1.96 / −2.74 m | 0.00 / −0.01 | ≤ 0.08 / +0.03, −0.04, +0.21 |
| `parked`, a cyclist riding past it | −0.87 / +1.87 m | 0.00 / 0.00 | ≤ 0.01 / +0.03, +0.01, −0.06 |

`parked`'s bottom is 0.09-0.14 m high, where the ground grid holds a car's
returns as road.

**nuScenes**, detector on, which was trained on both scenes: 0061 IoU ≥ 0.5
43.4 → 45.5 [−0.6, +5.8], ≥ 0.7 11.5 → 18.3 [−0.8, +17.8]; 1100 19.2 → 57.3
[−2.1, +65.1] and 3.0 → 14.1 [+1.1, +27.3], nearly all of it
three cars labelled in 38 frames each.

Tried and kept: counting a frame's own bottom only where ground was measured
under it. Without that rule 0005-53 stood on a cell from elsewhere, 0.5 m low,
and fell to 12 %; no other group moved.

### Wheels don't go sideways, at the rear axle (2026-12-24)

The rule held at the box's middle, which swings out ahead of the heading in a
turn, so boxes were turned into it. It now holds at the rear axle, 0.284 of the
length behind the middle: the median of 1,258 vehicles of model years 2020-2022
in Transport Canada's Canadian Vehicle Specifications (5 to 95 %: 0.263 to
0.320). Those are cars, vans and pickups; trucks and buses get the same.

The path's direction less the heading, against length x turn rate / speed, has
slope 0 where the rule holds at the middle and 0.28 at the rear axle. July 7
drive, equal noise values, only the rule changed (95 % intervals over cars):

| | middle | rear axle |
|---|---|---|
| our boxes, chunk 0005 | 0.02 [0.01, 0.04] | 0.27 [0.21, 0.30] |
| the detector's heading less ours, chunk 0005 | -0.24 [-0.29, -0.19] | 0.03 [-0.02, 0.07] |
| our boxes, 227 cars of eight other chunks | 0.02 [0.01, 0.03] | 0.30 [0.29, 0.31] |

Against 0005's hand labels as drawn, boxes over 0.7 overlap:

| boxes | middle | rear axle | change |
|---|---|---|---|
| tight turns (middle's course 3° or more off), 470 | 15.7 % | 25.5 % | +9.8 [1.0, 21.8] |
| turns (1° or more), 1,772 | 34.9 % | 38.0 % | +3.1 [0.0, 7.3] |
| no turn, 4,032 | 26.0 % | 25.7 % | -0.3 [-1.2, 0.5] |
| all, 5,804 | 28.7 % | 29.5 % | +0.8 [-0.6, 2.5] |

Clear in tight turns, within the noise over all cars, no clear loss anywhere.

Tracks can't say how much the axle itself slips: less always fits them better.
0.05 m/s is given. Against 0.02 and 0.1 m/s the 141 turning cars of the eight
chunks move by 2 mm or less in the median; 0.2 m/s moves them 3 to 5 mm.

### Every measurement at its own time (2026-12-24)

A frame's boxes were taken for the car's at the sweep's stamp. The laser passes
it up to a sweep (50 ms) earlier, by a share that changes along the track as the
sweeps start 3.2° further round each time. Where the start passes the car the
lag jumps by a whole sweep: a car at 15 m/s jumped by 0.76 m. A frame's time is
now when the laser passed the car, and each return and outline keeps its own.

July 7 drive, the same noise values for every row. How far the box's end lies
from the end of the returns, cars over 10 m/s, median / 90 % (m), 71 tracks:

| | within 3 frames of a jump | 3 to 12 frames |
|---|---|---|
| everything at the stamp | 0.306 / 0.841 | 0.097 / 0.295 |
| seam returns dated right, still at the stamp | 0.275 / 0.497 | |
| own times, seam returns as they were | 0.100 / 0.776 | |
| both | 0.051 / 0.147 | 0.050 / 0.142 |

The likelihood of the measurements agrees: -2 log L falls by 4,487, and is
lowest at the times themselves (scaled by 0.8 / 0.9 / 1 / 1.1 / 1.2: -4,359 /
-4,473 / -4,487 / -4,398 / -4,099). A constant 25 ms gains 906. One time per
frame, without each return its own, leaves the 90 % at a jump at 0.494 m. The
mean time of a car's own returns places it better than the azimuth of the box's
middle where the two differ (0.156 against 0.267 m from the detector's box).

The cameras, which don't share the laser's clock, see the same. How far the
returns lie from the outlines along the motion, as a share of speed x lag, 214
tracks of eight chunks (95 % intervals over tracks):

| | at the stamp | own times |
|---|---|---|
| returns | 0.86 [0.80, 0.91] | -0.08 [-0.14, -0.04] |
| detector's boxes | 0.81 [0.75, 0.89] | -0.17 [-0.23, -0.09] |

The images' own time after the stamp, corrected all along, has the same small
share left (-0.10 +- 0.07 and -0.11 +- 0.09): it isn't the laser's time that is
off. What it is, is not known; at 10 m/s across the view it is 4 to 9 cm between
the two ends of a sweep.

Chunk 0005's hand labels, which are drawn on the returns where the laser saw
them, don't change, and nothing is lost in turns (over 0.7 overlap, as drawn):

| boxes | at the stamp | own times | change |
|---|---|---|---|
| all, 5,804 | 29.5 % | 29.8 % | +0.3 [-0.3, 0.9] |
| turns (1° or more), 1,750 | 38.5 % | 38.3 % | -0.2 [-1.4, 1.0] |
| tight turns (3° or more), 460 | 25.9 % | 25.4 % | -0.4 [-1.7, 1.1] |

A parked car is one pose, so no measurement of it is moved to another time.
Before, its estimate had a speed nothing held at zero, which moved its outlines
between the stamp and the image and could take up a camera's angle error. The
257 labelled boxes of cars tracking calls parked (8 cars), only this changed,
bottoms on the measured road: 6.6 % to 6.2 % over 0.7 [-1.3, 0.0] with the
recording's camera angles. With the corrected ones (`calibration_rotfix_v3`)
6.6 % to 5.4 % [-2.3, -0.3]: 3 of the 257 boxes are lost at 0.7, from
0.701-0.708 to 0.699. The mean overlap goes from 0.580 to 0.578 and no car's
position error changes by more than 2 mm. The clip says little about parked
cars: only 2 of its 45 labelled ones stand still throughout.

### Both together on chunk 0005 (2026-12-26)

The hand labels stand 12 to 14 cm off the points on the faces the scanner sees,
so a box that fits the car scores as wrong against them. This reference takes
from a label only which car it is and its heading: the size is the published one
of the car's model (28 cars), the bottom the measured road, and the place where
the laser hit its near end and side, on one smooth path per car. Bumper returns
end 7 cm inside the published length, door returns at the published width,
measured on cars seen from both sides. Of their boxes 205 are left out because a
sweep's start is on the car, and 1,145 because no road was measured under them
(left out after a first scoring, which had the labels' own bottoms there); 2,985
of 26 cars are scored.

Main against both commits, all else equal, joint 95 % intervals over the cars:

| | main | both | change |
|---|---|---|---|
| found | 99.4 % | 99.4 % | |
| average overlap | 78.9 % | 79.6 % | +0.6 [-0.2, +1.5] |
| over 0.7 | 88.4 % | 89.8 % | +1.4 [-2.2, +5.1] |
| over 0.7, moving | 87.9 % | 89.6 % | +1.7 [-2.1, +5.5] |
| median heading error in a turn | 2.6° | 2.0° | |

One of the 26 cars, the pickup 0005-5, stood in the reference 34 cm too short when
this was scored (5.39 instead of 5.728 m); both columns used the same reference.

No clear difference in overlap. Standing cars go from 100 to 95.4 % over 0.7, on
too few cars to judge. Against the labels as drawn: over 0.5 86.9 to 86.8 %
[-0.8, +0.7], average overlap 62.9 to 63.1 % [-0.7, +1.1].

### The roof from the beams (2026-12-26)

The highest return lies below a roof by however far apart the beams are, and the
detector's box is 6 cm too tall near by and 1 cm more every 13 m. Vehicles came
out 10 cm too high in the middle. The beams that pass just over a vehicle and
those that come back from it bracket its roof instead (`roof.py`), and the
detector's top and bottom count less how far they sit from the roofs and the
ground, a straight line in range each.

Chunk 0005, noise measured on the chunk itself, against "Both together" above:

| | both together | + roof | + detector's bottom |
|---|---|---|---|
| height less the published one, median of 28 cars | +10.6 cm | -3.7 cm | -2.1 cm [-3.5, -0.1] |
| mean error of a car's height, without sign | 10.3 cm | 5.5 cm | 3.7 cm |
| cars whose height is off by over 10 cm | 15 | 4 | 2 |
| bottom from frame to frame, beyond 35 m, mean | 1.15 cm | 1.28 cm | 1.40 cm |
| the same, nearer | 1.23 cm | 1.42 cm | 1.48 cm |

Against the labels as drawn nothing is clear: average overlap 63.1 to 62.7 %
[-2.0, +1.0], over 0.5 86.8 to 86.0 % [-3.5, +1.8]. Against published sizes see
"Shape and noise come from outside".

**On road nobody measured vehicles still stand too high.** A top held in place
moves the bottom instead where no ground says where that is. Four cars showed it
with the roof alone, 18 cm too high at the bottom in the middle. The detector's
bottom is itself 13 to 25 cm too high on them; the line, which is what it is
off by on the bag's cars over measured ground, takes 8 cm of that away and
leaves 11 cm. We had asked for 9 cm or less, and it fails that. Looked at only
after that run: the nearest road the laser measured is 8 to 18 m from those four
cars, so nothing the pipeline has says where theirs is. Nothing changes for them
by a rule of its own.

The bottom moves 2.5 mm more from frame to frame beyond 35 m. Whether it got
worse was asked beforehand without a size; the limit since is 5 mm.

The chance that a beam comes back from below the roof is set, 0.9, as is that
from above it, 0.002. The first between 0.7 and 0.97 moves the median height
from -1.0 to -2.5 cm; the second between 0.0005 and 0.01 by under a millimetre.

### A parked vehicle's bottom follows the world (2026-12-31)

A parked track had one bottom for all its frames. Where the poses sink, the
world a parked car stands in moves: on a VLS-128 recording with camera poses it
sank 0.9 to 1.45 m in 10 s beside two parked cars. Beams that pass over a car
late then lie below the roof it showed early, and the estimate made the car
flat. Each frame now has its own bottom, tied to the next by a random walk
(`sink`); place, heading and size stay one.

Things that stand still drift 0.2 to 4.1 cm per root second nearer than 20 m on
the July clips and 0.8 to 4.2 cm on the November ones, up to 7.4 cm beyond 30 m.
The walk gets 4 cm (`estimate.SINK`). With the 10 cm of a moving vehicle's climb
term, which is for hills, parked cars moved up and down where the world didn't.

Parked cars, one bottom, a bottom per frame at 10 cm, and at 4 cm:

| | July, 64 cars | November, 50 cars |
|---|---|---|
| roof against the edge between hits and passes, mean size | 8.2, 5.9, **6.3 cm** | 7.8, 1.9, **1.9 cm** |
| 4 cm against one bottom, per track | -1.3 [-1.8, -0.8] | -4.8 [-7.5, -2.6] |
| 4 cm against 10 cm, per track | +0.4 [-0.1, +1.2] | +0.1 [-0.0, +0.1] |
| bottom from frame to frame, mean | 0, 0.92, **0.27 cm** | 0, 0.82, **0.48 cm** |
| bottom over the time a car is seen, median | 0, 14, **5 cm** | 0, 17, **11 cm** |
| the same, 90 % | 0, 28, **17 cm** | 0, 69, **63 cm** |
| cars under 1.20 m | 2, 2, **2** | 2, 1, **1** |

The two cars beside which the world sank go from 0.82 to 1.52 m and from 1.27 to
1.51 m. The one still under 1.20 m comes out at 1.10 m; its own sweeps show 1.15
to 1.3 m from the lowest returns around it to the edge of its roof. Moving
vehicles' errors against road and roof don't change. Only 4 parked cars on each
recording have measured road under them, too few to tell: their bottoms are off
by 1.7 cm instead of 0.9 on July and by 8.3 instead of 6.0 on November, where the
road was measured at another time than the car. On July 5 of 279 vehicles change
height by over 5 cm.

### A beam counts by the top of its light (2026-12-31)

The farther a car, the lower its roof came out. On ten July clips the height at
which half the beams pass over 80 cars seen from the end, against the same roofs
from under 25 m, is 3.0 cm too low at 25-35 m, 3.5 at 35-45 m and 4.5 beyond. A
roof is grazed and sends back little: a beam that is partly over it already
comes back from behind. Its height is now the top of its light, a quarter of the
beam's width (the value `blur` already uses) above its middle. Nothing is fitted.

| | before | after |
|---|---|---|
| July, whole recording: mean height error of the 28 cars of known height | -2.5 cm | -0.3 cm |
| the same without sign | 4.2 cm | 3.6 cm |
| July: refined cars under 1.35 m | 14 | 10 |
| November, 145 cars: middle height | 1.60 m | 1.62 m |
| November: cars under 1.30 m | 3 | 2 |

The July rows are without the parked vehicles' own bottoms, the November ones
with them. Lengths and widths don't change. Each November car gets 1.7 cm taller
in the middle, 1.2 nearer than 20 m and 2.1 beyond 50. Seen from the side, roofs
beyond 35 m sink more, 12 to 20 cm, on too few cars to act on.

### Shape and noise come from outside (2026-12-31)

The estimate used to measure its noise, and the radius of a car's corners, on the
tracks of the run it was in. A car's box then depended on which others were
processed with it: each clip alone against the whole recording moved the middle
vehicle by 7 cm. Now

- a vehicle's shape is set: corners round by 0.655 m [0.599, 0.729] and 5.4 cm
  [2.5, 10.4] of bowed bumper, from one fit of 1,331 outlines of 26 cars of
  published size placed by the laser;
- what the detector's boxes are too long and too wide by is taken off first, as
  a constant: 17.4 cm and 15.7 cm, by how far they stick out of the July
  outlines, less that shape;
- the noise is read from a file, measured once (`measure-noise`).

116 cars of the July recording (118 tracks, 105 cars for the height) whose model,
and so size, a person could name, clearly visible ones by choice. Error is the
mean of |median box size - published size|, cm, with 98.3 % intervals over cars:

| | main | noise of the run | noise from the file | file less run |
|---|---|---|---|---|
| length | 10.2 [8.1, 12.8] | 10.8 [9.1, 12.5] | **6.0 [4.7, 7.7]** | -4.8 [-6.2, -3.3] |
| width | 5.7 [4.7, 6.8] | 5.8 [4.9, 6.8] | **3.3 [2.8, 3.7]** | -2.5 [-3.4, -1.7] |
| height | 6.4 [5.2, 7.7] | 4.2 [3.5, 5.1] | **4.3 [3.5, 5.1]** | |
| mean length, less published | -6.4 | -8.8 | **-1.7** | |
| mean width | +5.3 | +5.4 | **+1.2** | |
| mean height | +3.1 | -0.2 | **-0.2** | |
| over 20 cm off in length, of 118 | 12 | 16 | **4** | |

"Main" is the code before the rear axle, each measurement's own time and the roof
from the beams; the two after it have those and a parked vehicle's own bottoms.
Against main the height is better by 2.1 cm [0.8, 3.4].

- **The detector's excess is one constant for both scanners.** Asked of
  November's outlines it came out as 44 cm in length, but the detector's cars are
  as long there as in July (4.80 and 4.83 m in the mean). Against cars of
  published size placed by the estimate, 116 cars and 11,752 images, the outlines
  are right within a centimetre up to 60 m. Over all cars they fall short of the
  boxes by more the further away: 0 to 11 cm in July and 5 to 34 cm in November,
  from under 12 to 90 m. Those are outlines of partly hidden cars, cut by what
  stands in front.
- **A clip alone gives the recording's boxes.** Of 190 vehicles that live in one
  clip the length, width, height or middle of none changes by more than 0.1 cm.
- **The values hang on the clips they come from.** Measured on every other clip
  of the ten and on the rest, and each used on the whole recording (307
  vehicles), the two runs differ by, in cm:

  | | median | 90 % | largest |
  |---|---|---|---|
  | length | 1.2 | 9.1 | 74 |
  | width | 0.6 | 2.3 | 15 |
  | height | 0.9 | 2.2 | 20 |
  | middle | 2.2 | 7.2 | 57 |

  13 of them differ by over 20 cm in length. Neighbouring clips share a few
  seconds, so the halves are not wholly independent.
- **One file for both scanners.** Four VLS-128 clips can't give their own values.
  Whose error a disagreement between detector and returns is, the outlines say;
  there the detector's share of it on the far side is anywhere from 0 to 100 % when
  the tracks are drawn again, on a seen face from 29 to 79 %. In July no share
  spreads over more than 16 points. `measure-noise` stops where one spreads over
  more than 50. So November runs on July's file. Against November's own values
  with the far side's error split evenly, 161 vehicles, no labels:

  | | main | noise of the run | own values | July's file |
  |---|---|---|---|---|
  | over 0.8 m shorter than the detector | 20 | 25 | 22 | **14** |
  | of those with a detector box over 4.4 m, under 3.0 m | 3 | 5 | 4 | **1** |
  | car length, mean, m (detector 4.82) | 4.40 | 4.36 | 4.41 | 4.47 |
  | the same, median | 4.43 | 4.43 | 4.49 | 4.51 |
  | near end past the outermost return, spread of cars, 30-100 returns, cm | 13.1 | 2.9 | 3.2 | **4.9** |
  | the same, 100-300 returns | 10.3 | 2.2 | 2.8 | **5.4** |
  | the same, over 300 | 6.4 | 1.7 | 2.9 | **6.7** |
  | bottom against measured road, 67 moving, mean size, cm | 4.6 | 6.6 | 6.7 | 6.3 |
  | the same, 5 parked | 3.3 | 6.9 | 6.9 | 7.1 |
  | roofs over 10 cm under the highest hit | 5 | 1 | 1 | 1 |

  Seven cars something hides now and then, length in m, main, July's file and the
  detector: 3.69, 4.46, 4.87; 3.57, 4.55, 4.94; 4.35, 4.76, 5.18; 2.45, 4.10,
  5.08; 2.80, 4.08, 4.85; 4.50, 3.29, 4.81; 4.37, 3.83, 4.75. The last two get
  shorter. Bottoms are worse than on main.

  The spread misses the mark set beforehand, at most 0.5 cm more than with the own
  values. The VLS-128's returns are off by 5 to 6 cm on a seen face and the
  VLP-32C's by 9 to 11, so with July's values the box holds less tightly to them.
  A vehicle half a metre to two metres short is the larger error.
  A file of its own needs more VLS-128 recordings than these four clips. It would
  gain the near ends of close cars (over 300 returns), which spread by 2.9 cm with
  the own values and by 6.7 cm with July's.
- **Partly hidden cars can come out short.** An outline or the returns that stop
  at what stands in front are taken for the car's end. 12 of 244 vehicles are over
  0.8 m shorter than the detector has them (13 on main), and the cars of known
  size, all clearly visible, don't show it.

### Hidden ends are bounds (2026-12-31)

An outline or the returns that stop at a parked car, a hedge or a post in front
were taken for the vehicle's end. They now say only that it reaches at least that
far, and its noise file is measured without them.

July recording, ten clips (the labelled chunk left out), 244 vehicles, no labels:

| | noise of the run | noise from the file | + hidden ends |
|---|---|---|---|
| over 0.8 m shorter than the detector has them | 10 | 12 | **3** |
| near end past the outermost return, 30-100 returns, mean and spread of cars, cm | 9.7, 4.2 | 8.3, 4.6 | 9.0, 4.6 |
| the same, 100-300 returns | 6.5, 4.2 | 5.8, 4.6 | 5.8, 4.7 |
| the same, over 300 | 5.3, 4.9 | 5.2, 5.0 | 5.2, 5.0 |
| side past the outermost return, over 300, mean | 1.3 | -1.8 | -2.6 |
| bottom against measured road, moving, mean size | 4.9 | 5.0 | 5.0 |
| roofs over 10 cm under the highest hit | 2 | 2 | 2 |

The 116 cars of known size are clearly visible ones, so little should change for
them. Mean error, 98.3 % intervals over cars, cm:

| | noise from the file | + hidden ends | change |
|---|---|---|---|
| length | 6.0 | 5.6 [4.5, 7.0] | -0.4 [-1.1, +0.1] |
| width | 3.3 | 3.1 [2.7, 3.6] | -0.2 [-0.3, 0.0] |
| height | 4.3 | 4.3 [3.5, 5.1] | 0.0 |
| mean length less published | -1.7 | -0.9 | |
| over 20 cm off in length, of 118 | 4 | 3 | |

One mark set beforehand is missed by the letter: the height's error is 0.1 cm
larger than with the noise of the run, and the interval leaves out zero.

November recording (VLS-128), four clips, 161 vehicles, under the same file:

| | main | noise from the file | + hidden ends |
|---|---|---|---|
| over 0.8 m shorter than the detector has them | 20 | 14 | **6** |
| of those with a detector box over 4.4 m, under 3.0 m | 3 | 1 | **0** |
| car length, mean / median, m (detector 4.82) | 4.40 / 4.43 | 4.47 / 4.51 | 4.57 / 4.57 |
| near end past the outermost return, spread of cars, 30-100 returns, cm | 13.1 | 4.9 | 4.2 |
| the same, 100-300 returns | 10.3 | 5.4 | 6.0 |
| the same, over 300 | 6.4 | 6.7 | 7.0 |
| bottom against measured road, 67 moving, mean size, cm | 4.6 | 6.3 | 6.3 |
| the same, 5 parked | 3.3 | 7.1 | 7.1 |
| roofs over 10 cm under the highest hit | 5 | 1 | 1 |

The seven cars listed in "One file for both scanners" come to 4.59, 4.66, 4.88,
4.82, 4.28, 4.74 and 4.43 m: all longer than on main and with the file alone.
Four of the six are two buses and two trucks. With the VLS-128's own values, the
far side's error split evenly, the near ends of close cars spread by 2.6 cm
instead of 7.0, but 10 vehicles stay short instead of 6.

## WATO

All 11 chunks, `label_refinement.wato.yaml`, on tracks linked across chunks:
2,669 tracks (427 spanning two or more chunks), 81,577 boxes; 330 parked
vehicles boxed from their accumulated points (482 before linking, when a
parked car across a seam was two tracks with half the points each). SLF fit
2,423 tracks in 742 s (0.3 s each, building the views most of it) and kept
374. Not scored against ground truth.

| WATO, SLF | fits | kept | silhouette residual, kept / not | kept l / w / h, Phase 3 → SLF |
|---|---|---|---|---|
| car | 2,040 | 184 | 0.53 / 0.73 | 3.04 / 1.16 / 1.69 → 4.34 / 1.56 / 2.24 m |
| pedestrian | 229 | 179 | 0.66 / 0.85 | 1.17 / 0.32 / 1.52 → 0.90 / 0.72 / 1.78 m |
| truck | 108 | 7 | 0.44 / 0.69 | 4.04 / 2.26 / 2.60 → 6.88 / 1.61 / 2.24 m |
| bus | 32 | 4 | 0.46 / 0.67 | 3.48 / 1.65 / 5.72 → 11.5 / 1.47 / 5.34 m |

The pedestrians come out person-sized. The cars come out car-long and -wide
but 2.24 m tall at the median, too tall for most cars, and WATO's car boxes
explain their masks far worse than nuScenes' (residual 0.73 before the fit,
about 0.45 on nuScenes): the camera and the LiDAR don't agree on this rig.
Of a car's returns inside its observed box, projected into its own masklet's
image at the image's pose (150-400 views per bag):

| | returns inside the mask | returns' centroid − mask's, share of its width |
|---|---|---|
| nuScenes scene-0061 | 0.85 | −0.01 |
| nuScenes scene-1100 | 0.96 | 0.00 |
| WATO | 0.70 | +0.08 |

| WATO camera | views | inside | offset | range |
|---|---|---|---|---|
| PANO_NN | 130 | 0.73 | +0.11 | 9 m |
| PANO_SS | 122 | 0.77 | +0.05 | 9 m |
| PANO_NE | 50 | 0.62 | −0.08 | 53 m |
| PANO_SW | 36 | 0.83 | +0.05 | 27 m |
| PANO_EE | 27 | 0.56 | +0.14 | 82 m |
| PANO_NW | 27 | 0.61 | +0.10 | 16 m |
| PANO_WW | 7 | 0.64 | +0.17 | 26 m |

The shift differs by camera, sign included, which points at each camera's
extrinsic (or its image timestamps) rather than at SLF; it costs semantic
lifting too. Until it is fixed, WATO's SLF car boxes are suspect; the WATO
labels will say by how much.

## SLF off by default (2026-12-23)

A fit replaces Phase 3's box when it lowers the silhouette residual (1 − IoU
of the box's outline and the mask, mean over the views) by 0.15. That asks
which of two boxes explains the masks better, so a true box should pass it.
On the labelled WATO chunk (28 s, 43 cars), SLF's own residual of:

| boxes | median residual |
|---|---|
| Phase 3's | 0.358 |
| hand-labelled | 0.382 |
| hand-labelled, bottoms moved to the measured road | 0.398 |

1 of the 42 labelled tracks SLF can view would pass the gain. A rounded box is
not a car's outline (a mask is 0.88 of its box's width at the median), a
mover's returns are about 27 ms older than its box's time, and some cameras
are turned 0.25–1° from the LiDAR. Together these leave a floor well above the
differences the gate is asked to judge.

With SLF on and off, everything else the same (three WATO chunks with the
detector's evidence, gap filling and mask ownership of #48 to #52; car, truck
and bus on nuScenes; 95 % intervals over objects):

| | fits kept | time, off → on | IoU ≥ 0.5, on → off | IoU ≥ 0.7, on → off |
|---|---|---|---|---|
| WATO, labels as drawn | 4 of 106 | 18 → 81 s | 74.2 → 74.3 (+0.1 [0, +0.3]) | 39.0 → 39.0 |
| WATO, bottoms on the road | | | 78.1 → 78.1 (0 [0, +0.1]) | 48.3 → 48.3 (0 [0, +0.1]) |
| nuScenes 0061 | 8 of 43 | 9 → 30 s | 43.7 → 43.4 (−0.4 [−1.3, 0]) | 11.5 → 11.5 |
| nuScenes 1100 | 1 of 17 | 7 → 21 s | 19.2 → 19.2 | 3.0 → 3.0 |

So SLF costs 14–21 s of GPU per chunk and changes no score by a decidable
amount. It is off until **labelled boxes score clearly better than the current
ones on whatever accepts a fit**: over objects, the 95 % interval of (current −
labelled) residual above zero, with label heights checked against the road.
Comparing the mask with a car's outline instead of a rounded box, at the time
the returns were taken, is the place to start.
