# detection_3d measurements

BEVFusion (the car's `resnet50_trt11_int8`, TensorRT 10.16, RTX 4090) run
offline by detection_3d. Measured 2026-11-09 on branch `bzheng/bevfusion`.

Paths under `data/artifacts/eval_runs/` name local, gitignored run
directories that no longer exist; the text records what their scripts and
tables showed.

**Caveat on nuScenes.** Both nuScenes scenes this repo has, 0061 and 1100,
are in nuScenes' `train` split (nuscenes-devkit `splits.py`), which the
checkpoint was trained on. Their scores check the adapter and bound what the
model can do; they are not held-out accuracy. The held-out mini scenes are
0103 and 0916 (`mini_val`), not yet converted. WATO's only ground truth, the
annotator's labels for July 7 chunk 0005, is not scored here yet.

nuScenes numbers from before 2026-12-24 were measured without the car's lean
([ingest_measurements.md](ingest_measurements.md#what-nuscenes-odom-lacks)).

## The box conventions, against nuScenes ground truth

Scene-0061, 37 labelled instants, boxes of the six pipeline classes matched
class-agnostically within 2 m (`wato_common.eval.boxes`):

| Conversion | median dz | median 3D IoU | directed heading error |
|---|---|---|---|
| vendor z as the box bottom (`+ h/2`) | +0.77 m | 0.25 | 4.8° median, 6.6% > 90° |
| vendor z as the box centre (shipped) | −0.17 m | 0.40 | same |

dz tracked h/2 per class as the bottom (cars +0.75, trucks +1.3), and the
detector's "bottom" sat a median 1.08 m above Patchwork++ ground under cars:
the vendor z is the centre. Headings use front = `-rot - pi/2`
(mmdetection3d v0.x); 6.6% flipped boxes is the model's front/back confusion,
not a convention error (a wrong convention flips all of them).

## Scene-0061 detection quality (training scene: an upper bound)

Input frame `sensor` (LIDAR_TOP), 10 sweeps, nearest images within 200 ms; all
380 frames run.

| min score | recall | precision | centre err | dl / dw / dh | IoU |
|---|---|---|---|---|---|
| 0.1 | 0.92 | 0.84 | 0.18 m | −0.03 / +0.02 / −0.02 m | 0.40 |
| 0.3 | 0.77 | 1.00 | 0.18 m | −0.04 / +0.02 / −0.02 m | 0.42 |
| 0.5 | 0.52 | 1.00 | 0.16 m | −0.03 / +0.03 / −0.03 m | 0.45 |

By range at 0.1: 0.99 recall to 15 m, 0.96 at 15–30 m, 0.93 at 30–50 m, 0.37
beyond 50 m (the model's grid ends at 54 m). Per class at 0.1: car 0.89,
truck 0.88, pedestrian 0.93, motorcycle 0.83, bicycle 0.75, bus 2 of 6.

The rebuilt `nuscenes_lidar` frame (what WATO uses) scores the same on this
scene as LIDAR_TOP itself: recall 0.91 / precision 0.85 against 0.92 / 0.84.

Frames: with only frame_index's pairs (≤ 50 ms), 60 of 380 sweeps lacked an
image from some 12 Hz camera; the nearest image within the car's 200 ms
sync tolerance runs all 380.

Runtime: 25 s for a 380-frame chunk (~65 ms per frame, image decoding
included); engines build once in 84 s. Two runs on one frame differ by ~1 cm
(TensorRT int8 is not bit-exact).

## WATO: offline inputs against the car's (no ground truth)

`sensors_2026_07_07-23_01_24_2`, chunk 0003 (674 frames). Proxies only: boxes
scored ≥ 0.3 of the pipeline classes, outside the 2.5 m ego zone; "lifted
objects" are fused proposals with a lifted member and ≥ 20 points within
40 m, every 5th frame.

| Variant | boxes / frame | lifted objects with a box within 2 m | boxes near a lifted object | boxes with ≥ 5 points |
|---|---|---|---|---|
| A: shipped (nuscenes_lidar frame, 0.5 s of sweeps, image band) | 2.3 | 0.46 | 0.51 | 0.94 |
| B: A in `lidar_cc`'s own frame (the car's) | 1.8 | 0.40 | 0.55 | 0.92 |
| C: A with one sweep (the car's) | 1.1 | 0.32 | 0.68 | 0.96 |
| D: A plus `lidar_ne` points | 0.5 | 0.04 | 0.35 | 0.86 |

The training frame and the earlier sweeps each find more of the objects
lifting finds; the boxes that don't match a lifted object still hold LiDAR
points (lifting misses objects too, so they are not all false positives).
Adding the VLP-16 corner LiDAR collapses detection; it stays out.

Overlays on PANO_SS / PANO_NN: boxes sit on the vehicles; on PANO_NN they
project below them by the same offset as the pipeline's own boxes, WATO's known
front-camera calibration error rather than the detector's.

## Proposals and tracks, with and without the detector (nuScenes)

Both scenes re-run from perception_2d in a scratch artifact root (their
perception_2d / semantic_lifting outputs predated independent masks and
`lifted_candidates`), current code, default configs. Three proposal_generation
variants, then tracking and its evaluator; matched within 2 m, class-agnostic.
Training scenes: an upper bound, not held-out accuracy.

**Proposals** (fused rows; `eval_proposals.py`):

| Scene | Variant | recall | precision | IoU | dl / dw | 0-15 / 15-30 / 30-50 m recall |
|---|---|---|---|---|---|---|
| 0061 | base (detector off) | 0.34 | 0.71 | 0.11 | −0.51 / −0.51 | 0.72 / 0.38 / 0.08 |
| 0061 | detector reshapes matched objects (`add_unmatched: false`) | 0.38 | 0.78 | 0.46 | −0.02 / +0.01 | 0.78 / 0.41 / 0.14 |
| 0061 | + detector-only objects (`add_unmatched: true`) | 0.93 | 0.72 | 0.38 | −0.03 / +0.01 | 0.99 / 0.98 / 0.96 |
| 1100 | base | 0.62 | 0.81 | 0.13 | −0.34 / −0.35 | 0.86 / 0.43 / 0.05 |
| 1100 | reshapes matched | 0.69 | 0.90 | 0.43 | 0.00 / −0.02 | 0.86 / 0.58 / 0.08 |
| 1100 | + detector-only | 0.99 | 0.79 | 0.41 | −0.01 / −0.01 | 0.99 / 0.99 / 1.00 |

Taking the detector's box for objects the other sources found removes the
half-metre shortfall of point-fitted boxes and quadruples their IoU, and
raises precision (fewer misplaced centres). Detector-only objects then lift
recall to 0.93–0.99 at the base's precision.

**Tracks** (`eval_tracks.py`), with tracking's detector rules (detector score
≥ 0.5 strong; a detector-only box starts a track only at ≥ 0.6, ByteTrack's
birth rule):

| Scene | Variant | frame recall | frame precision | true / seen tracks | tracks per object | objects in one track | switched |
|---|---|---|---|---|---|---|---|
| 0061 | base | 0.33 | 0.74 | 53 / 98 | 1.51 | 0.63 | 0.08 |
| 0061 | reshapes matched | 0.38 | 0.81 | 52 / 91 | 1.33 | 0.74 | 0.07 |
| 0061 | + detector-only | 0.78 | 0.81 | 46 / 130 | 2.03 | 0.43 | 0.28 |
| 1100 | base | 0.62 | 0.82 | 30 / 44 | 1.35 | 0.69 | 0.00 |
| 1100 | reshapes matched | 0.69 | 0.92 | 34 / 42 | 1.63 | 0.44 | 0.09 |
| 1100 | + detector-only | 0.97 | 0.85 | 28 / 45 | 1.70 | 0.59 | 0.08 |

Without the birth rule, detector-only boxes down to score 0.08 each started a
track: 224 tracks on scene-0061 (69 true), 2.55 per object, 27% of objects in
one track. With it, frame-level recall and precision both beat the base, but
objects split across more tracks and identities switch more (0061 is 70%
pedestrians, which the circle NMS deliberately doesn't suppress). Reshaping
matched objects alone helps scene-0061's continuity and hurts scene-1100's.

`fusion_detector.enabled` stays off by default: the gains are measured on
scenes the model was trained on, and the fragmentation is unresolved.
Turning it on is one config line per profile.

## Run-to-run variation (WATO, 2026-11-22)

The same chunk (May 30 `0007`, 355 frames, 70,997 boxes) run four times —
the committed code, the threaded image loading twice, and the file on disk —
with byte-identical model inputs (points, images, matrices, timestamps,
hashed per frame). No two runs agree on any box row. Of the ~465 boxes at
score ≥ 0.6, 11–18 appear in one run and not another, and a matched box's
score moves by up to 0.10; the differences between two runs of one code are
as large as between the old and new code. The camera encoder alone is
deterministic; the GPU input audit below attributes the full model's repeat
variation to its stochastic LiDAR voxelization. `fusion_detector` boxes, and the proposals
and tracks built on them, therefore differ slightly between reruns of one
bag. Scripts and per-run tables: `data/artifacts/eval_runs/2026-11-22_speedups/`
(`verify_det_inputs.py`, `det_diff.py`).

## LiDAR brightness (2026-12-23)

BEVFusion reads each return's brightness, and was trained on one scanner's:
nuScenes' HDL-32E. A Velodyne corrects its brightness for distance, and not
every one alike, so one surface reads differently on each scanner by
an amount that depends on how far it is. The car's node (`bevfusion_node.cpp`)
passes brightness through, and so did this stage. It now puts the VLP-32C's on
the HDL-32E's scale (`wato_common.sensor_model.AsTrained`). The car has carried
a VLS-128 since 2026-11-24, which this stage passes through as well, so today
both treat brightness alike. Only VLP-32C recordings now get an input the car's
detector did not get at the time.

**How it was fit.** Static patches (0.4 m upright planes, 0.5 m road cells)
that one scanner saw from 7-13 m and again from further away, upright ones only
where both views had the same angle to the surface. Each scanner's far reading
as a function of its near one, then the two chained at equal near readings:
what the HDL-32E would read where this scanner reads x at distance d. Road and
upright weigh the same. Returns within 10 m and retroreflectors (100 and up)
are unchanged. VLP-32C: seven July 7 chunks, none of them 0005 or its
neighbours. VLS-128: the one Nov 24 chunk that is ingested. HDL-32E: scene-0061.

Quartiles of brightness by distance, returns that are not road. Nothing was fit
to these, and the streets differ:

| | 0-7 m | 7-13 | 13-17 | 17-22 | 22-28 | 28-36 | 36-54 |
|---|---|---|---|---|---|---|---|
| HDL-32E, 0061 | 7/21/39 | 14/28/47 | 5/16/39 | 4/8/18 | 4/8/13 | 6/11/17 | 11/17/23 |
| VLP-32C | 1/3/12 | 4/33/60 | 26/48/68 | 24/42/61 | 23/42/60 | 20/37/55 | 26/35/50 |
| VLP-32C, mapped | 1/3/12 | 3/25/44 | 9/17/30 | 5/7/20 | 4/7/14 | 4/8/15 | 11/16/35 |
| VLS-128 | 8/22/38 | 3/11/24 | 4/14/23 | 4/11/19 | 3/9/17 | 2/7/14 | 3/7/13 |
| VLS-128, mapped (not used) | 8/22/38 | 3/10/21 | 3/8/13 | 2/6/7 | 2/5/7 | 3/5/9 | 7/10/14 |

**Does one curve hold?** Fit on one kind of surface or one half of the data,
then used on the other: typical factor off the HDL-32E's reading, unchanged →
mapped, and in how many brightness × distance cells the mapped one is worse.

| | VLP-32C | VLS-128 |
|---|---|---|
| fit on half the chunks (VLS-128: patches), road | 3.4 → 1.15, 1 of 51 | 1.4 → 1.13, 8 of 43 |
| fit on road, used on upright | 2.0 → 1.44, 5 of 14 | 2.0 → 1.39, 3 of 10 |
| fit on upright, used on road | 3.4 → 1.56, 0 of 20 | 1.6 → 1.37, 4 of 16 |

It holds between recordings and roughly between surfaces. The exception is
dark upright surfaces (near reading under 27) at 13-17 m: the VLP-32C reads
them about 1.5 × the HDL-32E and the mapped reading is about half of it. More
than that is off: see "Why people get weaker".

**It fits this car's unit, not every VLP-32C.** Argoverse 2's cars carry the
same model. On four of its logs (checking only, nothing fit) a road patch that
reads 6-12 from 7-13 m reads 0.75 × that at 13-17 m and 0.78 × at 22-28 m;
ours reads 2.0 × at both. The driver's own distance term is zero
(`focal_slope` in its VLP-32C file), so our scanner reports it, and why is
unknown. A recording from another VLP-32C needs its own measurement.

**The detector on chunk 0005** (hand labels, 4,766 vehicle boxes within 54 m,
found within 2 m; 95 % intervals paired by car). Halving is a control: a plain
factor, the ratio of the two scanners' median brightness.

| | unchanged | halved | mapped |
|---|---|---|---|
| found, score ≥ 0.3 | 74.5 | 82.8, +8.4 [+5.7, +11.8] | 88.0, +13.6 [+9.7, +18.6] |
| 0-20 m | 99.6 | 99.9 | 99.9, +0.3 [+0.0, +1.1] |
| 40-54 m | 44.9 | 59.0, +14.0 [+10.4, +17.4] | 70.1, +25.1 [+19.4, +31.4] |
| under 0.5 m/s | 49.3 | 68.4, +19.1 [+9.3, +26.6] | 82.9, +33.5 [+23.1, +40.5] |
| over 2 m/s | 79.5 | 86.1, +6.6 [+4.4, +9.6] | 89.5, +10.0 [+6.8, +14.1] |
| found and IoU ≥ 0.5 | 74.3 | 82.6, +8.3 [+5.7, +11.7] | 87.7, +13.4 [+9.5, +18.4] |
| found and IoU ≥ 0.7 | 63.6 | 67.7, +4.1 [+1.5, +7.2] | 64.2, +0.5 [−4.3, +5.8] |
| average precision, 2 m | 0.913 | 0.958 | 0.981 |

The gain isn't bought with false boxes: at 0.25 false boxes per frame the
mapped input finds 91.6 % against 83.6 %.

**A second detector** trained on nuScenes (CenterPoint, LiDAR only; 134 of the
frames, cars within 51 m) also gains from less far brightness, but no more from
the curve than from halving:

| false boxes per frame | unchanged | halved | mapped |
|---|---|---|---|
| 0.3 | 62.1 | 67.3, +5.2 [+2.5, +7.9] | 60.6, −1.5 [−5.8, +2.6] |
| 1.0 | 74.0 | 81.1, +7.2 [+4.3, +11.0] | 81.8, +7.9 [+4.8, +12.0] |

**Boxes grow.** Against the published sizes of 28 of the cars, width goes from
0.04 to 0.17 m too wide and length from 0.12 m short to 0.10 m long (mean
absolute length error 0.19 → 0.18 m). About 0.15 m of the width is what
the detector was taught. nuScenes' own labels are wider than the cars: their mean
car is 4.63 × 1.97 m, where a line through the 28 published sizes puts a 4.63 m
car at 1.82 m. Without labels, how far the visible side of a car box stands
outside the car's own returns, under 30 m:

| | side outside the returns |
|---|---|
| the detector on nuScenes | 0.09 m |
| nuScenes' labels, 1100 / 0061 | 0.11 / 0.30 m |
| July 7, unchanged | 0.07-0.09 m |
| July 7, mapped | 0.10-0.13 m |

**In the final labels it is a trade** (chunk 0005 to the end of
label_refinement, whole-track estimate on, 5,804 vehicle boxes, 95 % intervals
paired by car):

| | unchanged | halved | mapped |
|---|---|---|---|
| found | 89.1 | 90.4, +1.3 [+0.3, +3.1] | 91.2, +2.1 [+0.7, +4.1] |
| found, under 0.5 m/s | 80.6 | 86.1, +5.5 [0.0, +17.1] | 90.3, +9.7 [+2.3, +22.9] |
| IoU ≥ 0.5 | 78.4 | 79.8, +1.4 [0.0, +3.3] | 79.2, +0.8 [−0.9, +3.0] |
| IoU ≥ 0.5, under 0.5 m/s | 74.1 | 81.2, +7.2 [+1.0, +17.4] | 82.6, +8.6 [+1.3, +18.4] |
| IoU ≥ 0.7 | 33.8 | 30.9, −2.9 [−6.1, 0.0] | 29.2, −4.7 [−8.0, −1.3] |

How much is lost at 0.7 depends on which truth the boxes are held against. The
hand labels are about 0.3 m short and 7-14 cm wide, and began as drafts made
from unchanged brightness:

| unchanged → mapped | IoU ≥ 0.7 | mean IoU, a miss = 0 |
|---|---|---|
| labels as drawn | −4.7 [−8.0, −1.3] | |
| bottoms on the measured road | −2.0 [−7.5, +4.9] | 0.600 → 0.604 |
| published length, label's width | −2.2 [−5.5, +1.3] | 0.700 → 0.706 |
| published sizes, near end kept, width centred | −3.8 [−7.0, −0.4] | 0.717 → 0.708 |

Per car, the mean length error halves (0.16 → 0.08 m) and the width error
doubles (0.05 → 0.10 m); centres sit about 5 cm further from the car. ID
switches 14 → 19. Unmatched boxes 822 → 946: the eight largest groups of new
ones, looked at in the images, are all real cars the labels lack.

**People get weaker.** Where a mask was lifted to a pedestrian on July 7's
`0004`-`0006` (898 boxes), the detector's mean score there goes 0.253 → 0.239
halved → 0.220 mapped, and the share at 0.3 or more 44.0 → 39.5 %
(−4.5 [−11.3, +1.8]). The final labels lose one of eight pedestrian tracks, a
weak one of 71 boxes, 52 of them unverified lifts. The other eight July 7
chunks (score 0.3 or more at a lifted box, intervals paired by object):

| | boxes, objects | unchanged | mapped |
|---|---|---|---|
| people | 5,486, 133 | 51.0 | 49.2, −1.8 [−5.1, +0.7] |
| people, `0010` | 794, 19 | 35.5 | 22.8, −12.7 [−22.0, −1.4] |
| bicycles | 286, 12 | 22.4 | 36.7, +14.3 [+1.3, +34.5] |
| cars | 51,944, 1,196 | 45.2 | 55.2, +10.1 [+6.1, +14.6] |

**Why people get weaker: the curve is too dark off the ground.** Our scanner
reads most road 1.8-2.0 × brighter at 13-17 m than at 7-13 m, and things off
the ground about the same. One curve fit mostly on road maps both. Median
brightness of people's and cars' returns, July 7 ÷ nuScenes' labelled ones (58
people and 73 cars there; 95 % intervals over objects):

| | 10-13 m | 13-17 | 17-22 | 22-28 | 28-36 | 36-54 |
|---|---|---|---|---|---|---|
| people, unchanged | 1.27 | 1.94 | 3.12 | 2.97 | 2.44 | 1.63 |
| people, mapped | 0.87 | 0.79 | 0.56 [0.42, 0.80] | 0.56 [0.47, 0.77] | 0.65 [0.43, 0.85] | 0.84 |
| people, two curves (below) | 0.95 | 1.03 | 1.04 | 0.90 | 0.85 | 0.83 |
| cars, unchanged | 0.83 | 1.60 | 3.75 | 5.75 | 2.96 | 2.70 |
| cars, mapped | 0.60 | 0.73 | 0.80 | 1.15 | 0.78 | 1.23 |
| cars, two curves | 0.66 | 1.04 | 1.88 [0.99, 2.86] | 2.02 [1.28, 2.98] | 1.34 | 1.38 |

In the mapped and two-curve rows, every interval not shown includes 1.

**Two curves were tried and not used.** One for ground returns and one for
everything else, fit on 0061, 1077 and 1100 and the same July 7 chunks, off the
ground on every fixed 0.4 m spot. On held-out halves they are closer to the
HDL-32E (typical factor off, unchanged → this curve → two curves): off the
ground 2.1 → 1.47 → 1.25 and 2.6 → 1.32 → 1.28, ground 2.9 → 1.28 → 1.23 and
3.4 → 1.26 → 1.23. The rule was set before any score was seen: use them unless
clearly worse at finding cars. They are. "Off-ground only" uses that curve for
every return; the detector barely tells it from both, so the final labels were
run with it:

| against this curve | this curve | two curves | off-ground only |
|---|---|---|---|
| detector, `0005`, score ≥ 0.3 | 88.0 | 84.2, −3.8 [−5.2, −2.7] | 84.0, −4.0 [−5.9, −2.6] |
| and IoU ≥ 0.7 | 64.2 | 66.8, +2.7 [+0.4, +4.9] | 67.4, +3.3 [+0.9, +5.6] |
| average precision, 2 m | 0.981 | 0.968 | 0.966 |
| people, eight chunks, score ≥ 0.3 | 49.2 | 50.3, +1.1 [+0.5, +2.2] | |
| people, `0010` | 22.8 | 25.2, +2.4 [+0.3, +4.0] | 25.8, +3.0 [+0.6, +4.7] |
| cars, eight chunks | 55.2 | 52.2, −3.0 [−3.9, −2.2] | |
| final labels, `0005`: found | 91.2 | | 90.4, −0.8 [−1.7, −0.2] |
| found, under 0.5 m/s | 90.3 | | 85.4, −4.9 [−11.7, −0.8] |
| IoU ≥ 0.5 | 79.2 | | 79.4, +0.2 [−1.0, +1.1] |
| IoU ≥ 0.7, as drawn | 29.2 | | 30.9, +1.7 [−0.4, +3.8] |
| IoU ≥ 0.7, published sizes | 65.1 | | 67.2, +2.1 [0.0, +4.5] |
| mean IoU, published sizes | 0.708 | | 0.713 |

**Each curve finds more of what it gets right.** This one puts cars at about
the training brightness and people too dark; two curves put people right and
leave cars too bright, clearly at 22-28 m and probably at 17-22 m. Neither
correction by distance and brightness gets both. Brightness is not the whole
story: unchanged input reads people up to 3 × too bright and still finds the
most of them (35.5 on `0010`).

**It holds on another date.** The curve as fit, nothing refit, on 40 s of
driving from April 6, three months before:

| road patches, far reading ÷ near reading | 13-17 m | 17-22 | 22-28 | 28-36 | 36-45 | 45-54 |
|---|---|---|---|---|---|---|
| near 12-27: HDL-32E | 0.50 | 0.29 | 0.31 | 0.31 | 0.45 | 0.76 |
| July 7, unchanged → mapped | 1.80 → 0.69 | 1.85 → 0.35 | 1.62 → 0.32 | 1.67 → 0.35 | 1.43 → 0.58 | 1.58 → 0.77 |
| April 6, unchanged → mapped | 2.25 → 0.83 | 2.56 → 0.44 | 2.30 → 0.46 | 2.25 → 0.53 | 1.88 → 0.78 | 1.69 → 0.83 |
| near 27-47: HDL-32E | 0.64 | 0.30 | 0.26 | 0.33 | 0.43 | 0.48 |
| July 7, unchanged → mapped | 1.79 → 0.74 | 1.63 → 0.54 | 1.43 → 0.29 | 1.32 → 0.36 | 1.12 → 0.46 | 0.86 → 0.46 |
| April 6, unchanged → mapped | 1.41 → 0.50 | 1.45 → 0.26 | 1.31 → 0.25 | 1.11 → 0.26 | 1.01 → 0.41 | 0.90 → 0.47 |

Over all 24 cells of near reading × distance the April road is 3.4 × off the
HDL-32E unchanged and 1.4 × mapped, with no overall bias (× 1.03) and 2 cells
worse; July 7 goes 3.1 → 1.2. Upright surfaces are untested there: only one
cell has enough patches (1.8 → 1.4). Any other date is untested too.

**The VLS-128's curve is not used.** Its 7-28 m readings are already near the
HDL-32E's, and mapping makes them half as bright. There are no labels for that
drive, so "vehicle" here is any place either run marks in at least nine of the
ten neighbouring frames; on 0005 this test shows the gain the labels show
(74.2 → 88.9 % at 0.3). On the Nov 24 chunk the mapped input finds 87.4 %
against 89.7 % unchanged. The likely reason is the assumption that the scanners
read alike up close, which nothing here can test. Its brightness is passed
through (an empty `AsTrained`).

**Limits.** One recording, scene-0061, sets the training scanner's side: 1100
barely moves. Equal readings within 10 m are assumed, not shown: people at 7-10 m
read 0.82 × [0.48, 1.07] nuScenes', too few to tell. Nothing was
measured past 54 m, where the detector's input ends. An earlier fit stopped at
36 m and held its last value beyond; it found more cars (92.1 %) with boxes
0.2 m too long, because the HDL-32E gets brighter again out there.

## Thinned sweeps on the VLS-128 (2027-01-01)

Four Nov 24 clips (1,310 frames), one whole sweep against five sweeps of every
4th ring (`past_sweeps: 4`, `every_nth_ring: 4`). The detector's boxes:

| | one whole | five thinned |
|---|---:|---:|
| walking people: heading within 30° of their path | 41.5 % | 99.5 % |
| vehicles over 3 m/s: detector's speed / real speed | 0.23 | 0.91 |
| people found within 50 m (score ≥ 0.3) | 61.8 % | 89.4 % |
| vehicles found within 50 m (score ≥ 0.3) | 93.6 % | 95.6 % |
| parked vehicles: step of the centre from frame to frame | 6.6 cm | 5.6 cm |
| points fed, largest frame | 196,794 | 246,551 |

Refined labels, where later stages already make up for most of it:

| | one whole | five thinned |
|---|---:|---:|
| walking people facing within 30° of their path | 96.7 % | 99.3 % |
| people's boxes with a detector box | 77 % | 83 % |
| vehicles facing within 30° of their path | 99.6 % | 99.6 % |
| impossible car size | 8.57 % | 8.42 % |
| vehicle boxes inside another vehicle | 0.34 % | 0.44 % |
| vehicle boxes backwards | 0.25 % | 0.19 % |
| sure detector boxes without a vehicle box | 18 | 44 |

One real parked car is lost and none gained. Most of the 44 are one standing
car, whose box the refinement places up to 9 m off before its first confident
frame.

No frame was cut. Five thinned sweeps pass the 300,000-point budget when a
whole sweep has over 240,000 points in the box on average; the most seen is
196,794, and a whole cloud holds 240,384 (1,878 firings of 128 beams).

## GPU input audit (2026-11-11)

The rebuilt detection image and TensorRT 10.16 engines ran three real frames
of the July bag on an RTX 4090. Each call received `(8, 900, 1600, 3)` images,
eight calibration matrices and eight timestamps, with only `lidar_cc` input
sweep IDs. The frames used 17,983 / 35,933 / 53,911 points from 1 / 2 / 3
centre sweeps and produced 200 raw boxes each.

The isolated camera encoder returned `(8, 32, 88, 80)` features. Repeated
identical inference had zero feature difference. Ablating each view changed
that view's features (maximum absolute delta 2.69–5.03) and changed the other
seven views by exactly zero. All eight full-model ablations exceeded five
times the repeat score variation in the saved report. Full-model inference
includes stochastic LiDAR voxelization; an earlier SW repeat fell below that
conservative threshold. The deterministic encoder probe establishes per-view
processing independently of final detection changes on a particular frame.

The machine-readable report was
`data/artifacts/eval_runs/bevfusion_8cam_cc_inputs.json`, gitignored and no
longer on disk. Reproduce it inside the detection image after ingest and
LiDAR preprocessing:

```bash
python3 /ws/src/detection_3d/scripts/audit_inputs.py \
  --bag sensors_2026_07_07_23_01_24_2_with_eidos_mcap \
  --config /ws/src/detection_3d/config/detection_3d.wato.yaml \
  --frames 3 --ablate-cameras \
  --out /data/artifacts/eval_runs/bevfusion_8cam_cc_inputs.json
```
