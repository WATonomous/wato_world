# perception_2d: measurements behind the defaults

The measurements behind perception_2d's defaults. The behaviour
itself is in the component README. "The debug clip" is 181 frames of one WATO
pano camera at 1280×1024; timings are on an RTX 5070 Ti.

Paths under `data/artifacts/eval_runs/` name local, gitignored run
directories that no longer exist; the text records what their scripts and
tables showed.

## Detector backends

- YOLO26-x takes ~30 ms per keyframe at `imgsz: 1280`.
- `detection.yolo.iou` does nothing with YOLO26: the model is end-to-end, and
  ultralytics 8.4.175's `non_max_suppression` takes its branch for such models,
  keeping rows above `conf` (class filter, `max_det`) and returning before any
  IoU suppression (`ultralytics/utils/nms.py`). Overlapping boxes reach the
  tracker as they are; the birth gate decides whether one starts a track.
- Ultralytics treats a numpy image as BGR. Passing the pipeline's RGB frames
  straight through measurably changed detections on a WATO frame (a fire hydrant
  and a stop sign were lost, every score shifted), so `detect()` converts.
- COCO semantics, not bugs: the campus shuttle comes out `truck`, and a cyclist
  is a `person` (→ pedestrian) plus a separate `bicycle`.
- Ego-vehicle false positive: PANO_NN (front) sees the hood along the bottom
  ~15 px (x ≈ 450–850 at 1280×1024). YOLO scores it `car` at 0.26–0.35 and SAM2
  tracks it for the rest of the clip (a 161-frame masklet on the debug clip).
  GroundingDINO did not fire on it.

## Detector: COCO YOLO vs nuImages R-CNNs, YOLOE and SAM 3 (2026-11-26/27)

The Nov 24 VLS-128 drive (`pano_lidar_cc_20261124_124947_2`) with the shipped
config. Its odd-shaped output vehicles traced back to their masklets, hand
labelled from contact sheets (one reviewer):

- 7 junk objects that YOLO started a car / truck / bus track on: garbage
  bins, a tire, a concrete lump, a dark post, a sign board, a black sign base,
  and a storefront ~95 m away with display cars under its canopy, called a
  `bus` (Nov 24 track 0002-86);
- 12 real vehicles that are hard to see (behind a fence, shelter glass or a
  railing, a roof over the car ahead, 80-160 m away);
- 8 real vehicles in clear view.

Detectors: YOLO26-x through `models/yolo_detector.py` (the pipeline's call,
`conf` 0.25); mmdetection3d's nuImages Cascade Mask R-CNN R-50
(COCO-20e, 52.8 nuImages box AP) and HTC X-101-64x4d DCN (57.3), run in
mmdet 3.3 / mmcv 2.1 with mmdetection3d's nuImages test scale (1600, 900);
YOLOE-26x-seg (Ultralytics 8.4, `set_classes` with the taxonomy: car, truck,
bus, motorcycle, bicycle, person; MobileCLIP2 text encoder; imgsz 1280); and
SAM 3 image mode (facebookresearch/sam3 at 31cb7e6, `facebook/sam3` at
3c879f3, one text prompt per class as above, its 1008 px square input,
bfloat16 as its example runs it; score = query × presence).
A detection supports a mask when a vehicle box (car, truck, bus; nuImages
also trailer, construction vehicle) has IoU ≥ 0.5 with the mask's bounding
box (`iou_match_threshold`). Scripts and outputs were in the session
scratchpad, not the repo.

Every other image of each masklet (the keyframes; share of them boxed,
mean over masklets, and the worst masklet):

| | YOLO @0.25 | Cascade @0.3 | HTC @0.3 | YOLO ∪ HTC | YOLOE @0.25 | SAM 3 @0.5 |
|---|---|---|---|---|---|---|
| junk | 0.04 | 0.03 | 0.04 | 0.07 | 0.10 | 0.01 |
| junk objects ever boxed (all images, IoU ≥ 0.3) | 7 / 7 | | 4 / 7 | | 4 / 7 | 1 / 7 |
| hard vehicles | 0.80 (worst 0.04) | 0.67 | 0.75 (worst 0.00) | 0.92 (worst 0.74) | 0.66 | 0.79 (worst 0.00) |
| clear vehicles | 0.91 | 0.91 | 0.88 | 0.93 | 0.74 (worst 0.00) | 0.91 |
| ms / image (RTX 4090) | 35 | 47 | 113 | | 35 | ~450 (6 prompts) |

On nuScenes (both GT scenes, the 6 cameras at the 79 annotated instants, 460
images): the ground-truth 3D boxes projected at each image's pose (hull of
the corners), a target if the frame's LiDAR has a return inside it (the
devkit's filter); out-of-taxonomy classes (barriers, cones, construction
vehicles) and boxes without a return are ignore regions. Projected hulls are
looser than the visible object and many targets are mostly occluded, so
absolute scores are low for every detector; IoU ≥ 0.3:

| AP50 (IoU ≥ 0.3) | vehicle | car | truck | bus | pedestrian | two-wheeler |
|---|---|---|---|---|---|---|
| YOLO26-x | 0.53 | 0.45 | 0.63 | 0.79 | 0.39 | 0.12 |
| YOLOE-26x | 0.45 | 0.33 | 0.59 | 0.80 | 0.26 | 0.14 |
| SAM 3 | 0.58 | 0.51 | 0.70 | 0.87 | 0.37 | 0.17 |
| HTC (nuImages, in-domain) | 0.57 | 0.55 | 0.77 | 0.78 | 0.48 | 0.20 |

At the operating thresholds SAM 3 @0.5 has YOLO @0.25's vehicle precision
(0.40) with more recall (0.72 vs 0.70) and 1.7 vs 1.6 false boxes an image.

- **Junk lives on the keep-alive, not on repeated boxes.** YOLO boxes each
  junk object in 1-4 of its 21-81 images (all images, mask IoU ≥ 0.3), at
  0.31-0.48 except the sign board. That is enough to start a track, and
  `support_min_area` (1%) exempts these small masks from losing keep-alive,
  so they last 20-80 frames.
- **nuImages rejects some junk, not all.** HTC never boxes the tire, the
  lump or the post; it boxes the sign base (≤ 0.56), the grey structure
  (bus 0.66, the storefront), the sign board and, in one frame, a car-like
  shape at the image edge beside the bins (0.93).
- **The two miss different vehicles.** HTC finds the 160 m truck in 81% of
  keyframes (YOLO 4%) and misses the car whose roof shows over the car ahead
  (0% vs 96%: its boxes don't match the visible part). On 160 random images
  both give ~4.9 vehicle boxes per image; of 30 sampled boxes only YOLO gave,
  about 10 are the ego rack (dropped by the ego mask) and most others small
  distant cars on the road; of 30 only HTC gave, most are parked or
  partly hidden cars behind fences, about 6 junk (a hedge, a porch, blurs).
- **YOLOE is worse than YOLO** on both: fewer vehicles and pedestrians on
  nuScenes, one clear WATO car never boxed, and the storefront a `bus` in 19
  of its 23 images (YOLO 4).
- **SAM 3 rejects the junk at YOLO's recall.** At its default 0.5 it boxes
  none of the bins, tire, lump, post, sign base or storefront in any image
  (their best scores 0.10-0.33; the storefront 0.23); the sign board, whose
  masklet drifts onto a real car, in 13 of 64. Hard and clear vehicles: the
  same shares as YOLO. Of 30 sampled boxes on the random images only YOLO
  gave, about 9 are the ego rack, 5 junk (a grey utility cabinet as `truck`,
  an office trailer, dark blobs) and 15 small distant cars SAM 3 scores
  under 0.5; of the 26 only SAM 3 gave, most are real (vehicles behind a
  construction fence, partly hidden parked cars), about 6 junk (blurs, a
  sign) and a few red construction machines as car / truck. It is ~13×
  YOLO's time per image.
- **SAM 3 / 3.1 video** (each its own detector, tracker and temporal rules
  at their defaults; `facebook/sam3` 3c879f3, `facebook/sam3.1` daa6319) on
  the 23 clips holding the labelled masklets, whole clips in one session
  (`eval_runs/2026-11-27_sam3`, scripts there). Out of the box both run out
  of a 24 GB RTX 4090 at WATO density. Profiled frame by frame, two settings
  are the cause, neither documented upstream: SAM 3.1's detector runs 16
  frames a batch (`batched_grounding_batch_size`; ~18.7 GiB peak on a busy
  60-frame window, 4 peaks at ~7.5 GiB at the same speed), and the per-frame
  output mask cache (`cached_frame_outputs`) stays on the GPU, growing
  ~31 MB a frame (a 457-frame clip ran out at frame 352; kept on the CPU it
  finishes at a 13.8 GiB peak, outputs identical on a test clip). The
  tracker's `offload_output_to_cpu_for_eval` and
  `trim_past_non_cond_mem_for_eval` changed nothing. With both changes and
  `max_num_objects` 64 (never more than 21 in a frame) every clip runs whole
  (peaks 17-18 GiB). Share of the labelled keyframes covered (a video object
  whose mask box has IoU ≥ 0.5 with the labelled mask's):

  | | YOLO @0.25 | SAM 3 image @0.5 | SAM 3.1 video | SAM 3.1 video, car | SAM 3 video, car |
  |---|---|---|---|---|---|
  | junk objects ever covered | 3 / 7 | 1 / 7 | 1 / 7 | 1 / 7 | 1 / 7 |
  | hard vehicles | 0.80 | 0.79 | 0.54 | 0.54 | 0.73 |
  | clear vehicles | 0.91 | 0.91 | 0.76 | 0.71 | 0.83 |
  | s per image and prompt | | | 0.13 | | 0.26 |

  SAM 3.1's multiplex tracker loses vehicles its own detector boxes in
  dense traffic: of 223 such keyframes, 78 have no object there, 95 an
  object over a part of the vehicle (a window, a corner of the van seen over
  the car ahead: 0.98 → 0.10 on that one) and 50 one masklet over a row of
  two or three cars; 58% of those vehicles score 0.50-0.65 on the image
  detector, under SAM 3.1's `new_det_thresh` 0.65 for starting a masklet.
  SAM 3's per-object tracker covers the van whole (1.00) and stays near its
  detector; the only junk either covers is the sign board, whose labelled
  masklet drifts onto a real car. The labelled masklets are the current
  pipeline's, so these shares measure agreement with it, not recall. Of 24
  keyframes drawn at random where SAM 3 video (car) matches none of a real
  vehicle's mask (221 such), the current mask is right and SAM 3 missed the
  vehicle in 11 (6 behind a fence or dark on grass, 5 mostly hidden behind a
  nearer SUV with only a sliver showing), SAM 3's box covers the vehicle and
  a neighbour or a sign in 6, the current mask is a fragment or has drifted
  in 3, and 4 are the 160 m blob, unjudgeable
  (`eval_runs/2026-11-27_sam3/out/disagree_sam3video.jpg`). The
  sam3 repo at 31cb7e6 (its HEAD on 2026-11-27) passes
  `offload_state_to_cpu` to the multiplex model's `init_state`, which
  rejects it; the test drops the argument.
- nuImages not adopted: neither YOLO nor HTC alone separates junk from
  hard vehicles. Their union boxes every hard vehicle in ≥ 74% of keyframes and each junk
  object in ≤ 20%, which is the regime SAM 3's masklet detection score assumes
  (a masklet is shown while matched in at least half its frames); the small
  distant cars that made `support_min_area` necessary (boxed at 3-40% of
  keyframes, "Masks on a full bag") are not in this sample. nuImages weights
  carry the nuScenes non-commercial terms.

## `detection.backend: sam3` end to end (2026-11-28)

Both nuScenes GT scenes, perception_2d through label_refinement with the
shipped defaults, `detection.backend` `yolo` vs `sam3` the only difference,
each arm in its own artifact root from one frozen copy of the source
(`eval_runs/2026-11-27_sam3/e2e`; perception_2d in an image with the sam3
package at 31cb7e6 for both arms). Scored at 2 m (`eval_proposals.py`,
`eval_tracks.py`, `eval_refined.py`):

| scene | arm | masklets | fused R / P | HOTA | IDF1 | IDSW | true / false tracks | refined R / P | car R | ped R |
|---|---|---|---|---|---|---|---|---|---|---|
| 0061 | yolo | 573 | 0.315 / 0.707 | 0.363 | 0.408 | 14 | 44 / 18 | 0.332 / 0.847 | 0.619 | 0.218 |
| 0061 | sam3 | 605 | 0.315 / 0.708 | 0.356 | 0.399 | 12 | 45 / 18 | 0.321 / 0.839 | 0.619 | 0.203 |
| 1100 | yolo | 168 | 0.603 / 0.855 | 0.654 | 0.692 | 5 | 29 / 3 | 0.600 / 0.887 | 0.704 | 0.597 |
| 1100 | sam3 | 153 | 0.600 / 0.864 | 0.657 | 0.705 | 8 | 30 / 3 | 0.601 / 0.900 | 0.730 | 0.588 |

- **A near-tie on nuScenes.** nuScenes has little of the junk SAM 3 rejects
  on WATO, so this checks for harm: proposals match to the third decimal,
  scene-1100's refined labels lose 6 false boxes, and both scenes lose a
  little pedestrian recall; on 0061 motorcycles go 0.50 → 0.36 and bicycles
  0.16 → 0.22.
- eval_refined's car median IoU on 0061 reads 0.600 → 0.475, but every
  car-class refined box is identical between the arms (83 instants matched
  to the same ground-truth cars, median IoU 0.591 in both): the eval matches
  across classes by score, ~20% of its 99 car hits are other classes' boxes
  near zero IoU, and a few of those differ, so the median lands across the
  gap. Same hits, class accuracy and size errors.

On the Nov 24 WATO drive (chunks 0000 and 0002, which hold the junk objects;
`perception_2d.wato.yaml` with `backend: sam3` against the shipped YOLO run,
whose effective config differs only by the new `sam3` block):

| | YOLO (shipped) | sam3 |
|---|---|---|
| car masklets, 0000 / 0002 | 519 / 536 | 440 / 436 |
| pedestrian masklets | 178 / 145 | 178 / 149 |
| sign base, concrete lump, bins, storefront `bus`: share of their keyframes with a masklet | 1.00 each | 0.00 each |
| clear car / car behind a construction fence / 160 m blob | 1.00 / 1.00 / 1.00 | 1.00 / 0.71 / 0.08 |

- 181 YOLO vehicle masklets have no sam3 counterpart (no sampled mask
  matched at box IoU ≥ 0.5) and 48 the reverse. Of 24 drawn from each:
  YOLO-only about 13 junk (hedge and wall blobs, a dumpster and an electrical
  cabinet as `truck`, signs) and 10 real, mostly small distant cars it
  scores 0.27-0.47; sam3-only about 11 real (behind fences, partly hidden)
  and 9 junk (a dark doorway, hedge blobs, a storage container).
- What reaches the labels: 26 of the 181 supported a kept track of the
  shipped run. About 18 are junk and carry most of those tracks' instants —
  the sign base as `truck` (63), the storefront `bus` (30), the lump (21),
  bins, three dumpsters, a red container, hedge blobs, two people as `car`
  (~300 instants) — and about 8 are real, most of them one car behind the
  construction fence (~40 instants).
- Downstream stages were not rerun for these two chunks; the shares above
  are against the shipped run's masklets, and they miss the junk only SAM 3
  makes (next).

The whole split, all eight chunks, perception_2d through label_refinement
with `perception_2d.wato.yaml` (`backend: sam3`), against the 2026-11-27
outputs (YOLO, otherwise the same source and configs:
`eval_runs/2026-11-28_nov24_sam3`, `compare.py`, `scripts/only_tracks_3d.py`):

| | YOLO | sam3 |
|---|---|---|
| masklets (car / truck / bus / pedestrian) | 4060 (3198 / 212 / 31 / 608) | 3514 (2725 / 154 / 22 / 599) |
| labelled junk objects with a masklet on > half their keyframes | 7 / 7 | 1 / 7 (a sign board, 0.76) |
| labelled hard / clear cars, same | 12 / 12, 8 / 8 | 11 / 12 (not the 160 m blob), 8 / 8 |
| lifted rows, LiDAR-verified share | 68153, 0.483 | 65663, 0.504 |
| kept tracks (car / truck / bus / pedestrian / class-less) | 499 (350 / 34 / 8 / 84 / 22) | 476 (335 / 30 / 8 / 76 / 26) |
| oversized refined tracks, longest | 31, 20.0 m (the storefront `bus`) | 25, 13.0 m |

- The labelled objects were drawn from YOLO's masklets, so YOLO matches all
  of them by construction and none of SAM 3's own junk is in the set.
- **False labels move, they don't shrink.** Kept tracks supported by vehicle
  masklets only one run has, checked in 3D against the other run (an owned
  row of a kept track within 2 m at the same instant) and then by eye:
  - only in the YOLO run: 13 junk tracks, 344 owned instants (a McDonald's
    sign as `truck`, the storefront `bus`, a tire, bins, a dumpster, a sign
    on a pole, a hedge, a mask hopping between parked cars), and one 103-instant
    box on a bucket truck's boom beside the track both runs have on its body;
  - only in the SAM 3 run: about 8 junk tracks, ~510 instants: a dumpster or
    hoarding behind a construction fence as `truck` in two chunks (178 + 94),
    one storage container as two `truck` tracks (113 + 36), dark garage and
    underground-parking openings as `car` (36 + 8 + ~28), a track that starts
    on bins (~49). SAM 3 scores them 0.51-0.60, just over its 0.5 threshold.
  - No real vehicle is tracked by only one run, except one 50-instant blob far
    down the road in the YOLO run that can't be judged.
- SAM 3's junk is fewer, larger objects: container-sized, static and LiDAR
  verified, so each lives long. YOLO's is many small ones. Neither run
  boxes the other's junk (0 of those instants are covered by the other run).
- Cost: perception_2d took 22-28 min a chunk with SAM 3 (8 chunks 3 h 8 min,
  on a 4090 shared with another user's 6.4 GB process).

## Mask propagation backend: stock SAM2 vs DAM4SAM (2026-11-05)

Both nuScenes GT scenes run end to end with each `segmentation.backend`,
everything else the shipped defaults and the same code (CUDA hole filling on
for both), each into its own artifact root from the same ingest and
lidar_preprocessing outputs, on an RTX 4090. Scored by the boxes downstream
(`eval_proposals.py`, `eval_tracks.py`, `eval_refined.py`, 2 m matching):
there is no mask ground truth.

| scene | backend | masklets | fused hits / preds | true / false tracks | objects in one track | refined recall | car IoU | car yaw (°) |
|---|---|---|---|---|---|---|---|---|
| 0061 | sam2 | 693 | 352 / 495 | 60 / 46 | 0.45 | 0.34 | 0.36 | 2.9 |
| 0061 | dam4sam | 710 | 356 / 497 | 62 / 45 | 0.50 | 0.35 | 0.36 | 2.5 |
| 1100 | sam2 | 222 | 372 / 461 | 37 / 19 | 0.56 | 0.60 | 0.30 | 2.9 |
| 1100 | dam4sam | 233 | 368 / 458 | 35 / 22 | 0.56 | 0.60 | 0.30 | 3.1 |

- **No measurable difference.** Every gap is a few matches in ~350 or two or
  three tracks, and its sign flips between the scenes; identity switches
  (0.06 → 0.04 on scene-0061, 0 on scene-1100) and motion-state accuracy
  (0.78, 0.88 for both) agree too. Boxes here come from LiDAR points, so a
  mask change matters only where it changes which points an instance claims.
- **The masks barely differ either:** 51.1k vs 50.6k and 43.1k vs 43.1k
  masks, empty-mask share 2.1 / 2.3% and 0.6 / 0.6%, median threshold
  stability 0.936 / 0.936 and 0.930 / 0.932. DAM4SAM's masklets are slightly
  more and shorter (median 44 vs 45, 80 vs 88 images).
- **Same cost:** the perception pass (depth included) took 13 min on
  scene-0061 with either and 12.8 / 14.2 min on scene-1100.
- DAM4SAM stays the default: nothing measured here favours either, and its
  published case (distractors over long clips) is WATO's panoramic clips,
  which have no ground truth. These scenes are 20 s; whether it helps on
  WATO is unmeasured.

## Birth gate, back-fill and DAM4SAM memory (2026-11-07)

`sensors_2026_07_07-23_01_24_2` chunk 0005, PANO_SS, all 679 images, through
`scripts/diagnose_masks.py` (YOLO + DAM4SAM, no depth or DINOv2) on an RTX
4090, the same code both times. "Old" turns the four changes off
(`birth_gate: none`, `backfill_frames: 0`, `dam4sam.update_delta: 5`,
`memory_min_predicted_iou: 0`); "new" is the shipped `perception_2d.wato.yaml`.
A second "new" run reproduced the first exactly.

| policy | masklets | masks | births refused | back-filled masks | predicted IoU ≤ 0.5 | time |
|---|---|---|---|---|---|---|
| old | 208 | 14,833 | – | – | 21.8% of masks | 364 s |
| new | 122 | 8,769 | 279 of 401 | 267 (74 tracks) | 13.8% of masks | 274 s |

- **Refused births are duplicates.** By detector score: 135 / 191 refused at
  0.25-0.4, 100 / 123 at 0.4-0.6, 44 / 63 at 0.6-0.8, none of 24 at ≥ 0.8.
  All 16 of a random sample were drivers boxed as `pedestrian` inside a
  tracked car, a pedestrian already tracked, or a box on a car whose mask
  already covers it.
- **What the old run had that the new one lacks.** Matching both ways at
  pixel IoU 0.5 on every 5th image (as `compare` does), 2,198 old masks
  (14.8%, 90 masklets) have no new mask. The 16 largest losses (~1,540 of
  those masks) are drivers and windshields (8 masklets, 1,088 masks: the
  `pedestrian` / `car` boxes inside cars that ran for 48-248 images), a second
  mask over the top of the car behind the ego vehicle (a 0.82 box, 173
  masks), a part box on a car, and a cluster of distant cars both runs mask
  but split differently. None was a real object the new run lost. The other
  74 masklets are unreviewed.
- **Back-fill** gained 74 of 112 later births a median of 2 images (stops:
  53 lost mask, 56 already tracked, 3 at the 20-image span). Long back-fills
  extend the same object, junk tracks included (a price sign as `truck`, a
  hydrant as `pedestrian`). One drifted: a bus followed back behind a hedge
  latched onto a post for ~8 images, with predicted IoU 0.71-0.83 throughout,
  so neither SAMURAI's 0.5 gate nor Seg2Track's ≤ 0.1 removal would stop it.
- **Each change alone**, on the same camera (old policy plus that one change),
  matched against "old" both ways at pixel IoU 0.5 on every 5th image:

  | change alone | masklets / masks | old masks unmatched | its masks unmatched |
  |---|---|---|---|
  | birth gate | 121 / 7,958 | 2,105 (14.2%) | 46 (0.6%) |
  | back-fill | 208 / 15,081 | 0 | 245 (1.6%) |
  | `update_delta: 2` | 198 / 13,687 | 501 (3.4%) | 245 (1.8%) |
  | memory gate | 203 / 14,910 | 640 (4.3%) | 337 (2.3%) |

  The gate makes the whole reduction and back-fill only adds; without the
  gate, 138 of its 197 back-fills stop on the track they duplicate. Δ = 2 and
  the memory gate reshape masks both ways; the largest differences either way
  are junk or duplicate masks (windshields, drivers, a second mask on the car
  behind), no real object gained or lost among those viewed. Δ = 2 lowers the
  share of masks with predicted IoU ≤ 0.5 to 18.0%; the memory gate alone
  raises it to 23.5% (it refused 3,423 frames).

### Downstream, on nuScenes and a WATO chunk

Each arm runs perception through label_refinement in its own artifact root,
linked to the same ingest and lidar_preprocessing outputs, with the default
configs; "new" reuses "old"'s depth maps, so the mask policy is the only
difference. "+gate" is old plus the birth gate; "−back-fill" is new without
back-fill. Scored at 2 m (`eval_proposals.py`, `eval_tracks.py`,
`eval_refined.py`). Roots: `data/artifacts/eval_runs/2026-11-07_mask_policy/`
(the two-chunk scene's ingest and LiDAR outputs are in its `nusc1100_new`
root, whose absolute URIs they hold).

| scene | arm | masklets | fused hits / preds | true / false tracks | switched | motion | refined R / P | car IoU | car yaw (°) |
|---|---|---|---|---|---|---|---|---|---|
| 0061 | old | 694 | 362 / 495 | 61 / 54 | 0.082 | 0.76 | 0.356 / 0.796 | 0.36 | 2.5 |
| 0061 | +gate | 575 | 361 / 491 | 58 / 51 | 0.070 | 0.74 | 0.355 / 0.794 | 0.36 | 2.5 |
| 0061 | −back-fill | 573 | 360 / 498 | 60 / 49 | 0.055 | 0.76 | 0.354 / 0.783 | 0.36 | 2.9 |
| 0061 | new | 573 | 367 / 518 | 63 / 53 | 0.056 | 0.74 | 0.361 / 0.761 | 0.33 | 6.2 |
| 1100 | old | 226 | 376 / 461 | 39 / 19 | 0.049 | 0.92 | 0.611 / 0.838 | 0.30 | 5.4 |
| 1100 | −back-fill | 168 | 378 / 460 | 34 / 17 | 0.054 | 0.92 | 0.614 / 0.844 | 0.30 | 3.0 |
| 1100 | new | 168 | 385 / 476 | 42 / 19 | 0.045 | 0.96 | 0.624 / 0.828 | 0.30 | 3.0 |
| 0061 ×2 | old | 969 | 362 / 496 | 66 / 48 | 0.066 | 0.81 | 0.349 / 0.780 | 0.37 | 4.8 |
| 0061 ×2 | new | 820 | 368 / 518 | 67 / 50 | 0.051 | 0.83 | 0.363 / 0.770 | 0.37 | 9.5 |

"switched": share of tracks switching objects; "motion": motion-state
accuracy when judged. The two-chunk seam keeps 0.31 of 13 crossing objects in
one track either way.

- **The gate removes masklets without touching the boxes**: 17-26% fewer,
  identical refined recall, precision, car IoU and heading on 0061, and fewer
  identity switches. It refused 30-42% of the boxes no track matched.
- **The memory changes** (Δ = 2, SAMURAI's gate) are within noise on 0061
  and lower car heading error on 1100 (5.4° → 3.0°).
- **Back-fill** adds 6-9 fused hits per scene (about +2% recall) for 16-22
  more boxes, so precision falls 1-2 points; on 1100 it adds 8 true tracks
  and lifts motion-state accuracy to 0.96. On 0061, in both chunkings, it
  also extends one parked car (GT 22183) so that its box absorbs extra
  points: as one chunk its two old tracks become one whose centre wanders
  1.9 m, it is judged moving and sized from percentiles (+0.38 m wide,
  +1.09 m long); as two chunks it stays parked but grows +0.42 m / +1.25 m.
  That one car, with about nine GT cars in the scene, is the whole car IoU
  and heading regression. A car only the new policy finds (GT 2143) adds a
  poor box (1.65 m off).
- **WATO chunk 0005** (all 8 cameras, same depth, no ground truth): masklets
  1,081 → 831, lifted instances 798 → 593, labelled points 513k → 521k,
  lifted rows 8,586 → 8,888, fused rows 10,024 → 10,322. proposal_generation
  discards 33% fewer 3D candidates (14,925 → 10,051) while emitting more:
  the duplicates the gate refuses were reaching 3D only to be thrown away.
- **Full bag** (the 2026-11-07 rerun against the 2026-11-06 run, which also
  predates independent masks): 8,302 → 6,105 masklets, 5,331 → 4,400 lifted
  instances, 88,435 → 90,800 fused proposals, 2,669 → 2,757 tracks; the gate
  refused 6,653 of 12,763 unmatched boxes.

## Masks on a full bag (2026-10-31)

`sensors_2026_07_07-23_01_24_2` (eidos poses), 11 chunks, 8522 masklets;
flags from 8 evenly spaced masks per masklet:

- Ego body: the rear and side cameras (PANO_SS / SE / SW, once NW) see the
  vehicle's rack along the bottom of the image. YOLO boxes it as `truck` at
  0.25–0.42 and SAM2 tracks it for the whole chunk: 44 masklets (0.5%) holding
  31% of all mask pixels. Some of these masks then spread over the road or the
  sky (a 0.31 `truck` covering the whole sky in 0004 / PANO_SW).
- Drift: a pedestrian prompted at the image edge became a 341×58 px smear over
  parked cars and a hedge within 40 frames and was recorded for 160 more. 79 of
  878 pedestrian / bicycle / motorcycle masklets are 1.6× wider than tall.
- Parasites: 5.9% of masklets are speckle (median fill < 0.2 or < 60 px), e.g. a
  pedestrian track left as 6–80 px on a car's hood for 313 frames.
- 37.5% of masklets are seeded by a detection scoring < 0.35.

The ego mask (`perception_2d.wato.yaml`) was traced from the per-pixel median of
every 20th image of the bag: the scene blurs out while driving and the rack
stays sharp. The masks of the 44 rack masklets fit it closely; PANO_SS also
sees an antenna above the rack that no masklet covered, and EE / WW see no part
of the car (WW's median shows only a faint shadow, which YOLO never fired on).
Polygons are the union, dilated 6 px, simplified to within 2 px.

`ego-mask` automates that (`ego_mask.py`). Pixel statistics could not:
over the drive the rack's grey-level std (median 27–51 inside the polygons) is
no lower than the scene's, and the median frame-to-frame difference is 0–2
grey levels on sky and road as on the rack, so neither thresholds to the body
(IoU ≤ 0.5 with the polygons at any threshold). Run on chunks 0006–0010 of the
run without an ego mask, its body test picked 19 masklets on the six cameras
that see the car (none on EE / WW); at most 1.9% of their pixels fall outside
the traced polygons, and its draft polygons match them at IoU 0.95–0.99. What
the draft lacks is the PANO_SS antenna (2.7% of that camera's polygons), which
no masklet covered.

Detector support (`support_keyframes`, `support_min_area`, `birth_score`) on
four clips: 0009 / PANO_SS, 0006 / PANO_EE and two PANO_SW clips. The detector was replayed on every keyframe against the
masks of a run without the support rules (417 masklets, 9150 keyframe-masks),
and the tracks it removes were labelled by eye: 11 junk (the sky / road / hood
`truck`s, the pedestrian smear, a billboard `truck`, blobs on hedges and signs,
a person behind a shop window) and 15 real (cars parked behind a hedge or in
lots, 20–60 px wide). Real distant cars are boxed once at 0.25–0.4 and then at
3–40% of keyframes; junk at 0–13%, so support alone doesn't separate them:

- SAM 3's rules as such: confirmation (support at the next 1–2 keyframes, or
  SAM 3's hotstart, at most half the first 6–8 missed) kept 26–48% of the
  real keyframe-masks; an ungated keep-alive of 15 kept 76% of real and 16% of
  junk, of 50 kept 97% / 40%.
- By size: masks over 0.3% of the image, other than junk, are boxed at 89–97% of
  keyframes (under 0.1%: 63%); junk over 0.3% at 0–2%. Counting only keyframes
  whose mask bbox covers ≥ 1% of the image, keep-alive 5 kept every real
  keyframe-mask and cut two unlabelled masklets besides the junk: the road
  then hood of 0006 / PANO_EE (`car` 0.25, 458 frames) and a minivan masked
  over its rear half only. Junk kept: 45% — the small static false positives
  (billboard, hedge blobs), which only a better detector removes.
- Mask growth since the last supported keyframe (> 3–6×) cut 3–6 masklets
  and only the smear among the junk: the sky and road masks are large from
  the first frame (the sky `truck`'s seed box was 774×527).
- Re-prompting fired 0–3 times per clip and changed the number of masks
  written by at most 0.2%; whether it improves them is unmeasured.

Run with those defaults (keep-alive 5 over 1%, no confirmation), the four clips
lost 1770 of 18098 masks (10%), all from 6 tracks: the smear (from where its
mask passed 1% of the image), both 0004 / PANO_SW `truck`s (698 masks, 29% of
that clip), the 0001 road `car` and half-masked minivan, the 0006 road / hood
`car` (458 of that clip's 846). Every other mask of the run without the rules
is still covered at IoU ≥ 0.5.

Tracks born touching the left, right or top image edge (1690, 20% of masklets)
are not worse: 1.2% fragments against 7.1% for tracks born inside, and the same
0.9% of wide pedestrian / bicycle / motorcycle masks. They only grow more than
8× between samples more often (16% vs 4%), as objects entering the view do. So
births at the border are not suppressed.

Traffic cones and barriers, the two nuScenes classes COCO lacks: the pinned
GroundingDINO prompted with only `traffic cone . barrier .` over 1992 sampled
images (every 30th per camera) gave 252 cone and 1065 barrier detections ≥ 0.25.
The top barrier hits were sound walls, fences and the ego rack; no temporary
road barrier appeared. Cone hits mixed a few real cones and construction drums
with fire hydrants, yellow bollards and poles. Neither is usable as labels, so
both are left out of the taxonomy.

## SAM2 track ending

When an object leaves the image or is covered, this SAM2 build keeps its id
alive and within 0–30 frames usually reports it on a different, similar object
nearby. On the debug clip every such resume was wrong: one pedestrian's masklet
walked out of view and reappeared on a car, three other pedestrians and a parked
car; an oncoming car's masklet jumped onto a parked car in the frame it left the
image. That is why tracks end (`drop_lost_after_frames`).

The cost: a genuinely occluded object comes back as a new masklet, and an
object the detector never finds is no longer covered by a hijacked track (5
frames of a dark figure GroundingDINO never detected were previously masked
under another pedestrian's id as `motorcycle`).

## Speed (debug clip, full tracking pass)

| setting | time | peak VRAM | masklets |
|---|---|---|---|
| float32, never end tracks | 283 s | 7.3 GB | 25, four hopping between objects |
| bfloat16, never end tracks | 63 s | 7.3 GB | 26 |
| bfloat16 + current defaults | 27 s | 4.6 GB | 26, none hopping or duplicated |

Runs are bit-for-bit repeatable. bfloat16 moves masks no more than feeding SAM2
the source JPEG instead of a re-encode does (per-frame IoU vs the float32 path
0.981 vs 0.980 mean). SAM2's `vos_optimized=True` (torch.compile) is unusable
with this per-object tracker: 224 s of compile, then a CUDA-graphs buffer-reuse
error in memory attention.

## Masklet descriptors (2026-11-12)

What `embed` writes, and why it is shaped so. Two nuScenes scenes, one of them
at night (scene-1100), DINOv2 ViT-L/14: not WATO accuracy.

How well a descriptor tells one object's masklets (another camera, or a new
masklet after SAM2 lost it) from those of same-class objects that come
within 3 m of it. AUC over masklet pairs labelled through nuScenes GT (106
same / 258 different pairs on scene-0061, 59 / 51 on scene-1100), 16 images
per masklet, DINOv2 ViT-L/14 throughout:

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
