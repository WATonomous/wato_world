# proposal_generation: measurements behind the defaults

The measurements behind proposal_generation's defaults. The behaviour itself
is in the component README. The sections up to "Camera-overlay alignment"
(2026-11-08) are on `sensors_2026_07_07_23_01_24_2_with_eidos_mcap`, all 11
chunks, `proposal_generation.wato.yaml`, unless stated, as it was ingested
then: one `lidar_cc` VLP-32C sweep plus one `lidar_ne` VLP-16 sweep a frame,
8 pano cameras. It has been ingested with `lidar_cc` only since 2026-11-13.
Later sections name their own bags. The largest-group radius and runtime
figures describe `largest_group`, still the default lifted cleanup. The
opt-in SAL scan-cluster matching, its assumptions and its validation are in
[sal_scan_cluster_refinement.md](research/sal_scan_cluster_refinement.md);
the radius ablation doesn't validate its DBSCAN settings.

nuScenes numbers from before 2026-12-24 were measured without the car's lean
([ingest_measurements.md](ingest_measurements.md#what-nuscenes-odom-lacks)).

Paths under `data/artifacts/eval_runs/` name local, gitignored run
directories that no longer exist; the text records what their scripts and
tables showed.

## Fusion: per-frame overlap is small

Gated Step F clusters against lifted instances in the same frame, by shared
LiDAR points (chunks 0000 / 0005):

| Gated clusters | 1,211 / 2,728 |
|---|---|
| sharing any point with a lifted instance | 571 / 1,642 |
| best match: shared points p10 / p50 / p90 | 1 / 8 / 112 · 2 / 14.5 / 124 |
| matched at ≥ 20 shared and ≥ 0.3 of the smaller | 158 / 689 |
| matched at ≥ 5 shared and ≥ 0.3 | 205 / 1,118 |
| matched at ≥ 3 shared and ≥ 0.3 | 224 / 1,221 |

semantic_lifting's masklet-merge rule (≥ 20 points, ≥ 0.3) is counted over a
whole chunk; per frame it drops 40% of the matches ≥ 5 keeps on chunk 0005.
`fusion.min_shared_points: 5`.

## Lifted boxes: far and sparse

A lifted instance has a median of 4–8 points in a frame (p90 88–98); 35–46%
have ≥ 10, 48–65% ≥ 5. `lifted.min_points: 5`.

Instances with ≥ 5 points sit a median 51 m / 34 m from the reference LiDAR
(chunks 0000 / 0005, every 4th frame). The share of an instance's points in
its largest group, by `cluster_radius_m`:

| Radius | Median share kept | Keeping ≥ 90% | ≥ 90%, beyond 20 m |
|---|---|---|---|
| 0.5 m | 0.50 / 0.60 | 0.30 / 0.21 | 0.01 / 0.11 |
| 0.75 m | 0.60 / 0.71 | 0.39 / 0.32 | 0.08 / 0.21 |
| 1.0 m | 0.80 / 0.80 | 0.44 / 0.39 | 0.13 / 0.29 |
| 1.5 m | 0.96 / 0.86 | 0.59 / 0.46 | 0.36 / 0.36 |
| 2.0 m | 1.00 / 0.88 | 0.68 / 0.48 | 0.51 / 0.39 |
| 3.0 m | 1.00 / 0.91 | 0.72 / 0.51 | 0.57 / 0.43 |

Below 1.5 m the group splits real cars along VLP-16 rings (~0.7 m apart at
20 m); past 2 m the gain flattens, so what is left out is mostly bleed.
`lifted.cluster_radius_m: 2.0`.

## First run

| Chunk | Frames | lidar_mos | classed | lifted | fused | pairs | pairs / lidar_mos |
|---|---|---|---|---|---|---|---|
| 0000 | 629 | 1,211 | 0.17 | 8,023 | 9,097 | 137 | 0.11 |
| 0001 | 666 | 2,688 | 0.40 | 7,386 | 9,036 | 1,038 | 0.39 |
| 0002 | 666 | 1,678 | 0.26 | 2,135 | 3,324 | 489 | 0.29 |
| 0003 | 670 | 1,415 | 0.38 | 3,235 | 4,094 | 556 | 0.39 |
| 0004 | 674 | 2,144 | 0.36 | 7,011 | 8,206 | 949 | 0.44 |
| 0005 | 674 | 2,728 | 0.37 | 9,479 | 11,237 | 970 | 0.36 |
| 0006 | 675 | 2,791 | 0.57 | 6,545 | 7,776 | 1,560 | 0.56 |
| 0007 | 658 | 2,151 | 0.55 | 5,780 | 6,735 | 1,196 | 0.56 |
| 0008 | 657 | 2,397 | 0.37 | 10,033 | 11,605 | 825 | 0.34 |
| 0009 | 674 | 3,655 | 0.38 | 18,933 | 21,204 | 1,384 | 0.38 |
| 0010 | 567 | 1,972 | 0.47 | 6,503 | 7,516 | 959 | 0.49 |

"Frames" counts frames with at least one proposal; "classed" is the share of
lidar_mos boxes a lifted vote gave a class.

Bag totals: 24,830 lidar_mos, 85,063 lifted, 99,830 fused (10,063 pairs).

| Rows | n | l / w / h median (m) |
|---|---|---|
| lidar_mos with a class | 10,014 | 3.80 / 1.61 / 1.55 |
| lidar_mos without | 14,816 | 3.32 / 1.34 / 1.46 |
| lifted car | 75,116 | 2.26 / 0.83 / 1.42 (p90 4.57 / 1.89 / 3.28; 15 points) |
| lifted pedestrian | 5,494 | 1.12 / 0.24 / 1.29 (8 points) |
| lifted truck | 2,669 | 2.55 / 0.74 / 1.57 |
| lifted bus | 1,480 | 6.54 / 1.30 / 4.33 |
| fused pairs | 10,063 | 3.96 / 1.68 / 1.59 |

- Pairs are car-sized; lifted-only car boxes are not: a box around the
  visible points of a far car (a median of 15) covers one side. Completing the
  shape is what SLF is for.
- Class-less lidar_mos boxes are car-sized too (3% under 0.8 m tall): Step F
  movers no camera masklet covers, kept by design.
- Lifted car boxes up to 3.28 m tall (p90) exceed any car; probably bleed
  within 2 m of the car (a pole, a wall) that the largest group kept. Not yet
  checked frame by frame.

Runtime: 8–21 s per chunk, 2 min for the bag. Viewers on chunk 0005: the 3D
page is 36 MB (every 5th frame), top-down PNGs 2.4 MB (68 frames), camera
overlays 125 MB (every 10th image of 8 cameras).

## Occlusion

Lifted boxes in cluttered scenes, every 5th frame of all 11 chunks (17,043
lifted boxes). Occlusion of a box is measured from `lidar_cc`: the share of
its angular footprint (0.4° × 1° bins with a return) whose nearest return is
more than 0.5 m in front of the box.

**Overlapping boxes are mostly a hidden object boxed on its occluder.** Of
2,406 pairs of fused boxes that overlap in a frame (3D IoU > 0.05 or centres
< 1.5 m), 1,544 (64%) are two lifted instances of one class from the same
camera. On five rendered at < 15 m, each was a car behind another car (two
masks in the image), with the hidden car's box on the front car. Over 873 such
pairs under 30 m, perception_2d's depth map puts the smaller instance's mask a
median 2.1 m behind the other's (p75 15.9 m); its LiDAR points sit at the
other's depth (median 0.0 m, p25–p75 −0.3–0.6 m). The hidden car has a median
of 7–9 points: the occluder blocks the roof LiDAR, and the occluder's edge
returns that project into the hidden car's mask pass the visibility test,
being the nearest surface there. The occlusion metric reads such boxes as
unoccluded (median 0 over all car boxes): they sit on the occluder.

**Sparsity.** On car boxes both sources agree on (fused pairs), the LiDAR
returns inside the box and the share semantic_lifting labelled:

| Range | Pairs | Returns (lidar_cc / lidar_ne) | Labelled share |
|---|---|---|---|
| 0–15 m | 594 | 226 / 3 | 0.68 |
| 15–30 m | 958 | 97 / 2 | 0.43 |
| 30–50 m | 450 | 35 / 0 | 0.33 |

The VLP-16 corner adds almost nothing (this bag has no `lidar_nw`).
Unoccluded lifted car boxes have a median of 119 points under 15 m and 9–13
beyond.

**Rejecting points far nearer than their own mask (not shipped).** Point
camera depth ÷ the median depth-map value over its mask: clean instances
(lifted half of a fused pair, nothing overlapping) p5/p50/p95 0.60 / 0.90 /
1.25; the hidden instances above 0.23 / 0.55 / 0.99. Share of instances whose
median point falls below 0.5 × mask depth, i.e. that such a test would empty:

| Mask depth | Clean | Hidden |
|---|---|---|
| 10–20 m | 0.00 (316) | 0.26 (27) |
| 20–30 m | 0.00 (261) | 0.28 (135) |
| 30–50 m | 0.12 (155) | 0.41 (254) |
| > 50 m | 0.62 (85) | 0.70 (144) |

The depth map's error past ~30 m (it overestimates far masks) makes the test
unsafe there, and under 30 m it removes about a quarter of the hidden boxes.
"Hidden" is itself judged with the depth map, so part of it is depth-map error.

## Against ground truth (nuScenes scene-0061)

`scripts/eval_proposals.py`, `proposal_generation.yaml`, 37 annotated
instants, matched class-agnostically within 2 m (nuScenes-style, by score);
annotations with no non-ground point in the sweep are ignored. 1,087 annotated
boxes in the taxonomy: 740 pedestrian, 160 car, 113 truck, 36 motorcycle,
32 bicycle, 6 bus. Errors are medians on matched boxes, prediction − ground
truth.

| Source | Recall | Precision | IoU | Centre (m) | Δl | Δw | Δh | Δz |
|---|---|---|---|---|---|---|---|---|
| lidar_mos | 0.02 | 0.89 | 0.31 | 0.20 | −0.39 | −0.28 | −0.16 | −0.04 |
| lifted | 0.33 | 0.70 | 0.12 | 0.29 | −0.53 | −0.52 | −0.30 | −0.29 |
| fused | 0.33 | 0.70 | 0.12 | 0.28 | −0.52 | −0.51 | −0.30 | −0.29 |

| fused, by range | 0–15 | 15–30 | 30–50 | 50+ |
|---|---|---|---|---|
| recall | 0.72 | 0.36 | 0.08 | 0.01 |
| precision | 0.81 | 0.73 | 0.31 | 0.25 |

| fused, by class | car | pedestrian | truck | motorcycle | bicycle | bus |
|---|---|---|---|---|---|---|
| recall | 0.53 | 0.25 | 0.55 | 0.39 | 0.19 | 0 |
| IoU | 0.19 | 0.07 | 0.37 | 0.09 | 0.15 | – |
| Δl / Δw (m) | −0.64 / −0.38 | −0.38 / −0.53 | −0.76 / −0.57 | −1.09 / −0.54 | −0.13 / +0.24 | – |

- Boxes are too small and too low wherever they match: cars 0.6 m short and
  0.4 m narrow; pedestrian boxes are slivers of the visible side (0.5 m
  narrower than the annotation), hence IoU 0.07 at a 0.19 m centre error.
- Recall falls off a cliff past 30 m, and so does precision.
- lidar_mos boxes are precise (0.89) but rare: one per frame, 14 tracks.
- 0.89 of lidar_mos rows pair with a lifted box here (WATO: 0.11–0.56).

Recall at 0.5 / 1 / 2 / 4 m: fused 0.21 / 0.29 / 0.33 / 0.36.

## Track shapes (WATO, no ground truth)

`scripts/eval_proposals.py` without ground truth, all 11 chunks: the gated
lidar_mos rows form 1,050 Step F tracks (track_hint_id). By their median box,
209 are wall-shaped (length > 4 × width, LISO's limit) and 179 small
(footprint < 0.35 m²); 537 have a camera class on some frame, 32 a pedestrian.

## Shape gates, height cap, nested boxes

Each fix on and off. nuScenes scene-0061 is scored against ground truth
(within 2 m); WATO (all 11 chunks) has no ground truth, so its numbers are
counts.

| nuScenes scene-0061 | lidar_mos hits (prec.) | lifted recall / prec. | pedestrian recall |
|---|---|---|---|
| all off | 28 (0.89) | 0.33 / 0.70 | 0.25 |
| track shape gates | 27 (0.89) | 0.33 / 0.70 | 0.25 |
| pedestrian radius 0.5 / 0.7 / 1.0 / 1.5 m | 28 | 0.30 / 0.32 / 0.32 / 0.33 | 0.21 / 0.24 / 0.25 / 0.26 |
| car height cap 3 m | 28 | 0.33 / 0.70 | 0.25 |
| nested ≥ 0.3 / 0.5 / 0.7 | 28 | 0.32 / 0.71 (all three) | 0.25 |

The scene has 2 wall-shaped Step F tracks and no tall car boxes, so the gates
and the cap change nothing there; a smaller pedestrian radius only loses
pedestrians (their boxes are thin from few points, not bleed), so no class gets
one.

| WATO | off | on |
|---|---|---|
| lidar_mos tracks | 1,050 | 765 |
| wall-shaped / small tracks | 209 / 179 | 6 / 40 |
| tracks with a camera class / pedestrian | 538 / 32 | 496 / 30 |
| lifted rows | 85,063 | 76,826 |
| fused pairs | 10,055 | 9,891 |
| car box height p50 / p90 / p99 (chunk 0005) | 1.42 / 2.99 / 4.98 m | 1.40 / 2.58 / 3.82 m |

On chunk 0005, 2 of the 46 lidar_mos tracks the gates drop had a camera class
on any frame, both thin strips (1.55 × 0.23 m, 1.10 × 0.22 m): no side-on car
among them. The 846 lifted rows dropped there are all cars, a median 8 points
at 47 m, inside a car box with more points. Whether they were hidden cars or
real far ones needs the WATO labels.

## Fragments

A second track on an object, at the same time, was 43% of scene-1100's
false-positive track frames (`docs/tracking_measurements.md`, "Duplicate
tracks"). The ones beside a car parked behind the ego are each a separate
low-score SAM2 masklet (0.33-0.39, about 2,000 px) beside the car's 118,000-px
mask, zero pixel overlap, labelled car or pedestrian. Each claims 6-8 of the
car's edge returns, which box as a 0.2 × 0.1 × 1.5 m column beside the car for
100-245 frames. The filter: drop a lifted box with ≥ `fragment_min_fraction` of
its points within `fragment_radius_m` of the points of a box with ≥
`fragment_min_ratio` × as many, any class.

| fused, within 2 m | scene-0061 hits / false pos. | scene-1100 hits / false pos. |
|---|---|---|
| off | 352 / 145 | 372 / 143 |
| fraction 0.5, ratio 2, 0.3 m | 349 / 141 | 372 / 88 |
| fraction 0.8, ratio 2, 0.3 m | 351 / 142 | 372 / 89 |
| fraction 0.95, ratio 2, 0.3 m | 352 / 143 | 372 / 107 |
| **fraction 0.8, ratio 5, 0.3 m** | **352 / 144** | **372 / 89** |
| fraction 0.8, ratio 2, 0.5 m | 349 / 141 | 372 / 89 |

Ratio 5 keeps every hit on both scenes and removes 54 of scene-1100's 143
false positives (precision 0.72 → 0.81). Downstream on scene-1100: track
frames' precision 0.73 → 0.81 (0.81 → 0.97 under 15 m), duplicate false
positives 59 → 8. On WATO it changes almost nothing: 2,669 tracks instead of
2,672.

## Camera-overlay alignment (WATO July 7 bag, 2026-11-03)

Boxes drawn on WATO camera images looked displaced from their objects. Three
separate causes, measured on chunks 0000, 0004 and 0009:

- **The viewer mixed times (fixed).** An image is paired with several sweeps,
  and on WATO those can belong to two frame_sync frames (the centre sweep
  nearest an image and a corner sweep nearest it). The viewer drew every
  paired frame's proposals, so a moving object appeared twice: on 6,542 of
  15,939 images (41%), projected centres of the same track median 5.4 px
  apart (p90 21.8, p99 89.1). It now draws the one nearest frame (an earlier
  one wins a tie; an empty nearest frame stays empty).
- **Lifted boxes are boxes around what was seen.** A lifted proposal boxes
  its instance's largest connected group of returns; a side, a roof strip or
  an edge becomes the whole box. Over 3,761 lifted-car views with a mask
  (projected box rectangle vs mask rectangle):

  | Returns in box | Views | Median l × w × h (m) | Median IoU | Centre offset > 0.5 |
  |---|---:|---|---:|---:|
  | 5–19 | 1,798 | 1.54 × 0.38 × 1.16 | 0.248 | 39.3% |
  | 20–49 | 739 | 3.49 × 1.13 × 1.57 | 0.426 | – |
  | 50+ | 1,224 | 3.70 × 1.55 × 1.50 | 0.622 | 8.4% |

  (Offset: projected centre minus mask centroid over the mask's width and
  height.) A cuboid may rightly reach past a foreground mask (hidden body,
  perspective), so these are proxies, not wrong-box counts.
- **Visibility isn't ownership.** Lifting's depth tests reject returns
  behind a nearer surface; a foreground return on a background car's mask
  edge *is* the nearest surface and passes. Of 1,024 masks at 5–20 m, 10.7%
  have a box centre nearer than 0.65 × the mask's depth. Object motion
  between sweep and image is a minor term here: shifting each box by its
  track velocity × the time gap moved median IoU 0.620 → 0.623 (0.614 →
  0.614 above 2 m/s).

**Chunk 0005, PANO_NN image 50** (the reported screenshot, one proposal
time). Rebuilt from stored labels, the proposals reproduce exactly. The near
SUV (287 returns) and red car (173) have tops 47–50 px below their visible
roofs and bottoms 76–85 px below their masks: their returns cover the lower
and rear body, and grounding then lowers each bottom to the ground grid
(raw z extent 1.10 → 1.65 m and 0.81 → 1.40 m). The grid is not too low:
current-sweep road planes under both cars agree with it within 2.1 cm.
A larger cluster radius doesn't help: the red car keeps the same 173 returns
from 1 to 4 m, and the SUV at 2.5 m gains 7 returns but widens 1.68 → 2.75 m
(16.2 m long at 4 m). The thin "car" beside the signpost is a 0.63 × 0.17 m
group of 42 returns, grounded to 2.25 m tall. With NN's independently
estimated rotation, lifting gives that mask the moving SUV's returns instead:
this frame's root cause is the camera's orientation, and the partial shapes
remain after it.

What would fix the rest: track-consistent shape completion from the observed
near surface, and ownership checks for weak lifted instances, measured on
labelled WATO frames. Class dimensions or a far-range depth threshold
without that would swap one bias for another.

## LiDAR verification of lifted boxes (nuScenes, 2026-11-17)

Both GT scenes rerun from lidar_preprocessing on current code
(`remove_close_m: 1.0`), then proposal_generation with
`lifted.verification` on; `eval_proposals.py`'s `lifted_verified` split
scores only the lifted rows it verified. Class-agnostic, 2 m:

| Scene | Lifted: P / R | Verified lifted only: P / R |
|---|---|---|
| 0061 | 0.71 / 0.34 | 0.83 / 0.24 |
| 1100 | 0.81 / 0.62 | 0.84 / 0.39 |

Of all (frame, instance) hypotheses with seeds, emitted or not, 3,907 of
16,089 verify on 0061. As a per-frame filter it would cost a third of the
true lifted boxes, hence its use only as track evidence
(`docs/tracking_measurements.md`, "Confirmation"). Verification does not
change geometry: the lifted rows are otherwise identical to the run without
it. Design and sources: `docs/research/lidar_verified_lifting.md`.

On WATO (`sensors_2026_07_07_23_01_24_2`, 11 chunks), 69,621 of 204,103
hypotheses verify (0.34). On 958 sampled lifted rows the pipeline's `lidar_verified`
matches an independent recomputation from the mask PNGs (float pixels, mask
bounding boxes, returns within 2.5 m of the sensor left out) on 954. The four
others sit on the 0.8 containment line and differ only in a few returns
within half a pixel of a rectangle edge: lifting tests a return at its nearest
pixel, as it samples masks, so that every candidate lies in its frustum. The
near-sensor returns change no verdict. Building one DBSCAN bank per frame
raised proposal_generation from 3.4 min to 69 min for the bag (about 6 min a
chunk, 0.42–0.66 s a frame of ~13k returns, verification itself ~0); semantic_lifting's time is unchanged (31 min), and its frustum adds
about 1.5 pairs per candidate pair.

Since 2026-11-19 DBSCAN is the connected components of its core graph in
place of per-point expansion: on 7 sampled chunk-0003 frames, all six scales'
labels are identical and a frame's bank takes 0.13–0.5 s against 0.43–0.73 s;
chunk 0005 reruns in 3.5 min with `proposals.parquet` identical to the
69-minute run's (29,627 rows). Chunks also run in parallel (`--workers`), so
the bag takes about one chunk's time. Sharing one neighbour search at the
largest radius across the six scales was 4–10× faster on most frames but
1.4 s on a dense one, and is not used.

### Clustering without the pair list (2027-01-01)

On a pooled VLS-128 cloud clustering was nine tenths of a frame's proposals: a
point has several hundred neighbours within the largest radius, and every pair
was stored and walked once per radius. The kernel now looks only at pairs that
decide a label (`_dbscan_kernel`). On 21 pooled clouds of three recordings every
label at every radius is the same number as before. Processor time on one core:

| cloud | returns | before | now |
|---|---:|---:|---:|
| VLP-32C, 6 frames | 79–122k | 0.7–1.3 s | 0.2–0.4 s |
| HDL-32E pooled the same way, 6 frames | 44–78k | 0.2–0.8 s | 0.1–0.2 s |
| VLS-128, 2 frames | 444k, 584k | 9.4 s, 8.7 s | 1.1 s, 1.4 s |
| VLS-128, 7 frames | 705–969k | pair list 1.2–2.4 GB | 1.5–2.7 s |

The seven largest don't fit the old kernel into the 2 GB the comparison had;
there the same labelling ran with each pair looked at twice instead of stored.
A whole VLS-128 frame of proposals takes 2–5 s of one core, 10.7 s before on the
one frame measured both ways (2.1 s now), and the process peaks at 1.1 GB.

`largest_group` listed the pairs too, within 2 m: 4 GB for a truck of 38,501
returns beside the VLS-128. It now grows each group from its lowest row, with
nearest-point searches. The groups are the clustering kernel's (`min_samples` 1)
on all 1,260 outlines of 31 November frames, and the pair list's on 632 of them
of up to 5,000 returns. It takes 0.02 s of a frame, 0.2 s with that truck in it.

## Boxing the verified segment (`verified_clusters`, nuScenes, 2026-11-17)

`lifted.support_method: verified_clusters` (opt-in): a verified instance's
support becomes the scan cluster that verified it (SAL replacement); any
other instance keeps `largest_group`. Against `largest_group`, all with
verification and tracking's confirmation on. The first run named the
coarsest passing scale, not SAL's best IoU over all scales; the second
follows SAL. Which instances verify is the same under both: the defaults
rerun after the fix reproduces gate A's reports exactly.

| Scene | Support | Frame P / R | Tracks true / false | Tracks per object | IDSW | Moving vehicles: IoU / yaw | Parked vehicles: IoU / centre / yaw |
|---|---|---|---|---|---|---|---|
| 0061 | largest_group | 0.80 / 0.33 | 48 / 16 | 1.42 | 20 | 0.38 / 3.4° | 0.31 / 0.47 m / 4.2° |
| 0061 | verified_clusters, coarsest scale | 0.80 / 0.33 | 47 / 17 | 1.33 | 15 | 0.46 / 2.3° | 0.34 / 0.17 m / 2.2° |
| 0061 | verified_clusters | 0.80 / 0.34 | 49 / 16 | 1.35 | 15 | 0.43 / 3.2° | 0.34 / 0.17 m / 2.2° |
| 1100 | largest_group | 0.84 / 0.61 | 29 / 6 | 1.48 | 7 | 0.32 / 3.7° | 0.27 / 1.37 m / 3.0° |
| 1100 | verified_clusters, coarsest scale | 0.84 / 0.59 | 29 / 6 | 1.60 | 16 | 0.31 / 3.0° | 0.44 / 0.37 m / 6.0° |
| 1100 | verified_clusters | 0.84 / 0.61 | 29 / 7 | 1.56 | 10 | 0.23 / 3.4° | 0.28 / 1.31 m / 5.6° |

Refined labels, medians over matched GT vehicles (`eval_refined`
`by_gt_motion`). The all-class refined yaw error is not a box-quality
measure here: it is mostly pedestrians, whose median is 40–56° in every
run.

- **Coarsest scale (first run).** 1100 lost one car's recall (22 instants
  of GT 51753, boxed by a coarse cluster classed as a bus); 0061 lost 12
  truck instants, including two trucks side by side boxed as one 5.7 m
  wide.
- **Point level** (`verified_cluster_points.py`): on verified lifted
  vehicles matched to GT, the object being the non-ground returns in its GT
  box grown by 0.25 m, the verifying cluster holds more of the object than
  `largest_group` at the same precision (0.97–1.00 for both). Recall goes
  from 0.96 to 1.00 on 0061, and from 0.89 to 0.98 under 20 m on 1100; what
  the cluster drops lies on the object.
- **Where it loses: sparse objects.** 1100's moving-vehicle drop is one car
  (GT 51753, 34 of 97 paired instants, `gate_b2_iou.py`; every other
  moving car is flat or better). It is about 22 m away at night with 16–21
  returns, which DBSCAN splits at every scale; the verifying cluster holds
  57–69 % of them, so its boxes are 1.5 × 0.3 m slivers and its refined
  yaw error goes from 15° to 75°. It also makes 2 of 1100's 3 extra ID
  switches (a second track takes it for 2 instants). At 20–40 m on 1100 the
  cluster's recall is 0.79 against 0.97. On 0061 the same happens to a
  moving truck at 34–43 m (GT 42496, 6–15 returns, 50–71 % in the
  cluster): 2 instants lost, its box 2.3 m off.
- **Two losses on 0061 are not the support.** Truck 59674's lost instants
  are the eval's greedy match giving its box (1.58 m away) to an
  ignore-class pushable_pullable 1.28 m away. Truck 19319's IoU (0.41 →
  0.13) is box height: its track is judged moving, so label_refinement puts
  each frame's box bottom on the chunk's ground grid under the box centre,
  and that grid has single 0.25 m cells at +1.8 to +4.2 m among ground at
  −0.2 m (Patchwork++ ground on the truck's returns, empty cells filled from
  them). Both runs hit those cells (A from sweep 350, B2 from 310); the
  verified cluster's recall on this truck is 1.00 against 0.97. Step C has
  since been fixed (`docs/lidar_preprocessing_measurements.md`, "Ground
  grid"); these runs predate it.

Better boxes and fewer ID switches on 0061; on 1100 equal but for one
sparse car, which loses. `largest_group` stays the default.

## Size gate (OpenBox's too-large gate, 2026-11-25)

**Why.** On the 2026-11-24 VLS-128 drive, a camera mask's support bled onto the wall or car row behind it. `largest_group` chained those returns at 2 m into 10–40 m "car" / "truck" / "bus" lifted boxes; 6,364 of 71,147 lifted rows exceeded the gate below. Nothing bounded a box's size, so they went through:
- They entered tracks.
- They read as parked, because the motion test allows a drift up to the largest side of any box in the track.
- They set label_refinement's parked pool and size percentile.

**Which method.**
- **CPD (CVPR 2024, `hailanyi/CPD` 5bbf0d0)** was checked first and not used:
  - Its CSS size term compares l, w, h *divided by their sum* to a class template (`KL_entropy_score`). It is scale-invariant: a 37 × 18 × 10 m "truck" scores like a car.
  - Its absolute limits (`get_box_cls` → `drop_cls`, `Dis_Large` past 3 m tall, 3 m wide or 12 m long) cover Waymo's Vehicle / Pedestrian / Cyclist only. They would drop the nuScenes buses here (12.1 × 3.5 × 4.5 m) and every truck over 3 m tall.
- **OpenBox (NeurIPS 2025, `oliver0922/OpenBox` 987df20)** is the gate shipped. It lifts SAM masks onto LiDAR as this pipeline does. It drops an instance's box in a frame when any dimension of its fit exceeds `too_big_ratio` 1.5 × the class's mean size (`boxgen/openbox_boxgen/single_frame.py`, `deformable.py`).
  - Its means are the nuScenes means CenterPoint's anchors and SLF's prior use (`wato_common.geometry.objects.CLASS_MEAN_SIZE_M`).
  - Here (`ClassSizeGate`) it applies, before the box is lowered to the ground, to every box fit to points under a camera class: lifted (before it owns points), camera-classed Step F boxes, and lidar_mos + lifted pairs (a failing pair is not paired). It does not apply to detector boxes.

**Against ground truth**, the nuScenes scenes, same upstream artifacts, `largest_group` (`data/artifacts/eval_runs/2026-11-25_size_gate/`). "gate" is proposal_generation's gate with label_refinement's left off, as shipped.

| | 0061 base | 0061 gate | 1100 base | 1100 gate |
|---|---:|---:|---:|---:|
| lifted recall / precision @2 m | 0.337 / 0.705 | 0.305 / 0.690 | 0.621 / 0.810 | 0.562 / 0.848 |
| lifted false positives bkg / loc / dupe | 98 / 46 / 9 | 95 / 46 / 8 | 31 / 49 / 10 | 6 / 47 / 9 |
| fused pedestrian recall | 0.258 | 0.222 | 0.636 | 0.543 |
| tracks true / false | 48 / 17 | 42 / 21 | 29 / 6 | 29 / 5 |
| HOTA / MOTA | 0.381 / 0.219 | 0.351 / 0.189 | 0.651 / 0.478 | 0.611 / 0.452 |
| refined recall / precision | 0.355 / 0.823 | 0.333 / 0.817 | 0.616 / 0.852 | 0.559 / 0.880 |
| refined car recall / IoU | 0.662 / 0.383 | 0.631 / 0.528 | 0.704 / 0.373 | 0.704 / 0.363 |
| refined truck recall / IoU | 0.735 / 0.464 | 0.743 / 0.481 | – | – |
| refined pedestrian recall / IoU | 0.235 / 0.294 | 0.212 / 0.302 | 0.630 / 0.221 | 0.537 / 0.248 |
| refined tracks oversized (longest) | 17 / 73 (9.7 m) | 10 / 74 (10.1 m) | 5 / 37 (6.5 m) | 0 / 36 (6.5 m) |

**The recall it costs is mostly pedestrians, and those boxes were wrong.** The gated pedestrian lifts that hit a GT centre within 2 m (35 on 0061, 36 on 1100) are 1.45–2.4 m long (median), 0.25–0.4 m wide and 11–17 points. That is a person plus a streak of bleed; GT pedestrians are at most 1.08 m long (p99). OpenBox removes such streaks before it gates a person: largest HDBSCAN cluster, then statistical outlier removal (`deformable.py`). `largest_group`'s 2 m chain does not, so the gate cost more pedestrian recall here than in OpenBox, until that cleanup was ported (below).

The gate bounds proposals, not refined tracks. Of the 10 oversized refined tracks left on 0061:
- 5 are pedestrians that label_refinement's SLF fit grew, to 2.0–2.9 m long or 2.5–4.1 m tall.
- 3 are trucks: two parked aggregates 4.8 and 6.7 m tall, and an SLF fit 5.4 m tall.
- 1 is an 8.2 m parked car aggregate and 1 is a bicycle.

**On by default** (`size_gate.max_ratio: 1.5`, every profile): the rule is the published one and dataset-agnostic, and it removes wrong-shaped boxes, at the recall above.

### Deformable boxes (OpenBox, 2026-11-26)

**What.** OpenBox boxes a person or bicycle per frame (`DeformableBoxGen.process_instance` / `gen_bbox`, `configs/waymo.yaml` `deformable`):
1. The largest HDBSCAN cluster of its points, when there are at least 10 (`min_cluster_size` 3, `min_samples` 1, `cluster_selection_epsilon` 0.5).
2. open3d's statistical outlier removal, with half the points as neighbours and 2 σ.
3. The too-large gate on the box fit to what is left.
4. The kept box extended to at least the class's mean size (`np.maximum(box.s, stat_size)`), then its bottom snapped to the local ground at the class's mean height (`refine_z_deform`).

`lifted.deformable` (`deformable.py`) does the same, but for the height: the mean is the least, and the box reaches its own top ("Riders", below).
- Steps 1–2 apply to a lifted pedestrian's or bicycle's support, after the height cap and before ownership, the box fit and the gate.
- Step 4 applies to every box fit under those classes, the size gate's scope: lifted boxes, camera-classed Step F boxes, and lidar_mos + lifted pairs. The means are the gate's (`size_gate.class_size_m`), as OpenBox's one `statistical_box_size` feeds both; the ground is Step C's grid under the box centre. With no grid, the bottom stays and only the height grows to the mean.
- It calls the `hdbscan` package OpenBox calls. scikit-learn's HDBSCAN raised in its `cluster_selection_epsilon` search on 241 of 390 test clouds under the locked numpy 2.5; where it ran, it partitioned identically at `min_samples` + 1.
- open3d is ported to scipy. It kept the same points as open3d 0.19 on all 400 test clouds.

**Against ground truth.** Same artifacts as the table above; "gate" is that table's gate column; "1–3" is steps 1–3 alone (`extend_to_class_mean: false`); "1–4" is as shipped.

| | 0061 gate | 0061 1–3 | 0061 1–4 | 1100 gate | 1100 1–3 | 1100 1–4 |
|---|---:|---:|---:|---:|---:|---:|
| lifted recall / precision @2 m | 0.305 / 0.690 | 0.316 / 0.696 | 0.313 / 0.695 | 0.562 / 0.848 | 0.605 / 0.854 | 0.600 / 0.855 |
| fused pedestrian recall | 0.222 | 0.238 | 0.232 | 0.543 | 0.606 | 0.597 |
| lifted pedestrian median IoU | 0.058 | 0.042 | 0.361 | 0.123 | 0.058 | 0.382 |
| lifted pedestrian dl / dw / dh (m) | −0.43 / −0.55 / −0.23 | −0.49 / −0.58 / −0.38 | −0.11 / −0.08 / +0.01 | −0.19 / −0.38 / −0.17 | −0.34 / −0.46 / −0.36 | +0.11 / +0.09 / +0.05 |
| tracks true / false | 42 / 21 | 45 / 19 | 43 / 20 | 29 / 5 | 32 / 4 | 28 / 5 |
| HOTA | 0.351 | 0.360 | 0.366 | 0.611 | 0.640 | 0.643 |
| refined recall / precision | 0.333 / 0.817 | 0.334 / 0.823 | 0.343 / 0.827 | 0.559 / 0.880 | 0.601 / 0.885 | 0.598 / 0.883 |
| refined pedestrian recall / IoU | 0.212 / 0.302 | 0.212 / 0.322 | 0.227 / 0.318 | 0.537 / 0.248 | 0.600 / 0.262 | 0.594 / 0.283 |
| refined tracks oversized | 10 / 74 | 11 / 76 | 8 / 73 | 0 / 36 | 1 / 38 | 1 / 34 |

**The cleanup wins back part of the recall the gate cost.** On 1100 it recovers most of it: fused pedestrian recall is 0.606 against 0.636 without the gate and 0.543 with it. Precision rises with it, and no car or truck number moves.

**The extension makes the per-frame boxes person-sized.** The cleanup alone trims a person's extremes along with the bleed, so its boxes are short and thin: median lifted IoU 0.042 and 0.058. Extended, they are 0.361 and 0.382, and every size error is within 0.11 m. It costs 24 and 41 lifted pedestrian rows (of ~1.8k and ~2.4k): an extended box overlaps a neighbour's more, so the nested-box filter drops more people in a crowd. OpenBox's own NMS suppresses any BEV overlap between them. HOTA rises on both scenes.

**The oversized refined tracks the cleanup alone added are not its misses.**
- 0061: a parked truck aggregate 10.9 × 3.7 × 3.6 m, where the ground truth has a 10.2 × 2.9 × 3.6 m truck. Without the cleanup, SLF had fit it at 10.1 × 2.1 m.
- 1100: a parked pedestrian that SLF fit 4.8 m tall. Its boxes sit where they were without the cleanup (centre shift p50 0.05 m) but are shorter (height p50 1.32 against 1.57 m). SLF already grew pedestrians to 4.1 m without the cleanup (above).

**On by default** (`lifted.deformable`, every profile): `classes: []` turns steps 1–4 off, `extend_to_class_mean: false` step 4.

### On the 2026-11-24 VLS-128 drive (no ground truth)

Split `_2` (`pano_lidar_cc_20261124_124947_2_mapanything`), `--profile wato_vls128`, the same upstream artifacts for "gate" and "deformable" (`nov24_compare.py` in the eval directory above). "before" is the 2026-11-25 run: the VLP-32C's Patchwork++ values and no gate. "gate" adds the VLS-128 Patchwork++ profile and the size gate. "deformable" adds steps 1–4, as shipped. Oversized means a side over 1.5 × the class mean: the gate's test, on camera-classed boxes.

| | before | gate | deformable |
|---|---:|---:|---:|
| lifted pedestrian rows (median length) | 10,140 (0.59 m) | 7,623 (0.54 m) | 9,489 (0.73 m) |
| lifted oversized / rows | 6,364 / 71,147 | 1,821 / 66,630 | 1,461 / 68,551 |
| lifted longest | 41.3 m | 13.3 m | 13.3 m |
| pedestrian tracks kept / their frames / median frames | 98 / 7,500 / 37 | 85 / 6,055 / 36 | 82 / 7,303 / 59 |
| refined tracks oversized | 91 | 55 | 48 |
| refined longest | 41.4 m | 12.5 m | 12.3 m |

- **The gate removes the giant boxes.** The 37.7 × 18.5 × 10.4 m and 35.7 × 6.7 × 13.1 m parked trucks and the 41.4 m car reported on this drive have no box within 3 m of their centres any more.
- **The deformable boxes win back the pedestrian frames.** The gate cost the pedestrians 19 % of their kept frames; with steps 1–4 they have 97 % of them again, in fewer and longer tracks.

**What is still oversized** (48 refined tracks) comes after this stage:
- **28 parked aggregates** (22 cars, 5 trucks, 1 bus; the largest 11.1 m long): every frame's box passes the gate, but label_refinement's pool of a parked track's points chains in its neighbours. Its own size gate (`size_gate`) is off by default (that section, above).
- **10 moving car and truck tracks** sized by percentile or SLF.
- **10 pedestrian tracks** that SLF grew, or that a cross-class track mixed. In 0006-66, a pedestrian beside a parked truck, the truck's lifted box held the pedestrian's track for 61 frames before the pedestrian's own boxes did. The track votes pedestrian, and its percentile size is 5.2 × 2.5 × 2.6 m. In the gate run the same mix had voted truck and pooled to a 9.2 × 9.0 × 9.4 m aggregate. Tracking associates across classes (`src/tracking/README.md`, "Association").
- Class-less Step F tracks (out of the gate's scope, uncounted above) reach 21.6 m tall (0007-118, 9 frames).

### Riders (2026-12-23)

OpenBox's box is the class's mean height from the ground up. nuScenes'
mean bicycle (1.28 m) counts parked ones with nobody on them, so a rider's box
could end 0.4 m below the rider's own returns. The mean is now the least height, and the
box reaches its highest return.

This leans on the ground under the box ("Roofs on the grid",
`docs/lidar_preprocessing_measurements.md`): a grid cell nobody saw holds the
nearest seen cell's height. So where no ground was seen under the box, it keeps
the mean's height around its returns.

Boxes whose top is more than 2 cm below the returns they were fit to, and the
fused boxes against the labels, before → after (both fixes):

| | boxes | top below own returns | worst | bottom error | top error | 3D IoU |
|---|---:|---|---|---|---|---|
| synthetic cyclist, exact truth | 403 | | | 0.00 → 0.00 m | −0.42 → 0.00 m | |
| 0061 bicycle | 66 | 1.5 % → 0 | 0.20 → 0 m | 0.20 → 0.20 m | 0.31 → 0.31 m | 0.134 → 0.134 |
| 0061 pedestrian | 2,012 | 13.1 % → 0 | 4.05 → 0 m | 0.39 → 0.37 m | 0.40 → 0.36 m | 0.282 → 0.282 |
| 1100 pedestrian | 2,731 | 0.8 % → 0 | 3.65 → 0 m | 0.46 → 0.45 m | 0.42 → 0.40 m | 0.342 → 0.342 |

Synthetic errors are signed medians, nuScenes ones mean absolute (11, 231 and
225 labelled instants). The nuScenes riders are too few and too low to show the
gain; only the synthetic scene does. July 7's chunk `0005` has no bicycle
proposals.

What grew: 7 % of 0061's pedestrian boxes are now taller than the mean, the
tallest 2.83 m: whatever a mask holds above a person now counts as the person.

**Tried and dropped.** Always taking the grid's height gave pedestrians up to
7 m tall, on ground copied from 25 m away. Leaving the bottom at the lowest
return wherever no ground was seen under the box raised 0061's bicycles by
0.8 m (3D IoU 0.134 → 0.087): the copied height was right there, from beside
them.

## L-shape fit (2026-11-27)

`box_fit`: a car, truck or bus lifted or pair box is fit by Zhang et al.'s
L-shape closeness criterion (IV 2017) as Autoware's `shape_estimation`
implements it, not the minimum-area rectangle. A car seen from one corner
is two faces, an L, whose convex hull is a right triangle: the rectangle on
its legs and the one on its hypotenuse both have area a·b, so returns off
the faces (a mirror, bleed, range noise) pick between them. Density doesn't
help: on simulated L views of a 4.5 × 1.8 m car (200-2000 returns, 2 cm
noise) the minimum-area heading was 23° off at the median and over 20° off
on 75%, the closeness heading 0.3°. Zhang et al. measured 11.8° mean
absolute heading error for area minimisation on 145 vehicles, 2.5° for
closeness, 1.6° for variance.

**Which closeness.** The implementations differ: Autoware's (squared
distances, floored at 0.1² m², returns beyond 0.4² m² skipped, 1° steps),
MODEST's released code (linear, floored at 0.01 m, 0.1°), and the paper's
Algorithm 4 (one edge per axis, the nearer in L2). On the 2026-11-24
VLS-128 drive, every 8th frame's lifted vehicle supports, rebuilt as the
pipeline builds them, against that frame's BEVFusion box (score ≥ 0.5,
centre within 1 m; on the July 7 annotated chunk BEVFusion's vehicle
heading is 1.5° off at the median and 0 of 114 boxes over 20°), n = 2,031:

| criterion | median | p90 | > 20° |
|---|---:|---:|---:|
| minimum area (before) | 2.9° | 14.4° | 6.4% |
| MODEST, 1° / 0.1° | 2.8° / 2.6° | 11.6° / 10.9° | 4.9% / 4.6% |
| paper (one edge per axis) | 2.8° | 11.8° | 5.4% |
| variance | 3.0° | 8.3° | 3.0% |
| Autoware closeness (shipped) | 2.4° | 8.4° | 2.2% |

With ≥ 2 other vehicles within 5 m (n = 78): minimum area 9.0% over 20°,
Autoware 2.6%. The minimum-area boxes over 20° had 646 returns at the
median (all boxes: 782), and 2 of those 130 had more than 20% of their
support outside the detector's box: the criterion, not bleed.

**Against ground truth** (nuScenes; the same labelled instants with a lifted
vehicle box within 2 m in both runs, n = 152 each; heading mod 180°):

| | 0061 before | 0061 after | 1100 before | 1100 after |
|---|---:|---:|---:|---:|
| median | 7.6° | 1.2° | 8.7° | 2.6° |
| > 20° | 30.9% | 15.1% | 31.6% | 14.5% |
| > 60° | 7.9% | 11.8% | 12.5% | 13.2% |
| moving vehicles, > 20° | 61.5% | 26.9% | 39.5% | 16.7% |

Tracked boxes (`eval_refined.py`'s tracked rows): centre error 0.79 → 0.48 m
for cars and 0.54 → 0.26 m for trucks on 0061; car heading p90
43.1° → 9.4° on 1100.

**What is left: one-face views.** The rows over 60° have length and width
swapped. Of 0061's 18, 12 were over 60° under minimum area too; they have
12 returns at the median and a box as long as the car is wide. From one
face no criterion tells the length from the width; Autoware's vehicle
corrector decides it from the class's size range (not implemented).

Step F keeps the minimum-area rectangle: its clusters have no class, its
boxes feed the motion score, and changing them needs a lidar_preprocessing
rerun.

## What the mask shows (2026-12-22)

The question: LiDAR verification passes a strip of hedge under a parked car's
windows. It is a distinct segment and lies inside the car's mask, which is all
the rule asks. Can the camera and the detector say which returns are the car's?

Data: chunk 0005 of the July 7 bag (28 s, 43 labelled cars, labels seeded from
pipeline drafts), chunks 0004–0006 run on step-free poses, SLF off. The false
boxes were listed by eye before any rule was scored: 10 tracks on hedges and
trees (423 boxes), 2 on signs and poles (58), and 5 tracks on real cars the
labels lack (154), which a rule must not drop.

| | recall | IoU ≥ 0.5 | IoU ≥ 0.7 | heading backwards | unmatched boxes | hedge | sign | real, unlabelled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| before (segment inside the mask) | 89.1 | 74.0 | 40.2 | 2.2% | 1060 | 423 | 58 | 154 |
| mask covers the box | 89.1 | 74.6 | 40.0 | 2.2% | 929 | 346 | 58 | |
| rectangles match, or the detector's box holds the returns | 89.1 | 73.9 | 39.0 | 5.0% | 725 | 194 | 13 | 145 |
| the same, for existence only (**shipped**) | 89.0 | 73.9 | 40.2 | 2.2% | 728 | 194 | 13 | 145 |

- Covering is too weak: a box larger than its mask covers it.
- Used as "this frame's box is bad" the verdict costs accuracy. A real car's
  box on few returns often misses its mask's rectangle, and label_refinement
  then lost those frames (one car kept 116 of 175). So it only counts towards
  whether the track exists (`mask_agrees`, tracking's `confirming`).
- ID switches 16 → 12. No labelled car is lost. Against the build without gap
  filling or this rule: recall +2.6 points [+1.2, +4.4], IoU ≥ 0.5 +1.6
  [+0.5, +3.1], IoU ≥ 0.7 +0.3 [0.0, +0.7] (95% paired intervals).
- Some of these labels sit up to 0.3 m off the road. With each label's bottom
  moved to the road measured under it (65% have one, tops kept) the levels rise
  to 77.7 at 0.5 and 49.7 at 0.7, and the comparison is the same: +1.7
  [+0.6, +3.2] and +0.4 [0.0, +0.9]. Part of the rise in level is built in:
  label_refinement seats boxes on the same road.
- **Still there**: 4 of the 10 hedge tracks (194 boxes). The box on the hedge is
  as big in the image as the visible part of the car behind it, and the
  detector has no box for the car. One camera view can't tell those apart.
- On nuScenes scene 0061 unmatched boxes fall from 112 to 41 and ID switches
  from 30 to 25, but recall falls from 73.5 to 70.6 (IoU ≥ 0.5 stays 44.8).
  Scene 1100 does not change.

Tried and dropped:

- Do a parked box's returns stay in the mask as the car drives past
  (parallax)? The tracks are too short to separate hedge from car.
- The same evidence as a witness in a model of whether a track exists
  (`docs/tracking_measurements.md`, "False vehicles"): 17 hedge boxes
  left, but recall −2.5 points [−5.7, −0.3], two real labelled cars gone.

## Two halves of a car, one detector box (2026-12-24)

The question: a class-less moving cluster on a car's side or roof and a lifted
box on its bonnet share too few points to pair, and became two objects. Does one
detector box holding both say they are one?

The pair joins when a detector box of the lifted box's kind holds more than half
of each one's points. On chunks 0004–0006 of the July 7 bag, and 0005 again with
corrected angles, it joins 27 boxes of 11 instances; each instance was looked at in
the images and is one vehicle. The detector's scores there go down to 0.24, so the test
is on the points, not the score. No join on nuScenes scene 1100. No test of a
pickup with a trailer: none was recorded.

## Chain radius of a lifted vehicle (2027-01-01)

`largest_group` keeps every claimed return chained within 2.0 m, far more than
the gap between two beams on a vehicle, so a wall just behind one can stay in its
box (`0001-18`, `docs/label_refinement_measurements.md`, "The far end by
geometry"). Would a smaller radius help? What 2.0 m keeps was cut into parts at
0.5 m, and a part judged where the row has a detector box: wrong when its middle
lies over 0.5 m outside that box, right when inside. Cut means not in the largest
part any more. July 7 (664 wrong, 134,152 right parts) and November 24 (2,232 and
41,426), every owned frame:

| radius | wrong parts cut, July / November | right parts lost, July / November |
|---|---|---|
| 0.5 m | 99 / 98 % | 67 / 43 % |
| 0.75 m | 90 / 82 % | 28 / 17 % |
| 1.0 m | 83 / 64 % | 13 / 7 % |
| 1.5 m | 60 / 33 % | 3 / 2 % |
| 2, 4, 8 gaps between beams, at most 2 m | 42, 10, 3 / 77, 58, 33 % | 7, 3, 0 / 33, 18, 11 % |

The marks were half of the wrong parts for at most a tenth of the right ones, and
five finished vehicles repaired or a quarter fewer impossible sizes among the cars
without any detector box. No rule does the first on both recordings. None does the
second either: of those cars' boxes 93 % (July) and 94 % (November) have a size no
car has, nearly all too small, and a smaller radius only adds to them. So it stays
at 2.0 m.
