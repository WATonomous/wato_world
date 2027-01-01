# semantic_lifting: measurements behind the defaults

The measurements behind semantic_lifting's defaults. The behaviour itself is in
the component README. Everything here is `may_30_ring_road_test_5_2` chunk 0000
(WATO rig: 8 rectified pano cameras at 1280×1024, fx ≈ 1030 px; `lidar_cc`
VLP-32C plus two VLP-16 corners at ~20 Hz; 1,884 valid sweeps, ~11.5k points
each; 956 masklets), sampling every 6th sweep in time order unless stated.

## Voting: class first

Masklets are per-camera and no cross-camera id exists until `tracking`,
which runs after lifting. Voting on `(instance_id, class)` therefore split
every point two cameras saw: in 40 sweeps, 2,994 of 15,034 labeled points (20%)
were "disagreements" with confidence ≈ 0.5, and every one was the same class
from two cameras. Voting on class first turns all of them into
`n_supporting_cameras = 2`, confidence 1. Over the whole chunk, 1,790 of
844,436 labeled points (0.2%) have a camera voting another class.

## Visibility: the depth map is only good up close

LiDAR depth vs perception_2d's metric depth at the point's pixel, on patches
with no depth edge in the 7×7 window (so occlusion can't explain the gap):

| Range | Median abs error | Within 0.5 m |
|---|---|---|
| 5–10 m | 0.10 m | 91% |
| 10–20 m | 0.47 m | 52% |
| 20–30 m | 2.1 m | 28% |
| 30–50 m | 20 m | 6% |
| 50–80 m | 9.7 m | 4% |

The fit is one inverse-depth scale + shift per frame, anchored on mostly near
static points, so error grows ~d² (perception_2d reports `rmse_inliers_m` p50
0.22 m, but that is over its near anchors). With Eq. 1 against the map alone,
39–62% of in-mask points beyond 10 m failed; on a row of parked cars at
20–40 m (PANO_SE, frame 227) it kept 10 of 853 points that were visibly on the
car bodies. Only depth-map surfaces nearer than `depth_map_max_range_m` = 10 m
occlude now.

Depth `0` (fitted inverse depth ≤ 0, 19.5% of pixels: sky and far background)
used to pass every point within 3 px of it; as +∞ it flips 164 of 594k
projected points.

## Visibility: the LiDAR occluder

The sweep's own non-ground returns, projected, give the nearest surface around
a pixel: a z-buffer of square cells, min-pooled over
(2·`lidar_neighborhood_cells`+1)² cells, passed when
`d ≤ occluder · (1 + lidar_tolerance_per_m) + tolerance_m`. A cell is as wide as
the scanner's azimuth step in the image ("The cell follows the scanner", below).

Measured with cells of a fixed size on the VLP-32C, whose step is 7.2 px there.
Graded against the depth map where it is accurate (in-mask points at 5–10 m;
34,347 the map calls visible, 5,394 occluded):

| cell px, cells, per-m | keeps map-visible | rejects map-occluded | kept at 30–50 m |
|---|---|---|---|
| 8, 1, 0.05 | 99.8% | 4.9% | 65% |
| 8, 2, 0.05 | 99.6% | 12.4% | 45% |
| 16, 1, 0.05 | 99.5% | 16.2% | 38% |
| 24, 2, 0.10 | 99.0% | 25.8% | 17% |

The LiDAR rarely contradicts a visible verdict, and misses most near occluders
the dense map sees (thin structure between rings, parallax), which is why the
map still decides up close. Wider windows reject more, but on camera overlays
of far cars (PANO_SE 227, PANO_EE 109, PANO_NW 194, PANO_NE 172) the extra
rejections are points on car bodies standing behind another car; at 8 px / 1
cell the rejected far points sit in window glass (returns from behind the car)
and above roofs. Ground is excluded as an occluder: it sits in front of an
object's lower edge in the image without hiding it.

### The cell follows the scanner (2027-01-01)

Cells of 8 px fit the VLP-32C: its beams land 7.2 px apart (0.40° at fx 1030).
The VLS-128's land 3.6 px apart (0.20°), so a near thing is sampled without
holes, and 8 px cells hid everything within 8 to 16 px of its edge: up to 0.8 m
at 50 m.

Vehicles the 3D detector is sure of (score ≥ 0.5) that have a mask, every 20th
frame of the July 7 recording (VLP-32C) and the November 24 one (VLS-128). A
car's own returns are the non-ground ones inside the detector's box (0.3 m
margin) and inside its mask:

| Own returns kept | 0–15 m | 15–30 m | 30–45 m | 45–60 m |
|---|---|---|---|---|
| July 7, 8 px | 0.97 | 0.93 | 0.93 | 0.85 |
| November 24, 8 px | 0.91 | 0.84 | 0.81 | 0.65 |
| November 24, 4 px | 0.93 | 0.94 | 0.93 | 0.87 |

| Cars that lose over 40% of them | 0–15 m | 15–30 m | 30–45 m | 45–60 m |
|---|---|---|---|---|
| July 7, 8 px | 0% | 2% | 2% | 0% |
| November 24, 8 px | 0% | 7% | 20% | 43% |
| November 24, 4 px | 0% | 1% | 0% | 3% |

| Returns from behind the car that pass, per own return | 0–15 m | 15–30 m | 30–45 m | 45–60 m |
|---|---|---|---|---|
| July 7, 8 px | 1.6% | 1.2% | 2.1% | 3.6% |
| November 24, 4 px | 0.3% | 0.5% | 1.4% | 2.9% |

So a cell is the sweep's own azimuth step times the camera's focal length, at
least 1 px: 7.1 px on July 7, 3.6 px on November 24, 7.3 px on nuScenes (4.6 px
in its back camera). The step is measured on each sweep
(`WorldSweep.azimuth_res_deg`): the first quartile of the angles between
neighbouring returns of a ring. About 60 sweeps of each recording:

| | data sheet | measured, smallest to largest |
|---|---|---|
| VLP-32C, July 7 | 0.398° | 0.389–0.400° |
| VLS-128, November 24 | 0.199° | 0.198–0.201° |
| HDL-32E, nuScenes | 0.332° | 0.327–0.329° |

The mode or the median would be fragile on the VLS-128: along a ring, a third of
the returns lie 0°, a third 0.2° and a third 0.4° from the one before.

## Visibility: the combined test

In-mask points kept, by LiDAR range (every 6th sweep):

| Rule | 0–5 m | 5–10 m | 10–20 m | 20–30 m | 30–50 m | 50 m+ |
|---|---|---|---|---|---|---|
| depth map only (before) | 78% | 86% | 69% | 37% | 25% | 42% |
| LiDAR only | 100% | 99% | 93% | 84% | 65% | 48% |
| map < 10 m and LiDAR (shipped) | 78% | 86% | 88% | 84% | 65% | 48% |
| map < 15 m and LiDAR | 78% | 86% | 75% | 80% | 63% | 48% |
| points | 31k | 40k | 108k | 104k | 109k | 70k |

Whole chunk: 621,699 → 844,436 labeled points; labeled / in any mask 57% →
77%.

## Dynamic points (not compensated)

Velocity per Step F motion cluster (`motion_score > 1`) from a centred line
fit of its track's box centres over ±0.25 s; per-point times recomputed as
deskew does (azimuth, cw, 50 ms, stamp at sweep end).

- 12.1% of labeled points are on moving clusters.
- |t_camera − t_point|: median 26 ms, p90 61–68 ms, p99 85 ms (the sweep's 50
  ms of firing plus up to ~42 ms to the nearest camera frame).
- Object displacement in that gap: median 0.1 m, p90 0.6 m, p99 1.1 m.

Shifting moving-cluster points by v × (t_camera − t_point) before projecting,
share landing inside a mask (velocity scale −1 = shifted the wrong way):

| Displacement | Points | −1 | 0 (shipped) | +1 | +1.5 |
|---|---|---|---|---|---|
| < 0.2 m | 52.6k | 55.0% | 54.9% | 54.4% | 54.2% |
| 0.2–0.5 m | 14.6k | 51.5% | 59.0% | 61.8% | 62.1% |
| > 0.5 m | 10.2k | 44.5% | 54.4% | 59.2% | 58.9% |

The timing model checks out (the wrong sign costs ~10 points, the best scale is
~1), but the gain is ~5 points on the fastest ~13% of moving points, ~1.5% of
labels, and it would need lidar_preprocessing to keep per-point times and
export cluster velocities. Deferred until box fits on fast movers show the
symptom (short or shifted along the direction of travel).

## Runtime

Before the per-frame cache and array votes: 440 ms per sweep (a third of it a
`mask.sum()` per vote whose result was never read; mask PNG decodes and depth
reads repeated for every sweep a frame is paired with). After: ~70 ms per sweep,
2 m 12 s for the chunk including the LiDAR occluder.

## Ground

`sensors_2026_07_07_23_01_24_2_with_eidos_mcap`, all 11 chunks (not the
`may_30` chunk above). With ground labelable, 1,512,549 of 6,935,255 labeled
points (21.8%) were Patchwork++ ground. Their height above the chunk's
`ground.npz` height grid (every 10th sweep of chunks 0000, 0004, 0009; 88,647
points): median 0.00 m, p25–p75 −0.02 to +0.04 m, 8.9% above 0.3 m, 5.0% above
0.5 m — the road surface, with a tail of curbs and the lowest returns on
objects. On camera overlays they come from masks whose lower edge reaches onto
the road and from masks covering the road outright. The visibility and
instance counts in the other sections include ground points.

Leaving ground unlabeled changes no non-ground label (every sweep of chunks
0000 and 0009 keeps the same labeled non-ground points). It splits 37 of chunk
0009's 157 cross-camera instances, none of chunk 0000's 20: 12 whose parts sit
> 5 m apart in the sweeps both claim points in (different objects whose masks
reached the same road), 5 within 2 m over ≥ 5 such sweeps (one object, merge
lost), 20 with too few shared sweeps or 2–5 m apart to judge. The `instances.*`
thresholds were set with ground claims counted.

## Instances

Per-camera masklets of one object, merged from the visible LiDAR points they
both claim (whole chunk, after the visibility change).

- 774 masklet pairs from different cameras share points; 689 same-class, 85
  not. Shared points per pair: median 17, p90 671. Nothing separates true from
  incidental overlap on its own: on BEV renders, a road-wide "car" masklet in
  PANO_EE (1,036 claimed points; perception_2d's background-drift bug) touched
  real cars for 9 and 5 points (shared / smaller claim 0.07, 0.03), while one
  car split across PANO_EE (front) and PANO_SE (rear) shared hundreds at > 0.5.
- Thresholds: ≥ 20 shared points, ≥ 0.3 of the smaller claim: 270 pairs pass.
  Pairs between 0.3 and 0.5 included a pedestrian seen by PANO_NW and PANO_WW.
- Separation: the passing pairs' claimed points sit a median 1.0 m apart (p75
  2.1 m, p90 8.1 m). Without the separation check, transitive merges built
  groups whose members were far apart in the same sweeps; 3 m and 5 m give
  nearly the same groups (705 vs 701 instances), and 5 m leaves room for a
  long vehicle's front and rear views.
- Masklets themselves are noisy: 60% of unmerged masklets have their claimed
  points' median jump > 5 m between consecutive sweeps < 150 ms apart (drift,
  background bleed). Merged groups jump 0.257 times per sweep vs 0.252 for
  their members alone, so merging adds little on top.
- Result: 692 instances from 883 voting masklets; 108 span cameras (up to 6)
  and carry 69% of labeled points.

## One object, one instance (2026-12-24)

The question: with corrected camera angles some cars got a second track. Where
does the second one come from, and which evidence says two masklets are one
thing?

Two causes, both in how masklets were merged. The cameras disagreed about a
pickup's class (car in one, truck in the next), and only one class merged. And
one camera tracked an object twice, or a masklet slid onto a neighbour that had
its own; two masklets of one camera never merged. The better angles made both
visible: before, the second masklet's points often fell beside the car.

Now classes of one kind merge, and two masks of one kind and camera with IoU
> 0.5 are one thing in that image (`duplicates.py`).

Tracks on chunk 0005 of the July 7 bag, corrected angles, scored against its 43
labelled cars after label_refinement (95% paired intervals of the change):

| | before | now |
|---|---:|---:|
| identity switches | 46 | 4 |
| labelled instants found | 92.7% | 92.7% |
| IoU ≥ 0.5 | 86.3% | 86.2% [−0.6, +0.5] |
| IoU ≥ 0.7 | 44.2% | 43.5% [−2.3, +0.2] |
| class right | 97.8% | 100% |

The change at 0.7 is one car, a pickup: its box goes from 5.25 to 5.45 m where
the label has 5.37, and its share over 0.7 from 62 to 48%.

On chunks 0004–0006 with the older angles, 2 cars had two tracks and now none
has. nuScenes (tracks before refinement):

| | 0061 before | 0061 now | 1100 before | 1100 now |
|---|---:|---:|---:|---:|
| identity switches | 8 | 9 | 5 | 4 |
| instants found | 291 | 291 | 354 | 352 |
| HOTA | 0.361 | 0.361 | 0.649 | 0.652 |

**Why 0.5.** Above it a mask matches at most one of several disjoint masks
(Panoptic Quality). SAM 3's tracker suppresses at 0.7. Of 30 random mask pairs
whose overlap never passes 0.7, none was two separate objects. Most matched
overlaps are far above either value: 63% over 0.9 on chunk 0005.

**Which one is kept.** The one that was there first; the visitor stays marked
until an image shows the two apart. Ending the mark when IoU merely drops under
0.5 swapped the two on scene 1100, after a single image at 0.34. Where the
dropped mask has returns on a labelled object (chunk 0005 and both nuScenes
scenes), 640 of 640 are on the kept mask's object. In one pair the kept mask
also covers a second car while the dropped one covers one.

**Merges.** Every merge the change adds was looked at in the images, and in the
returns where images don't settle it:

| | merges | one object | can't tell |
|---|---:|---:|---:|
| July 7, 0004 | 12 | 9 | 3 |
| July 7, 0005 | 23 | 21 | 2 |
| July 7, 0006 | 7 | 7 | 0 |
| nuScenes 0061 | 16 | 16 | 0 |
| nuScenes 1100 | 2 | 2 | 0 |

0005's two have 3–4 returns. 0004's three are two people walking shoulder to
shoulder whose masks cover both; the pair was one track before too.

**Cost.** About 10% of all masks are dropped as a second one on their object (5–16%
by chunk, nuScenes included). The mask stage spends its time on them all the
same.

**Still there**

- A dropped mask can hold the return that made a box: two instants of one
  object on 1100 have 3–4 returns left where a box needs 5.
- A mask over two cars, or two people, is still one object's.
- No recording measured has a pickup with a trailer.

## WATO camera alignment

Camera angles are measured with `./watod run semantic_lifting camera-angles`
(README, "Check camera angles"). What is true now:

- **July 7 uses `calibration_rotfix_v3`** (sha256 `00c37ec0…`), v2 with six
  cameras turned. It is not in the repository.
- **Recordings since 2026-11-24 still carry v2's angles** in `/tf_static`, so
  their cameras are off by about the July 7 row below. They need their own
  measurement: their LiDAR is another one, mounted anew
  (`docs/sensor_setup.md`).
- Positions are nominal: an ideal ring, centres 0.24 m from its middle and
  1.977 m above `base_footprint`, yaw in steps of 45°. Nobody measured them.

**Why v2 was wrong.** Its angles came from matching image features between
frames against the car's motion. Near-straight driving hardly constrains a
rotation that way, and on nuScenes scene-0061 the method preferred a roll that
isn't there. Two cameras never got a fit: WW was left as mounted, and how NW's
angles were chosen isn't recorded. v2 was far better than the mount's nominal
angles (May 30, 6,998 views: share of an object's returns inside its mask 0.401
→ 0.775), which hid what was left.

**How v3 was measured.** By hand, before this command, from clips 0000–0003 and
0007–0010: LiDAR clusters and detector boxes in the masks, and LiDAR brightness
against the image; checked on 0004–0006, also in the depth maps.

**The command against it.** Degrees to add, tilt / pan / roll, with the 95%
interval; "–" is no recommendation.

| Camera | v3 − v2 | July 7 scored with v2 |
|---|---|---|
| NN | – / −0.26 / – | – / −0.22 [−0.26, −0.20] / – |
| NE | −1.29 / – / +1.10 | −1.48 [−1.60, −1.31] / – / +1.77 [+1.01, +2.18] |
| EE | −0.98 / −0.17 / – | −0.97 [−1.10, −0.84] / – / – |
| SE | +0.44 / +0.22 / +0.51 | – / – / – |
| SS | – | −0.19 [−0.30, −0.16] / – / – |
| SW | +0.21 / – / – | +0.28 [+0.24, +0.31] / – / – |
| WW | – / −1.30 / −2.80 | – / −1.24 [−1.31, −1.18] / −2.55 [−2.80, −2.33] |
| NW | – | – |

The intervals hold v3's values or miss them by at most 0.03°, but for SS. On SE
the command measures +0.41 / +0.21 / +0.55, close to v3, but not surely enough
to recommend it.

Scored with v3, July 7 gets one recommendation: SS tilt −0.20. It is a small
leftover at the edge of the rules: there with v2 and with v3, in the masks and
in the depth maps (−0.29), but not on May 30 (−0.13 and +0.02, no gain on unseen
clips). With its own candidates as the calibration the command recommends
nothing on any camera.

**May 30 has the same errors.** `may_30_ring_road_test_5_3`, clips 0000–0006,
recorded five weeks earlier, also scored with v2. Three cameras have enough
objects:

- WW: pan −1.08 [−1.18, −0.99], roll −2.51 [−2.82, −2.05]
- SW: tilt +0.33 [+0.28, +0.39]
- NW: nothing, as on July 7

NN, NE, EE, SE and SS have fewer than 10 objects in one half, so the command
gives no angle. What they measured anyway agrees on the large errors: NE tilt
−1.39 and roll +1.53, EE tilt −0.95, SE tilt +0.55. So the errors were there in
May already, and every recording made with v2's angles has them.

**Known errors.** v3 on July 7 with one camera turned on purpose (after its
points were read, so choosing the objects isn't tested). The README's table has
how many were found. EE, with only 20 objects, misses most: all three at 0.5°,
pan and roll at 1°, roll at 2°. On the turned axis at most 0.23° was left in tilt
and pan and 0.47° in roll. Only SS got a recommendation nobody had put in: its
leftover tilt, which stays up to −0.29° when SS is turned in roll.

**How many objects.** How often the 95% interval from n objects, drawn 40 times
on each of five cameras (four at 40), holds the all-objects result:

| n | 6 | 10 | 15 | 20 | 30 | 40 |
|---|---:|---:|---:|---:|---:|---:|
| tilt | 84% | 86% | 88% | 95% | 92% | 95% |
| pan | 80% | 88% | 94% | 90% | 96% | 98% |
| roll | 93% | 92% | 94% | 94% | 96% | 97% |

So 20 is the least the command accepts.

**The detector's own calibration hardly matters.** Boxes made with v2 or v3, same
masks (clip 0005): NN pan −0.23 / −0.22, SW tilt +0.36 / +0.35, WW pan
−1.21 / −1.26. But with one clip an axis at the edge of a rule can pass once and
fail once: with v3's boxes WW's pan could be a late image, so only roll was
recommended, at −2.07 instead of −2.44. Use whole recordings.

**Still uncertain.**

- Roll on NE, between +1.0 and +2.2. Along that range the score is the same if
  tilt moves by −0.3° per degree of roll. Eleven draws of the returns, 100
  returns per view instead of 30 and other starting angles all leave it there.
- Pan by 0.2–0.4°, if images are stamped late.
- The depth maps agree on every large error but read tilt 0.1–0.5° higher than
  the masks on May 30, so they only check, never fit.

**nuScenes is no test of this command.** Every camera of scenes 0061 and 1100 has
too few objects (at most 21, never 10 in each half), so it gives no angle there.
