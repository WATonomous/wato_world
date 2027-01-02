# lidar_preprocessing: measurements behind the defaults

The measurements that set lidar_preprocessing's defaults and limitations. The
behaviour itself is in the component README. "On-static %" is the share of a
cloud within one voxel of a static-map surface, scored with
`scripts/compare_seg_dynamic.py`. There are no labels, so these are proxies, not
accuracy.

Paths under `data/artifacts/eval_runs/` name local, gitignored run
directories that no longer exist; the text records what their scripts and
tables showed.

## Returns on the vehicle itself (2026-11-16)

Raw sweeps in the sensor frame, 20 per chunk:

| Rig | Inside the 1 m square (median / max per sweep) | Within 2.5 m | Of |
|---|---:|---:|---:|
| nuScenes scene-0061 LIDAR_TOP | 8,478 / 8,970 | 8,745 | 34,720 |
| nuScenes scene-1100 LIDAR_TOP | 7,801 / 9,037 | 7,948 | 34,720 |
| WATO July 7 `lidar_cc`, chunk 0000 | 100 / 109 | 100 | 22,830 |
| WATO July 7 `lidar_cc`, chunk 0008 | 90 / 98 | 90 | 21,427 |

Plotted, nuScenes' are the roof and sensor mount under the sensor (z −0.25 to
−0.9 m), the same shape every sweep; WATO's are two short roof-rack strips at
x ≈ ±0.8 m, z ≈ −0.4 m. Patchwork++ ignores returns under 1 m, so none is
ground: on nuScenes they were 44% of the non-ground points, a dense blob that
took a six-scale DBSCAN bank from 0.61 s to 3.8 s per frame. Hence
`remove_close_m` (README, Step A): 1.0 m on nuScenes, the devkit's default.
About 260–450 nuScenes returns per sweep remain between 1 and 2.5 m (roof
edges ahead of the square); the devkit keeps those too.

## Ground grid (2026-11-17)

A parked truck on nuScenes 0061 (GT 19319) had Step C cells 2–5 m above the
road under it, and label_refinement, which puts a moving track's box bottom
on the grid, lifted its box 3 m in some frames. The cells held the truck's
own returns, labelled ground by Patchwork++ in sweeps 18–60 m away: a
concentric-zone bin there held only raised structure, its lowest-point seeds
were one ring's line along the truck's side (a line fits a level plane), and
past its first rings Patchwork++ runs no height check (upstream's comment:
far patches are too sparse to judge); vertical-plane removal (R-VPF) runs in
its first zone only. No sweep sees the road under a parked vehicle, so those
returns were the cell's only ground, and the nearest-cell fill copied them
to the empty cells around.

Ground returns more than 0.5 m above a grid built from first-zone ground
(12.125 m at the shipped `min_range` 1 / `max_range` 90), by distance to
their sweep's sensor:

| Range | nuScenes 0061 | nuScenes 1100 |
|---|---:|---:|
| < 12.1 m (first zone) | 0.000 | 0.000 |
| 12.1–17.7 m | 0.039 | 0.023 |
| 17.7–30 m | 0.352 | 0.345 |
| 30–90 m | 0.635 | 0.826 |

Grid against the GT box bottoms (a box stands on the road), offset-free share
more than 1 m off:

| Grid | 0061 all / vehicles | 1100 all / vehicles |
|---|---|---|
| All ground (before) | 0.137 / 0.072 | 0.323 / 0.380 |
| First-zone ground (now) | 0.025 / 0.004 | 0.070 / 0.021 |

The new grid is no worse at any range (0–20, 20–40, 40 m+), above or below.
Raised cells (a populated cell over 1 m above the median of its 9×9
neighbourhood): 0061 7,734 → 23, 1100 2,956 → 10; under the truck 73 → 0.

Patchwork++'s own settings do not fix it. Re-run on 0061 with the library's
defaults (`uprightness_thr` 0.707 against the shipped 0.101, which the
monorepo took from upstream's ROS launch file; `th_seeds` / `th_dist` 0.125)
the raised cells fall to 4,305 but the truck keeps 71; of the returns it
turns from ground to non-ground over observed road, 34 % lie within 0.15 m
of it (it rejects whole patches). In its first zone both values give the
same grid.

Downstream on nuScenes (Step C, then Step F, proposal_generation, tracking,
label_refinement; IWU byte-identical): refined car IoU 0.31 → 0.34 (0061)
and 0.31 → 0.36 (1100), moving vehicles 0.38 → 0.39 and 0.32 → 0.36; 0061
tracks per object 1.42 → 1.33, false tracks 16 → 14. 0061's parked-vehicle
medians worsen (centre 0.47 → 0.72 m, yaw 4.2 → 9.4°) through one car (GT
22183): its lifted-only track now starts at sweep 142, not 233, and the one
parked box over the longer track is 1.5 m longer.

Cost: the grid holds direct observations for a third of the cells (0061
104,273 → 35,363; WATO July 7, 11 chunks, 4,351,442 → 1,166,132), the rest
filled from the nearest, so terrain seen only from afar comes out flat. On
WATO, where raised cells fall from 86,178 to 1,503, that is measured: on the
old grid's smooth cells (within 0.1 m of their 9×9 median, 78–90 % of them,
so not truck sides), old − new by distance from the drive path:

| From the path | Chunk 0000 (parked, 10 m driven) | Chunk 0005 (driving) |
|---|---|---|
| 0–12 m | +0.00 m (100 % within 0.3 m) | +0.00 m (98 %) |
| 12–25 m | +0.12 m (56 %) | +0.02 m (79 %) |
| 25–40 m | +0.20 m (30 %) | +0.14 m (44 %) |
| 40–60 m | +0.71 m (20 %) | −0.10 m (28 %) |
| 60 m+ | +1.30 m (12 %) | −0.68 m (8 %) |

Broad smooth surfaces 0.3–1.5 m above or below the road are terrain (lots,
lawns, slopes), so beyond about 25 m from the path the first-zone grid
loses it; nuScenes' GT objects are mostly near the road. GroundGrid does
not resolve it ("GroundGrid against Patchwork++", below).

### Roofs on the grid (2026-12-23)

Inside the first zone Patchwork++ still passes a car's bonnet, windscreen and
roof as level ground. The grid held them, and counted them as measured, so a
box could stand on a car. Step C runs before any mask or box exists, so it
can't leave out an object's returns by name. It keeps the road instead: the
connected surface each sweep sees most of (`_on_the_road`). Cells start from
their lowest return, since a cell a car passed over holds both; steps up to a
kerb (0.15 m) connect.

Measured cells above the street (the 20th percentile of the 9 m around), before
→ after:

| recording | cells | over 0.6 m up | over 0.3 m up | returns dropped |
|---|---:|---|---|---:|
| July 7 `0004` | 100,277 | 83 → 0 | 1,894 → 1,723 | 0.5 % |
| July 7 `0005` | 113,753 | 349 → 0 | 1,242 → 668 | 0.4 % |
| July 7 `0006` | 122,698 | 140 → 0 | 426 → 94 | 0.5 % |
| Nov 24 clip, VLS-128 | 100,252 | 60 → 14 | 1,977 → 1,834 | 1.8 % |
| nuScenes 0061 | 35,363 | 212 → 55 | 3,683 → 3,394 | 0.4 % |
| nuScenes 1100 | 5,662 | 24 → 0 | 130 → 75 | 0.6 % |

At most 193 street-level cells (0.2 %) move by over 5 cm in any of them. Most of what
stays is grass and raised beds that climb without an edge; a bank behind a
higher edge is dropped with the roofs.

Synthetic scene, against its exact road: cells over 0.6 m up 117 → 0 and
248 → 0, over 0.1 m off 270 → 0 and 430 → 24, the worst cell 1.75 → 0.00 m and
2.15 → 0.24 m.

Final labels on July 7's `0005`, vehicles, with this and the rider height
("Riders", `docs/proposal_generation_measurements.md`): no change. Found 88.7 →
88.7, IoU ≥ 0.5 −0.1 [−0.4, +0.2], IoU ≥ 0.7 +0.2 [−0.6, +1.2] (95 % intervals
paired by car); unmatched boxes 843 → 796. label_refinement seats a car on the
grid over its whole track, which is probably why a few raised cells mattered
little.

**Tried and dropped.** Keeping only returns within a kerb of the cell's lowest
cut 9 % of the VLS-128's returns and lowered 1,554 good cells, because the
street's own returns spread over more than a kerb there. Keeping the chunk's
one largest surface cost 38-69 % of the ground in eight of eleven July 7 chunks
ingested with poses that jump in height by up to 1.4 m, which split the road.
Asked per sweep, the same chunks lose at most 6 %.

## GroundGrid against Patchwork++ (2026-11-19)

GroundGrid (Steinke et al., RA-L 2024) builds a terrain map from every
return rather than from a segmenter's ground: per scan, a cell's 3×3 / 5×5
patch is ground when its height variance is small and it has enough returns
(relative to the expected count at that range); its height then joins the
cell's confidence-weighted estimate, other cells are only lowered to their
patch minimum, and a spiral pass from the vehicle outward fills low-confidence
cells from their neighbours. Ported line for line from the reference
(`dcmlr/groundgrid` master 7d6a5d7, the ROS1 code the paper evaluated) in
numba, offline: the reference's 120 m × 0.33 m window over a world-fixed
array, keeping cells the window leaves. Run with the authors' KITTI parameters
and their HeLiPR Velodyne set, with the horizontal step from `sensor_model.py`
(hdl32e 0.33°, vlp32c 0.40°); the two sets differ by little anywhere below,
so KITTI's are shown. At scan time its map is within 0.03 m of the
first-zone grid within 8 m of the vehicle.

Candidates: Patchwork++ ground at all ranges (`pw_all`, before), first zone
(`pw_zone`, now), GroundGrid's map (as the reference holds it after the last
scan; and each cell as of the scan GroundGrid was most confident in it), and
Step C's binning of GroundGrid's per-point ground. nuScenes 0061, grid under
each GT box centre against its bottom, offset-free share more than 1 m off
(all classes; by the box's distance from the drive path):

| Grid | all | 0–20 m | 20–40 m | 40 m+ | spike cells |
|---|---:|---:|---:|---:|---:|
| `pw_all` | 0.171 | 0.098 | 0.255 | 0.452 | 7,734 |
| `pw_zone` | **0.016** | **0.008** | **0.027** | **0.038** | **23** |
| GroundGrid map, after last scan | 0.347 | 0.312 | 0.381 | 0.493 | 1,808 |
| GroundGrid map, most confident scan | 0.145 | 0.070 | 0.252 | 0.391 | 9,779 |
| GroundGrid map at each GT keyframe (by range from the sensor) | 0.228 | 0.033 | 0.241 | 0.380 | |
| Step C binning of GroundGrid ground | 0.163 | 0.089 | 0.242 | 0.464 | 4,081 |

(spike cell: populated, > 1 m over its 9×9 median.) GroundGrid's misses are
mostly too high (64–77 %) and mostly not vehicles: past ~20 m a 32-beam
scanner lays one ring line per 0.33 m cell on a pedestrian or a car, its
height variance is near zero, and it passes GroundGrid's flatness test — the
failure that let Patchwork++ beyond its first zone take truck sides for
ground. Per point, at GT keyframes, GroundGrid labels as many GT-object
returns (0.3 m above the box bottom) ground as Patchwork++ (0061: 4.7 % against
4.5 %; beyond 20 m 30 % against 28 %) and more of the road beside GT boxes
(beyond 20 m 0.95 against 0.83). Scene 1100 does not score terrain: its ego
poses have z = 0 on a slope while its GT bottoms fall from +0.44 m near the
path to −1.51 m beyond 40 m, so every grid misses its far boxes by 1.7–2.7 m.

On WATO, GroundGrid keeps far open terrain: on `pw_all`'s smooth cells it is
within 0.3 m for 82–98 % of them out to 60 m from the path (chunks 0000 /
0005; `pw_zone` 20–56 %), but has 1,081 / 3,945 spike cells against
`pw_zone`'s 1 / 141.

The grid is read under objects (box bottoms, Step F's floor), where no
GroundGrid variant is better than `pw_zone` at any range, so Step C keeps
first-zone Patchwork++. Far lots and lawns stay flattened to the nearest
near-road cell.

## Deskew on the WATO rig (`ring_road_corrected`)

- The Velodyne clouds carry a per-point `time` field, but every value is 0 (all
  153 sweeps sampled across `lidar_cc` / `lidar_ne` / `lidar_nw`), so deskew
  synthesizes times from azimuth.
- Uncompensated, the car moves ~42 cm (median) during one 50 ms sweep, so a
  point 30 m away is misplaced by 52 cm median, 83 cm p95.
- Each sweep is recorded 1.5 ms after its stamp, which a start-of-sweep stamp
  can't be. Together with the driver's `timestamp_first_packet: false`, that
  is why the WATO profile sets `header_stamp_at: sweep_end`.
- **A sweep is more than a turn.** Clouds come every 50.43 ms and cover 363°, so
  the first azimuth drifts 3.2° from sweep to sweep. See the next section.

## When a return was fired

A sweep without per-point times is timed from azimuth, counted from its first
return. Until 2026-12-24 the azimuth was taken modulo a turn; it is now followed
along the firing order (`wato_common.sweep_times`).

- **July 7, VLP-32C.** The modulo dated the last 3° of each sweep 50 ms too early
  (0.7 % of the returns) and those of the first firings whose lasers point behind
  the first return 50 ms too late (0.4 %). In 42 sweeps of clip 0005, 1.18 % of
  the returns moved, all of them these, by 0.76 m median and 0.91 m at 90 %; the
  other 98.82 % are bit-identical. The sensor's `origin` moved by 1 mm median,
  10 mm at most.
- **They now lie where they belong.** Moved step by step from the old place to
  the new and beyond, the static non-ground ones lie nearest to the static
  returns of the six sweeps around exactly at the new place: median distance
  0.200 m before and 0.085 m after in clip 0002 (32 sweeps), 0.224 m and 0.093 m
  in 0005 (20 sweeps). Single sweeps can't tell: where the seam looks sideways at
  something along the road, every place fits.
- **VLS-128.** Its clouds carry their own times. Eight of them, placed on a
  made-up drive at 15 m/s in a turn, are bit-identical to before.
- **nuScenes stamps a sweep at its end.** At all 39 labelled instants of scene
  0061 the six images lie 0 to 43 ms before the LiDAR's stamp, in the order the
  beam passes the cameras.
- **nuScenes' points are already at the stamp.** The 32 lasers of a firing point
  within 0.26° of each other, so points moved afterwards show it: the direction
  then depends on 1 / range. On 20 driving sweeps of scene 0061 the first firings were moved
  by 45 ms of driving, the last by 1 ms, falling evenly in between (0.0 ms
  everywhere on July 7); the authors say the same (arXiv 2512.02448, II-B).
  Deskew moved them a second time, and from the wrong end. At 5 to 10 m/s the
  true vehicle boxes hold 99.3 % of the best possible number of points with the
  points left as they are, 96.4 % as they were placed before.
- **nuScenes' order.** 1,084 firings of 32 returns, clockwise, in firing order.
  Against that index the azimuth's times are 0.5 ms late in the median and 1.4 ms
  at 99 %, the points' own move included; the modulo dated 1.55 % of them a turn
  off. With both facts in the profile every point moved, by 0.11 m median and
  0.28 m at 90 % (42 sweeps, 4.3 m/s median), and `origin` by 0.21 m median.

The nuScenes numbers elsewhere in `docs/` were measured on the sweeps as they
were placed before.

## The direction each return was fired in (2027-01-01)

The public Velodyne driver records some returns in another direction than they
were fired in (ros-drivers/velodyne
[issue 569](https://github.com/ros-drivers/velodyne/issues/569),
[issue 230](https://github.com/ros-drivers/velodyne/issues/230),
[pull request 588](https://github.com/ros-drivers/velodyne/pull/588)). Step A
turns them back where the cloud shows the fault.

- **VLS-128.** Every third firing has the direction of the one before it: from one
  firing to the next the direction moves by 1, 0 and 2 steps of 0.2°, in all 22
  sweeps sampled over the Nov 24 recording. The turn within a firing is there.
- **VLP-32C.** The 32 returns of a firing lie exactly where their lasers point
  aside (0.000° over the rings), so the 0.25° the scanner turns until the last one
  fires is missing, in all 73 sweeps sampled over July 7.
- **nuScenes' HDL-32E** has neither. Where the car stands, its rings follow the
  turn to 0.003°; where it drives, its points were moved and fit neither. All
  1,571 sweeps of four scenes come out as they went in.

Flat upright surfaces seen while the car stands say how far a return lies from
where it was fired: off by an angle, it leaves the surface in proportion to its
range.

| | as recorded | corrected |
|---|---:|---:|
| VLS-128 (7 sweeps, about 870 surfaces): third firing against the first two | −0.170° | 0.000° |
| VLS-128: returns about their surface, median | 7.3 cm | 6.3 cm |
| VLP-32C (16 sweeps, about 490 surfaces): error per µs after the firing's start | −0.0049° | +0.0006° |
| VLP-32C: returns about their surface, median | 7.2 cm | 7.0 cm |

The VLP-32C's missing turn is −0.0072° per µs; the surfaces show about three
quarters of an error that grows over the firing, because part of it also fits a
slightly turned surface.

Finished vehicle boxes of the Nov 24 VLS-128 recording, from the clouds as recorded
and corrected, both with the occlusion window that follows the scanner and one box
size rule for who continues a track (neither on main when this was measured):

| | as recorded | corrected |
|---|---:|---:|
| vehicle boxes | 26,739 | 27,445 |
| own returns in the mask that lifting keeps, 0–15 / 15–30 / 30–45 / 45–60 m | 92.1 / 93.7 / 90.5 / 88.3 % | 92.6 / 93.9 / 91.4 / 89.5 % |
| impossible car size | 8.24 % | 8.57 % |

The gain is in the clouds; the boxes stay about as they were. The lengths of 77 cars
moved by about 1 cm (−1.05 cm on average, −3.6 to +0.6); nothing independent says
which is nearer to the truth on this recording.

The correction takes 22 ms a VLP-32C sweep and 180 ms a VLS-128 one, on one core.

## The path the laser agrees on (2027-01-01)

How far the way driven over 2 s is off, on July 7 (VLP-32C), against a check that
lays one sweep on the other by trying every place around. Half the pairs are within
the first number, 90 % within the second; in brackets the range over resampled
stretches of 5 s. The mark was 2 and 6 cm on 0003 and 0004, and both meet it. Beside
it the path another program makes of the same drive. The path is the finished step's;
the check's points have their directions corrected (the section above), as the
pipeline's have.

| chunk | recorded path | laser's path | other program |
|---|---:|---:|---:|
| 0003, 64 pairs | 14.4 / 25.9 cm | 1.21 [0.76, 2.02] / 3.83 [2.97, 4.56] cm | 1.46 [1.31, 1.75] / 5.07 [3.56, 6.23] cm |
| 0004, 59 pairs | 8.7 / 25.4 cm | 1.14 [0.60, 1.67] / 2.70 [2.25, 3.67] cm | 1.14 [0.92, 1.82] / 3.52 [2.69, 4.60] cm |
| 0005, all 64 pairs | 11.9 / 140.9 cm | 1.84 [0.75, 18.95] / 140.6 [2.48, 141.0] cm | 2.03 [0.82, 13.47] / 141.0 [4.20, 141.2] cm |
| 0005, the 52 with a match | 7.0 / 24.3 cm | 1.31 [0.62, 2.34] / 6.89 [2.32, 18.95] cm | 1.26 [0.66, 4.15] / 6.91 [2.46, 13.47] cm |

The step as it was before "What bends a sweep" (below) came to 1.26 / 4.48 cm on 0003
and 1.21 / 3.17 on 0004. That step's path checked on points without the correction:

| chunk | recorded path | laser's path | other program |
|---|---:|---:|---:|
| 0003, 64 pairs | 13.7 / 25.4 cm | 1.97 [1.44, 2.81] / 5.31 [4.37, 8.18] cm | 1.83 [1.30, 2.80] / 5.67 [4.15, 6.78] cm |
| 0004, 59 pairs | 7.5 / 25.7 cm | 1.34 [1.02, 1.73] / 2.91 [2.51, 3.73] cm | 1.03 [0.73, 1.55] / 3.54 [2.23, 3.84] cm |
| 0005, all 64 pairs | 12.2 / 140.9 cm | 1.69 [1.30, 97.55] / 140.6 [2.27, 141.1] cm | 1.58 [0.82, 13.40] / 140.9 [3.94, 141.1] cm |
| 0005, the 49 with a match | 6.9 / 23.6 cm | 1.33 [1.03, 2.22] / 6.78 [2.04, 15.52] cm | 1.13 [0.66, 3.84] / 6.56 [2.00, 13.23] cm |

- **0003 on the two kinds of points differed by more than chance** in the half: 0.71 cm
  [0.36, 1.50] less on the corrected ones, pair by pair, for the earlier step. Its path
  is made from corrected points itself. Everything else was within the ranges.
- **0005** has 12 pairs (15 without the correction) where the check finds no match on
  any path and returns the edge of its range: the car passes a smooth wall there. The
  rule for "has a match" was written after seeing them. Against the other program
  these 12 are 2.2 / 8.9 cm off along the road, and the recorded path 27.9 / 44.4 cm.
- **Nov 24 (VLS-128), four chunks**: against 66 pairs 3 s apart measured independently,
  90 % are within 2.1 cm along, 1.9 sideways and 1.1 up. The earlier step had 1.3, 1.0
  and 0.8, which was the mark, so this is missed. Those pairs were measured on sweeps
  straightened with the recorded motion. By GICP's cost, each way on its own clouds, the
  new path fits better than the earlier one in 57 of the 66 and better than the pair
  itself in 39; in the 27 over the mark in 25 and 21. The path was made by that cost, so
  this isn't independent of it. The earlier step's path had standing places seen again
  under 5 cm apart in 89.4 / 90.2 / 88.5 / 90.4 %; not measured again.

**What bends a sweep.** In the earlier step five sweeps of Nov 24's 0002, about a second
apart, stood 5 to 20 cm off a second path made from planes, and the car would have had to
jump from 5.7 to 8.0 m/s. The recorded heading is the cause: once a second it falls up to
1° behind for 60 to 100 ms and then catches up. Step A straightens a sweep by that
motion, so the sweep is bent, and every sweep laid on it lands wrong. GICP's cost was
lower at the wrong place than at the second path's in all 21 pairs of those sweeps, so it
wasn't a bad start, and no weight on the pairs can mend it. The raw gyro shows no such
jump and agrees with the turning of the new path to 0.1 to 0.2 °/s. The second path
has the fault too, at other sweeps (8 to 10 m/s²).

Straightening by the path itself and repeating mends it, if a pose stands at the middle
of its sweep; at the end the error comes back larger every round. What moves the car
between the poses was compared on two stretches of 0002, three rounds each: misfit of
neighbouring sweeps (a scale, not true centimetres) and the largest change of speed over
0.1 s.

| | bump, 28.4 s | heading lags, 9 s |
|---|---:|---:|
| even motion | 24.4 cm, 11.0 m/s² | 20.1 cm, 6.1 m/s² |
| raw gyro, shift from the path | 27.1 cm, 19.4 m/s² | 20.2 cm, 5.9 m/s² |
| recorded or even motion, whichever fits better | 21.2 cm, 4.2 m/s² | 20.0 cm, 7.6 m/s² |

The gyro is out, though its axes, sign and time are right: turned by the recorded mounting
and into the car's axes, it follows the recorded path's turning over all of 0002 with a
correlation of 0.99 / 0.99 / 1.00 in roll, pitch and heading, slopes of 1.00 to 1.01 and
nothing across axes. Why it is worse on the bump isn't known.

The choice is made only where the recorded path has at least two poses within a sweep.
One pose per sweep says nothing about the motion inside. This was thought of after seeing
July 7, which has one: there the choice went to and fro 364 times in 674 sweeps, and by
chance it would 328 times. On Nov 24 42 and 46 % of the sweeps take even motion. 0001 and
0002 go to and fro 250 times (by chance 291, 271 to 310), 0005 and 0006 278 times (297,
277 to 316), so there the choice is hardly more than chance.

The largest change of speed over 0.1 s, in steps over 5 m/s² and over 1 g, about what
tyres hold on a dry road. Mark: none over 1 g.

| clip | worst | over 5 m/s² | over 1 g |
|---|---:|---:|---:|
| Nov 24 0001 | 4.1 m/s² | 0 | 0 |
| Nov 24 0002 | 8.7 | 13 | 0 |
| Nov 24 0005 | 3.9 | 0 | 0 |
| Nov 24 0006 | 3.1 | 0 | 0 |
| July 7 0003 | 23.0 (recorded path 33.2) | 60 (200) | 7 (49) |
| July 7 0004 | 8.6 (33.2) | 11 (89) | 0 (30) |
| July 7 0005 | 14.3 (49.4) | 60 (136) | 6 (42) |

- **Nov 24's worst step is what is left of the fault.** At 7.0 s of 0002 one sweep stands
  4 cm aside of its neighbours. The choice took the recorded motion there, and the recorded
  heading bends by 0.33° within that sweep.
- **July 7 misses it**, at six places: 0003 at 0.76 to 1.01, 14.4 and 15.4 to 15.5 s, 0005
  at 6.5 to 6.6, 12.8 to 12.9 and 25.2 to 25.3 s. One sweep stands 5 to 12 cm aside and
  the next ones are back. Ordinary error (0.6 cm along, 0.3 sideways, 0.5 up per sweep)
  would give no step over 1 g in three clips. The accelerometer never goes over 5 m/s².
  The cause is unproven. A wrong time would put a sweep aside along the way, in
  proportion to the speed: only 0005 at 6.5 s is along alone, by 22 ms at 2.8 m/s, and
  the stamps are even to 0.7 ms. Sideways or up is the larger part in 8 of 13, which a
  shaking mount would give, but the gyro shows no unusual turning there. An earlier run
  of 0003 with the choice had 5 over 1 g and 64 over 5, one without 7 and 59.
- **The second path** is more than 5 cm off the new one over 2 s in 34 ways of 0002 and 3
  of 0005. The new one has the lower cost in all 37 (again the cost it was made by).

**Two judges the path wasn't made with**, on the four Nov 24 clips. Spots: 0.5 m cells of
ground within 60 m whose height stays within 5 cm (10 to 90 %) over at least ten of every
third sweep. About 90 % is the ceiling. INS: way driven over 2 / 5 / 10 s against the
unit's speed added up, 90 % within. Mark: at most 1 point and 1 cm worse than the second
path; both met.

| clip | spots: recorded | second path | new path | INS: recorded | second path | new path |
|---|---:|---:|---:|---:|---:|---:|
| 0001 | 19.1 % | 89.0 % | 90.3 % | 9.8 / 15.9 / 13.7 cm | 3.6 / 6.9 / 12.3 cm | 3.6 / 6.9 / 12.0 cm |
| 0002 | 8.3 % | 90.1 % | 91.1 % | 34.0 / 68.1 / 56.5 cm | 9.8 / 25.9 / 47.6 cm | 9.3 / 22.5 / 46.1 cm |
| 0005 | 15.2 % | 88.5 % | 88.7 % | 7.2 / 9.4 / 9.8 cm | 7.2 / 9.1 / 8.2 cm | 6.4 / 9.1 / 9.1 cm |
| 0006 | 45.6 % | 90.4 % | 90.4 % | 6.8 / 9.8 / 7.7 cm | 2.7 / 4.4 / 4.1 cm | 2.8 / 4.8 / 4.3 cm |

**One clip through every later stage**: 0002 of Nov 24 on the recorded path, the second path
and the new one, from Step A to the refined labels; masks and the 3D detector's boxes are
the same ones in all three, the boxes carried over in our car's frame. Against the second
path, marks set beforehand:

| | recorded | second path | new path |
|---|---:|---:|---:|
| 21 parked vehicles, near end: box to outermost return | - | 3.0 cm | 3.3 cm |
| 23 parked vehicles, near side | - | 4.0 cm | 4.3 cm |
| the same for the 20 and 22 also on the recorded path | 9.0 / 10.0 cm | 3.2 / 4.2 cm | 3.5 / 4.3 cm |
| vehicle boxes over 1 m off their evidence | 20 of 4,036 | 22 of 4,030 | 16 of 4,038 |
| detector boxes of 0.5 or more without a vehicle | 1 | 1 | 1 |
| parked vehicles' returns to the nearest side, 25 sweeps | 26.6 cm | 17.9 cm | 17.3 cm |

- The outermost return is that of every standing return of the sweep within 0.6 m of the
  finished box, with other parked vehicles' left out. Mark: at most 1 cm worse than the
  second path. The differences to it are within chance (+0.3 cm [-1.2, +1.3] at the end,
  +0.3 [-0.8, +0.8] at the side); those to the recorded path aren't.
- The boxes off their evidence include vehicles beyond 54 m, where the 3D detector
  doesn't reach: 814, 819 and 828 of the boxes.
- The 25 sweeps are the five the earlier step had wrong and two on either side of each.
  Mark: nearer than with the second path, met over all of them together. The new path is
  nearer in 18 of them, and in four of the five themselves. Around the fifth (96 to
  100) the second path is, by 0.9 cm over the five sweeps: 30 % of the returns there are
  one car's, 15 m away. By vehicle the new one is nearer in 9 of 15.
- Tracks in one run only, none with a detector box: one car 98 m away on the second path;
  one car 122 m and two people 75 and 82 m away on the new one.

**How sure a pair says it is, was wrong.** Share of pairs 3 s apart, held back from the
graph, within three times what they claim, along / sideways / up; the mark was 90 %:

| | |
|---|---:|
| Nov 24 | 100 / 100 / 100 % |
| nuScenes 0061 | 94 / 100 / 100 % |
| nuScenes 1077 (17 pairs) | 88 / 88 / 88 % |
| July 7 (87 pairs) | 82 / 94 / 84 % |

Seven of July's are 0.6 to 1.8 m off, about 50 m apart, five of them starting in
the first 8 s of 0003. The path over the same 3 s is within 5.0 cm of the other
program's in 90 %, and never 50 cm off. Widening the claims by how far pairs disagree
with the path solved without them didn't help (0003: 2.18 / 6.10 cm) and was
dropped, and so was the output of an error per pose.

**Laying points on planes instead of GICP** was tried first and is out: 0003 came to
3.83 / 25.93 cm, and the result hung on how many points had to face a direction for it
to count as held.

**The graph's derivatives.** The first July 7 table is from the finished step. The figures
on how sure a pair is, on widening and on planes, and Nov 24's against pairs 3 s apart,
were measured with derivatives that left out how a pair's error turns what it is
applied to, and July's of them also before the directions were corrected. That put a
force on the path as a whole, and the loose tie to the recorded one gave way: the path
lay 1.2 m (nuScenes 0061), 1.4 m (July 7) and 0.5 m (1077) below the recorded one on
average, and 1 cm on Nov 24. With the right ones it is within 0.2 cm in height on
average. The way over 2 s changes by 0.05 cm at most in 90 % of the sweeps.

## VLS-128 centre LiDAR (`pano_lidar_cc_20261124_124947_2`, 2026-11-24)

The car's `lidar_cc` changed from a VLP-32C to a Velodyne VLS-128 on
2026-11-24 (`model: VLS128`, `rpm: 600` in wato_monorepo
`velodyne_lidar_config.yaml`). Measured on the raw clouds of that recording
(218 s, 2,102 clouds at ~9.6 Hz) for the `vls128` sensor profile:

- **Cloud**: organized 128 channels × 1,878 firings (240,384 points), ~214k
  finite (the rest NaN); ~177k of them (max 190k, 10 clouds sampled) inside
  BEVFusion's voxel box. A VLP-32C cloud is 32 × 912 = 29,184 points, 23.7k
  finite: 9× the finite points per cloud at half the rate.
- **Channels**: the median elevation of all 126 channels with enough returns in
  a cloud matches the driver's `VLS128.yaml` within 0.1°, −25.00° to +15.00°;
  `ring` ranks them by elevation. The step is non-linear: 91 of the 128 lie in
  ±5° at 0.110°, 3 in −25°..−15°.
- **Spin**: clockwise from above (azimuth falls along firing order).
- **Timing**: azimuth against per-point `time` gives 3601 °/s (600 rpm, a
  99.97 ms rotation), but each cloud holds 373° (103.6 ms) and clouds arrive
  every 103.81 ms (99.0–108.7), so consecutive clouds meet end to end. 103.81 ms
  / 1,878 firings = 55.28 µs a firing sequence.
- **Per-point `time`** is real, −0.103 to 0.000 s about the header stamp
  (`timestamp_first_packet: false`), unlike the VLP-32C's all-zero field.
  Deskew uses it (`time_source: point_time`); neither the azimuth synthesis nor
  `header_stamp_at` applies.
- **Returns**: range p50 23 m, p95 77 m, max 248 m; 1.84 % beyond 120 m
  (the profile's usable guard). Intensity 0–255 (p99 72).
- **BEVFusion input**: one cloud is about the ten VLP-32C clouds the `.wato`
  profile accumulates (~180k points) under the engine's 300k budget, and two
  (~353k) pass it, so `detection_3d.wato_vls128.yaml` feeds every 4th ring of
  five.

**Multi-frame verification needs CPD's voxel sampling** (2026-11-25, this
recording with MapAnything poses; three frames of chunk 0000,
proposal_generation's bank and kernel, the host busy). May 30's VLP-32C bank
at `aggregate_frames: 5` holds a median 134k points a frame (p90 173k).

| `aggregate_frames` | voxel | bank points | pair list | bank + verify |
|---|---|---:|---:|---:|
| 0 | – | 141–151k | 0.2–0.3 GiB | 0.3–1.2 s |
| 1 | – | 422–455k | 1.5–2.5 GiB | 2.3–5.9 s |
| 2 | – | 703–761k | 4.2–7.0 GiB | 6.2–20 s |
| 5 | – | 1.54–1.68M | 18.8–32.2 GiB | not run |
| 5 | 0.1 m | 661–700k | 1.5–1.9 GiB | 3.3–4.6 s |

Pooled whole at 5, proposals' first chunk swapped for 6 h on a 31 GB host
(VmPeak 46 GB) without finishing. CPD's code voxel-samples its pooled cloud
to 0.1 m before DBSCAN (`verification.aggregate_voxel_m`, applied to the
neighbours' returns): 100 hypotheses verified 27 alone, 26 pooled at 2 whole
and at 5 sampled; at 1 and 2 frames sampling changed one verdict against
pooling whole. On May 30 (8 frames of chunks 0002 and 0005, 136 hypotheses)
sampling changes no verdict and takes 0.1–0.2 s a frame against 0.7–1.0 s.
Times and pair lists are of the kernel of that day; the one since 2027-01-01
stores no pairs (`docs/proposal_generation_measurements.md`, "Clustering without
the pair list").

**VLS-128 ground** (2026-11-25). The profile had the VLP-32C rig's
Patchwork++ values, which are the car's `params.yaml` with a hardcoded
`sensor_height`. Patchwork++ v1.0.4 (pypatchworkpp, the image's pin) ran on
80 consecutive raw clouds each of chunks 0003 and 0005 in the sensor frame,
one instance per set as in deskew. There is no ground truth, so these are
physical proxies:
- *elevated*: share of ground points ≥ 0.3 m above the lowest return of their
  1 m cell (cells with ≥ 5 returns).
- *steep*: share of ground points whose 16-neighbour PCA normal is steeper
  than 60°.
- *missed*: share of returns in flat cells (all within 0.15 m) that were left
  non-ground.

Each cell reads chunk 0003 / chunk 0005; scripts and images are in
`data/artifacts/eval_runs/2026-11-25_size_gate/patchwork/`.

| Set | elevated 12–30 m | elevated 30–60 m | steep 12–30 m | missed < 12 m | missed 12–30 m |
|---|---|---|---|---|---|
| VLP-32C rig (`uprightness_thr` 0.101) | 0.040 / 0.035 | 0.041 / 0.073 | 0.121 / 0.121 | 0.009 / 0.013 | 0.008 / 0.008 |
| same, `uprightness_thr` 0.707 | 0.018 / 0.020 | 0.014 / 0.040 | 0.096 / 0.107 | 0.009 / 0.013 | 0.012 / 0.009 |
| same, `sensor_height` 2.11 | identical to the first row | | | | |
| Patchwork++ v1.0.4 defaults (`sensor_height` 2.11) | 0.008 / 0.017 | 0.010 / 0.030 | 0.076 / 0.083 | 0.041 / 0.025 | 0.018 / 0.012 |
| **Patchwork `ouster128.yaml` (shipped)** | **0.011 / 0.018** | **0.010 / 0.031** | **0.084 / 0.090** | **0.008 / 0.014** | **0.013 / 0.010** |

- **`uprightness_thr` 0.101 is what lets walls through.** It accepts a patch
  tilted up to 84° as upright. Past Patchwork++'s first four rings there is no
  height check, so building faces, poles and roof slabs up to 5 m over the
  road were ground (`patchwork/bev_000*.png`: red, side view). Every Patchwork
  config uses 0.707 (45°).
- **`sensor_height` only seeds the first scan.** A-GLE replaces it with the
  first zone's mean ground height after one scan
  (`update_elevation_thr`). The mount is 2.11 m (`ego_T_lidar` z over
  `base_footprint`, as the car's node reads from TF), not 1.8.
- **Shipped: the Patchwork authors' 128-beam config.** These are the
  `ouster128.yaml` values where Patchwork++ has the parameter: `th_seeds` 0.3,
  `th_dist` 0.125, 2.7–80 m, `uprightness_thr` 0.707,
  `adaptive_seed_selection_margin` −1.1. Patchwork++ v1.0.4's defaults cover
  the vertical-plane pass it added (`th_seeds_v` 0.25, `th_dist_v` 0.1).
- **Not the library defaults.** Patchwork++'s own defaults (HDL-64E) remove
  slightly more false ground but leave 2.5–4 % of flat road inside 12 m
  non-ground, against ~1 % now.
- **RNR stays off.** Its intensity threshold (0.2) is KITTI's 0–1
  reflectance; this scanner reports 0–226.
- **Flat elevated planes remain ground under every set.** Past the rings of
  interest Patchwork++ has no elevation test. The ground grid uses the first
  zone only (now 12.36 m), so they stay out of it.

**Sweep counts are times now.** Step F's `frac_persistent` window was 20
sweeps (1 s on the 20 Hz rigs, 2.1 s on this one). It is now
`motion_proposals.persistence_max_s` 1.0, converted with the chunk's sweep
rate as the dynamic filter's `persistence_max_s` is. Every 20 Hz bag here
measures 19.8–20.0 Hz, so 20 sweeps as before; this recording measures
9.63 Hz, so 10.

**Not tuned:** voxel size, dynamic filter and motion-proposal values are the
VLP-32C rig's, and no stage's accuracy is measured on this sensor (no ground
truth). The eidos LISO pass on this recording did not track
(61 `liso/odometry` poses for 2,102 clouds), so it was first run on
2026-11-25 with poses from eidos' MapAnything camera + IMU + GPS graph, its
keyframe poses (~0.5 s apart) densified with INS attitude and velocity
between them.

## Step B: keeping static structure out of the dynamic cloud

Measured on WATO `may_30_ring_road_test_5_2`. With plain carving, chunk 0000's
dynamic cloud was 3.2M points against 6.5M static, 27–31 % of non-ground points
on every scanner. 80 % of those points sat in voxels hit across ≥ 2 s, 97.6 %
lay within 0.5 m of a static-map point, and the median dynamic voxel had 96
traversals to 1 hit. Canopies, façades and edges dominated.

Scored with `compare_seg_dynamic.py --save-reference` / `--reference`, against
sets frozen from the run before these changes:

- **Persistent static:** dynamic points in voxels with dynamic hits across
  ≥ 5 s. Share still dynamic; lower is better.
- **Movers:** points of Step F tracks with `motion_score` > 2, `frac_persistent`
  < 0.3, `track_life` ≥ 5, ≥ 20 points (11 tracks on chunk 0000: five cars, a
  pedestrian...). Share kept; higher is better. These tracks were seeded by the
  old classifier, so the set leans towards what it already flagged.

| Chunk 0000 | dynamic pts | % of before | persistent static | movers |
|---|---|---|---|---|
| Before (clamped, no shield) | 3.20M | 100 | 100 % | 73.5 % |
| Clamp removed | 2.21M | 69.0 | 36.8 % | 79.5 % |
| Shield, same sweep | 1.74M | 54.5 | 47.4 % | 72.9 % |
| Shield, same frame | 1.63M | 50.9 | 44.0 % | 72.6 % |
| Shield, ±250 ms | 1.07M | 33.6 | 26.0 % | 71.2 % |
| **Same-frame shield + no clamp** | **886k** | **27.7** | **8.5 %** | **78.1 %** |
| + cluster ≥ 5 | 440k | 13.8 | 4.4 % | 77.3 % |
| **+ cluster ≥ 5 + persistence 0.5 s (default)** | **316k** | **9.9** | **2.2 %** | **76.9 %** |

Across chunks: 0002 is the busiest (59 mover tracks), 0004 the worst leak (79 %
of its dynamic cloud persistent).

| Chunk | Movers before | Shield + no clamp (size / persistent / movers) | + filter (size / persistent / movers) |
|---|---|---|---|
| 0000 | 73.5 % | 27.7 % / 8.5 % / 78.1 % | 9.9 % / 2.2 % / 76.9 % |
| 0002 | 71.6 % | 40.9 % / 21.8 % / 74.7 % | 17.1 % / 5.2 % / 73.5 % |
| 0004 | 67.9 % | 29.6 % / 11.7 % / 74.8 % | 8.9 % / 2.0 % / 71.5 % |

Both kernel changes are needed. Clamp removal alone leaves 60.0 % persistent on
0002 and 37.9 % on 0004; the shield alone leaves 47.3 % and 40.0 %, and costs
~0.5–0.9 points of movers. A voxel's clamped log-odds reflects only its last ~23
observations: processing chunk 0000's sweeps in timestamp rather than `sweep_id`
order (52 swaps) changed 386 sweeps' masks.

The shield adds ~15 % to ray casting: 184.9 s → 212.1 s for 400 sweeps of chunk
0000, run alone, two alternating runs each.

End to end on chunk 0000: static points 6.5M → 10.1M. Step F's clusters fall from
99,072 to 48,775 and its moving clusters from 2,175 to 1,378, with nothing lost
outright: of the frozen mover points, 98.8 % still carry a source bit, 98.1 % are
clustered and 84.6 % sit in a moving cluster. Six of the seven car-sized tracks
still pass the mover criteria. Small movers pay: the pedestrian's track fragments
(95.1 % clustered, 45.4 % in moving clusters, median `motion_score` 0.34).

**Filter thresholds** (cluster ≥ 5, on the three chunks):

- `persistence_max_s`: 0.5 s is 30 sweeps at this rig's 60 sweeps/s. 20 sweeps
  falls off a cliff (movers −8.5 / −4.6 / −6.2 points); 40 sweeps gains
  +0.3 / +0.3 / +1.1 points of movers for +0.5 / +2.3 / +0.7 of persistent.
- `min_cluster_pts`: 8 instead of 5 trims the cloud a further ~1–2 points for
  −0.2 / −0.2 / −0.6 points of movers. 5 matches Step F's `min_cluster_pts`.

**Rejected:**

- **Re-calibrating, or a grid per scanner.** `lidar_cc` alone keeps 23.7 % of its
  non-ground points dynamic, against 26.7 % with all three: cross-scanner carving
  is ~11 % of the leak.
- **Wider shield.** ±250 ms costs movers (71.2 % against 72.6 % for one frame,
  with the clamp on), likely by shielding a mover's own recent trail.
- **DUFOMap's "void once" rule on top of the shield.** Ever-carved voxels flood:
  235 % of the old cloud at k = 1, 199 % at k = 3. A single clean pass isn't
  motion evidence here. The paper's stricter void test (all 26 neighbours
  observed in the scan) was not tried.
- **Ground-height veto.** At 0.25 m it costs 3.1–3.7 points of movers for 0.8–1.5
  points of persistent, and would need Step C before the masks are written.
- **Hit-span gate** (drop voxels with dynamic hits across ≥ T). Traffic reuses
  voxels, so movers fall with it: at T = 3 s, 65.4 % / 53.8 % / 58.9 % kept.
- A **velocity gate**, a **translating-cluster rescue** of persistent points and
  a **coherence gate** all tested worse on the old fusion's candidates: per-sweep
  visibility drifts a cluster's centroid as the ego passes structure, faking
  velocity, and distant movers don't cluster on sparse LiDAR.

Not measured: anything beyond this one WATO bag. No nuScenes data was available,
so the filter defaults are unvalidated on `hdl32e`.

## Step E — IWU (nuScenes scene-0061)

One 19 s chunk, 191k map points, 77 sampled sweeps, 9 s runtime. Measured
before the Step B changes above; re-measure.

- The paper-literal rule (single-pixel seen-through test, nearest-only
  reinforcement) evicted 54 % of an AW-static map: ring gaps and origin error
  read as "seen through".
- The windowed hybrid rule evicts 7.0 %, and eviction is 2.0× more likely within
  0.5 m of the dynamic cloud than elsewhere (the only precision proxy available
  without labels).

## Step F — motion proposals (same scene, 382 sweeps, 47 s)

Measured before the Step B changes above; re-measure.

- 5.4 % of points carry a bit; 21.6k clusters (57/frame), 404 with
  `motion_score > 1`, 12 box-filled tracks.
- On-static leakage above chance, against the IWU-refined map
  (`compare_seg_dynamic --proposals`): IWU_EVICTED +20.6, BOX_FILL +21.4, moving
  clusters +25.6, SEG_DYNAMIC +31.2, AW_DYNAMIC +64.1,
  AW_AMBIGUOUS +72.7 pts. The leakage comes from the AW bits, so downstream
  should weight clusters by `n_sources`, `frac_persistent` and `motion_score`
  rather than trust any bit alone.
- **BOX_FILL's `frac_persistent < 0.5` condition.** Size-normalised displacement
  alone is fooled by a thin wall fragment whose visible window slides further
  than it is long: a 1.6×0.1 m fragment drifted 3 m with `frac_persistent` 1.0,
  while the clear movers sat at ≤ 0.11. The cost: a pedestrian-sized track at
  0.52 went unfilled (its row keeps its `motion_score`).

## Step F against ground truth (nuScenes scene-0061)

`scripts/eval_motion_proposals.py`, default config, 37 annotated instants
(every keyframe sweep matched at 0 ms). A non-ground point is moving iff it is
inside an annotated box whose object moves faster than 0.5 m/s at that instant
(`wato_common.eval.motion.instant_speeds`); 8,785 such points, mostly cars
(6,860) and pedestrians (1,788).

| Verdict | IoU_MOS | Recall | Precision |
|---|---|---|---|
| AW_DYNAMIC | 0.27 | 0.52 | 0.35 |
| AW_AMBIGUOUS | 0.01 | 0.01 | 0.01 |
| IWU_EVICTED | 0.31 | 0.48 | 0.47 |
| SEG_DYNAMIC | 0.29 | 0.32 | 0.73 |
| UNMAPPED | 0.21 | 0.38 | 0.33 |
| any bit | 0.25 | 0.78 | 0.27 |
| clustered | 0.35 | 0.77 | 0.39 |
| clusters with motion_score > 1 | 0.22 | 0.23 | 0.93 |
| gated (+ n_sources ≥ 2, frac_persistent < 0.5) | 0.22 | 0.22 | 0.94 |
| BOX_FILL | 0.22 | 0.22 | 0.94 |
| `dynamic_mask` (Step B) | 0.24 | 0.32 | 0.49 |

Gated recall: 0.25 on cars, 0.12 on pedestrians, 0 on the one moving truck;
0.23 / 0.25 / 0 / 0 by range band (0–15 / 15–30 / 30–50 / 50+ m).

- **The candidates are fine; the motion test drops most movers.** Clustering
  keeps 77% of moving points, motion_score > 1 keeps 23%. The other two gates
  cost almost nothing.
- **Why:** of the 4,754 moving points in clusters scored ≤ 1 (161 clusters,
  point-weighted medians), the track lasted 4 frames (p25 1) and the object
  really moved 0.41 m in that time (GT speed × duration), against a cluster
  whose longest side was 3.5 m (p75 8 m: clusters merge neighbours).
  "Further than its own size" can't pass on a 0.2 s track. 58% of those
  points' clusters did move ≥ 0.5 m net. 80% of them are on cars.
- What passes is precise (0.94): the gated rows are a clean seed.

One scene with 5 moving cars and 42 moving pedestrians; WATO not measured
against ground truth yet.
