# WATO sensor selection and BEVFusion influence

## Current profiles

`--profile wato` selects exactly eight top cameras (`PANO_NN`, `PANO_NE`,
`PANO_EE`, `PANO_SE`, `PANO_SS`, `PANO_SW`, `PANO_WW`, `PANO_NW`) and
`/lidar_cc/velodyne_points`. Lower cameras, corner LiDARs and merged clouds
are excluded. The pose source is `/world_modeling/liso/odometry_incremental`.
`wato_no_lidar_nw` is a compatibility alias with the same selection.
The legacy `wato_6cam` ingest profile explicitly selects six cameras for
recordings that lack EE/WW; it does not satisfy the eight-camera contract.

`--profile wato_vls128` is `wato` for recordings from 2026-11-24, whose
`lidar_cc` is a Velodyne VLS-128 (128 rings, 10 Hz, ~240k points a cloud;
cameras 20 Hz). Ingest and every stage without a `.wato_vls128.yaml` use their
`.wato` config; the two that differ are lidar_preprocessing (`sensor_model`
profile `vls128`) and detection_3d (`past_sweeps: 0`, below). The rig's
`/tf_static` from that day on already holds `calibration_rotfix_v2` (each
camera's rotation relative to `lidar_cc` differs from May 30's by exactly v2's
angle, 3.347° vs 3.346° on NN ... 0° on WW, and `lidar_cc` itself moved
2.23°), so ingest freezes the bag's calibration and `--calibration` v2 would
apply it twice.

BEVFusion uses the same eight cameras, their individual calibration and
image-time poses, and only centre-LiDAR points. Up to nine earlier `lidar_cc`
sweeps within 0.5 s accompany the current sweep (none with the VLS-128: one
sweep is ~177k points inside the voxel box, ten VLP-32C sweeps ~180k, the
engine's budget 300k, and a second sweep would be cut in array order, an
angular sector of it; the car feeds one sweep too). Frames missing a required
camera within 200 ms are skipped, with the camera IDs recorded.

The eight-camera export specializes the shared encoder's input/output shapes
and five Reshape targets; learned tensors and quantization scales are
unchanged. Camera geometry, depth, normalization and BEV pooling run with
eight views in one native pass. The other four graphs are unchanged.
The source and exported camera-backbone SHA256 values are respectively
`9d08cd562600fa73d1131d65b60c20645c6f2781338cd232185a1b235aae46da` and
`2fb57dd27265ffb9582e8e6076c426cb8136e5f44040f50869a7d8716fbda411`.
See [export instructions](../src/detection_3d/README.md#eight-camera-export).

## VLS-128 extrinsics, 2026-11-24 recording (2026-11-25)

`pano_lidar_cc_20261124_124947_2` records wato_monorepo PR #629's `lidar_cc`
(yaw −45.74°, fitted to vehicle motion) and the rotfix-v2 cameras. Two checks
on the run with MapAnything poses (`pipeline_runs/nov24_mapanything/cal/`):

- **LiDAR against the cameras**: the camera-independent-object containment
  test (`contain.py`, after May 30's `objcheck8.py`): lidar_mos clusters and
  BEVFusion vehicles (score ≥ 0.5) projected into perception_2d's masks,
  ~16k views. A `lidar_cc` rotation about the ego axes, about the sensor:
  best roll −0.375°, pitch +0.25°, yaw 0° (2 s block bootstrap: roll −0.5 to
  −0.25, pitch +0.25 to +0.375, yaw 0); a LiDAR time offset scores best at
  0 ms (15 ms steps).
- **LiDAR against the poses** (`crisp.py`, Levinson & Thrun 2010's
  static-scene consistency): 120 sweep pairs 0.5 s apart, point-to-plane
  residual: yaw 0.0° and pitch +0.2° (both sharp); roll −1.2° (shallow, 4%
  below roll 0: only turns observe it). The camera fit's roll/pitch lowers the
  residual from 4.20 to ~3.94 cm.

Per-camera optical rotations (tilt, pan, roll about the camera's x, y, z),
with the LiDAR fix applied, fitted on the even chunks (joint grids, iterated
until the best was inside the grid) and scored on the odd chunks (held out):

| camera | tilt / pan / roll (°) | held-out containment: bag → LiDAR fix → + camera |
|---|---|---|
| `PANO_NN` | 0 / −0.25 / −0.75 | 0.813 → 0.840 → 0.878 |
| `PANO_NE` | −1.0 / −0.25 / +1.0 | 0.683 → 0.667 → 0.885 |
| `PANO_EE` | −0.25 / −0.25 / −0.25 | 0.858 → 0.829 → 0.883 |
| `PANO_SE` | +1.0 / 0 / +1.0 | 0.655 → 0.743 → 0.912 |
| `PANO_SS` | −0.25 / 0 / +0.25 | 0.876 → 0.887 → 0.885 |
| `PANO_SW` | +0.25 / 0 / 0 | 0.787 → 0.789 → 0.791 |
| `PANO_WW` | −0.25 / −1.25 / −2.25 | 0.625 → 0.606 → 0.810 |
| `PANO_NW` | −0.25 / 0 / −0.25 | 0.679 → 0.816 → 0.867 |

All held-out views: 0.767 → 0.873 (+0.107, 95% +0.100 to +0.114); views
≥ 0.8 inside a mask 55% → 79%; lidar_mos objects alone (no camera in them)
0.713 → 0.788; beyond 40 m 0.679 → 0.838. The file
(`cal/calibration_vls128_v1.json`) enters an ingested bag through
`ingest freeze-calibration --from-file`, then `lidar_preprocessing --force`,
`perception_2d depth`, `detection_3d --force` and everything after. It is
fitted on one 218 s recording; the car's URDF still holds the recorded values.

## Existing July bag artifacts

The existing `sensors_2026_07_07_23_01_24_2_with_eidos_mcap` output directory
has **not** been regenerated under this sensor policy. Its ingest manifest
and calibration record eight top cameras plus `lidar_cc` and `lidar_ne`.
Its earlier BEVFusion run used six cameras, omitting EE/WW, with centre-LiDAR
points only. Changing YAML does not change these saved outputs.

On chunk 0000 before this change, 4,814 of 8,608 fused proposals included a
BEVFusion detection and took its geometry; 1,223 were detector-only. Only
eight of those detector-only rows reached score 0.6. These counts describe
the old run and policy, rather than quality estimates or predictions for
eight-camera inference.

## Supplemental detector policy

Motion clusters and camera-lifted instances are produced before reading
BEVFusion proposals. Detection priors do not feed motion classification,
depth, mask tracking, lifting or lifted support refinement.

- Matched detections add source provenance, and their own box, directed
  heading, velocity and score beside the object's (`det_*` columns). The
  object's box, class, score, point count and camera support remain unchanged.
- Matched detector scores do not make weak independent evidence strong.
  Detector and camera lifting are never counted as two independent sources.
- Unmatched detections add recall only at score ≥ 0.6 and with at least five
  current-frame non-ground points. These are the existing detector birth
  confidence and lifted support minimum, not calibrated WATO thresholds.
- Duplicate suppression and track association give motion/lifted observations
  priority over detector-only additions, including weak independent boxes.
- Raw detector boxes and each source's proposals remain available for
  separate evaluation. Refinement still uses the resulting tracks, masks and
  observed points, so detector-only additions can create new label tracks.

This bounds detector influence without claiming accuracy gains. WATO ground
truth evaluation and a frozen-input enabled/disabled comparison remain
necessary to quantify the eight-view detector's added recall and false positives.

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

Machine-readable report:
`data/artifacts/eval_runs/bevfusion_8cam_cc_inputs.json` (local, untracked).
Reproduce inside the detection image after ingest and LiDAR preprocessing:

```bash
python3 /ws/src/detection_3d/scripts/audit_inputs.py \
  --bag sensors_2026_07_07_23_01_24_2_with_eidos_mcap \
  --config /ws/src/detection_3d/config/detection_3d.wato.yaml \
  --frames 3 --ablate-cameras \
  --out /data/artifacts/eval_runs/bevfusion_8cam_cc_inputs.json
```

## Regenerating saved labels

Ingest rejects reuse when completed chunks contain different camera/LiDAR
topics. Detection rejects reuse when its resolved inference configuration
differs or is absent from an older manifest. Rebuild the changed components
before using deploy images; development services bind the current sources.
Sensor changes require ingest and every downstream stage to rerun:

```bash
./watod pipeline \
  --bag /data/bags/sensors_2026_07_07-23_01_24_2_with_eidos.mcap \
  --profile wato --force ingest
```

Use a new `--bag-id` if the old output set must remain available. A full bag
relabeling run was not part of the GPU input audit above.
