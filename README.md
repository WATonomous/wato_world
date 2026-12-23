# wato_world

Dockerized offline 3D auto-labeling pipeline for the WATonomous car (EVE):
rosbags (cameras + LiDAR + ego pose) in, 3D box tracks with class labels out.

The `wato` profile selects all eight top panoramic cameras and only `lidar_cc`.
BEVFusion uses the native eight-view export of the shared camera encoder.
Its matched detections retain the motion/lifted box and evidence; confident,
point-supported unmatched detections can add objects. Sensor audits, model
export and rerun instructions: [sensor setup](docs/sensor_setup.md).

## Architecture

Modules communicate only through artifacts on disk (`data/artifacts/`). No in-process imports across component boundaries.

```mermaid
flowchart TD
    BAG[/"rosbags\ncameras · LiDAR · ego pose"/]

    subgraph ingest["ingest  ·  CPU"]
        I["decode sensor streams\nbag_meta · calibration · chunks\ncamera_frames · lidar_sweeps\nposes · frame_index"]
    end

    subgraph lidar_prep["lidar_preprocessing  ·  CPU"]
        LP["motion compensation\nstatic / dynamic split\nground height grid\nUniLiPs IWU · motion proposals"]
    end

    subgraph perception_2d["perception_2d  ·  GPU"]
        P2["YOLO26, GroundingDINO or SAM 3 detector\n(or an ensemble)\nSAM2 video tracker\nDepth Anything V2\n(optional DINOv2 embeddings)\n(optional Florence-2 discovery)"]
    end

    subgraph semantic_lifting["semantic_lifting  ·  CPU"]
        SL["UniLiPs Eq.1 occlusion test\ncross-camera vote accumulation\nper-point instance labels"]
    end

    subgraph detection_3d["detection_3d  ·  GPU"]
        DET["BEVFusion\n8 top cameras + lidar_cc\nsupplemental detections"]
    end

    subgraph proposal_gen["proposal_generation  ·  CPU"]
        PG["Step F clusters + lifted-instance boxes\nfusion on shared points\n(later: Segment-Lift-Fit, LiDAR detector)"]
    end

    subgraph tracking["tracking  ·  CPU"]
        TR["3D Kalman filter over fused boxes\nlinked across chunks\n(optional DINOv2 ReID)"]
    end

    subgraph label_ref["label_refinement  ·  GPU"]
        LR["multimodal LabelFormer\nbootstrap → learned refinement"]
    end

    subgraph ovd["open_vocab_discovery  ·  GPU"]
        OV["rare-class discovery branch"]
    end

    subgraph student["student_training  ·  GPU"]
        ST["BEVFusion / TransFusion\nstudent detector training"]
    end

    BAG --> ingest
    ingest -- "frame_index · images · poses\ncalibration" --> perception_2d
    ingest -- "lidar_sweeps · poses" --> lidar_prep
    lidar_prep -- "world sweeps · dynamic masks" --> perception_2d
    lidar_prep -- "world sweeps" --> semantic_lifting
    ingest -- "images · calibration · poses" --> detection_3d
    lidar_prep -- "lidar_cc world sweeps" --> detection_3d
    perception_2d -- "masks_2d · depth_2d · tracklets_2d" --> semantic_lifting
    semantic_lifting -- "lifted_labels" --> proposal_gen
    lidar_prep -- "world sweeps · ground grid\nmotion proposals" --> proposal_gen
    detection_3d -- "detections_3d\nmatched provenance · new objects" --> proposal_gen
    proposal_gen -- "3D proposals" --> tracking
    tracking -- "3D tracks" --> label_ref
    tracking -- "rare-class track candidates" --> ovd
    label_ref -- "refined labels" --> student
    ovd -- "rare-class labels" --> student
```

`frame_index.parquet` (written by **ingest**) aligns every LiDAR sweep with the
nearest image per camera; consumers read it as one entry per image through
`wato_common.artifacts.frame_index`. Every pose is looked up from
`poses.parquet` through `wato_common.pose_lookup` at the timestamp of the data
being placed — a point, a sweep, a camera frame — and honours ingest's verdict
on which stretches of the pose stream are trustworthy.

**ingest**, **lidar_preprocessing** and **perception_2d** are implemented end-to-end (and
**semantic_lifting**'s core lifting algorithm); **proposal_generation** has its first
sources (Step F clusters, lifted-instance boxes, fusion). The remaining components are stubs.

## Layout

```
wato_world/
├── watod                    # entrypoint (mirrors wato_monorepo/watod)
├── watod-config.sh          # user-editable defaults
├── watod_scripts/           # helpers invoked by watod
├── src/                         # one Python package per pipeline component
│   ├── common/                  # shared lib: artifact formats, schemas, geometry, poses, tracking
│   ├── ingest/
│   ├── lidar_preprocessing/
│   ├── perception_2d/
│   ├── semantic_lifting/
│   ├── proposal_generation/
│   ├── tracking/
│   ├── label_refinement/
│   ├── open_vocab_discovery/
│   └── student_training/
├── docker/                      # one Dockerfile per component + base + template
├── modules/                     # docker-compose.{yaml,dev,gpu}.yaml
├── config/                      # prompts.yaml; pipeline.yaml (stub components)
├── docs/                        # measurements, bag survey, design notes
└── data/                        # bind-mounted into containers (git-ignored)
```

## Quickstart

```bash
# 1. Put local overrides in a local config file like watod-config.local.sh and make sure it is git-ignored.

# 2. Symlink watod into your PATH (one-time).
./watod install

# 3. Build the active component images.
watod build

# 4. Bring up the active components.
watod up

# 5. Run a component on a bag under data/bags/. Example:
watod run ingest /data/bags/my_bag
# ...or every stage in order, each skipping work already done:
watod pipeline --bag /data/bags/my_bag [--profile wato] [--force tracking]

# 6. Open a dev shell in an active dev container with source bind-mounted.
# First set ACTIVE_MODULES="perception_2d:dev" in watod-config.local.sh, then:
watod build
watod up
watod -t perception_2d_dev
> pytest /ws/src/perception_2d/tests

# 7. Tear everything down.
watod down all
```

## Components

| Component | Purpose | Image base | GPU |
|---|---|---|---|
| `ingest` | Decode rosbag → frames + lidar + poses + frame_index | CPU | no |
| `perception_2d` | YOLO26, GroundingDINO or SAM 3 detector, or an ensemble (WATO: SAM 3) + SAM2 video tracker + Depth Anything V2 (optional DINOv2 embeddings, Florence-2 discovery) | CUDA | yes |
| `semantic_lifting` | Occlusion-aware 2D→3D label lifting (UniLiPs Eq.1) | CPU | no |
| `lidar_preprocessing` | Motion comp, static/dynamic split, ground grid, UniLiPs IWU, recall-oriented motion proposals | CPU | no |
| `proposal_generation` | Boxes from Step F clusters + lifted instances, fused per object (SLF, LiDAR detector later) | CPU | no |
| `tracking` | 3D Kalman over fused boxes, linked across chunks (optional DINOv2 appearance ReID, off by default) | CPU | no |
| `label_refinement` | Multimodal LabelFormer (bootstrap → learned) | CUDA | yes |
| `open_vocab_discovery` | Rare-class discovery branch | CUDA | yes |
| `student_training` | BEVFusion / TransFusion student training | CUDA | yes |

Each component's Python package lives at `src/<component>/src/wato_<component>/`
and is pip-installed editable inside the container.

## Storage

- **Artifact store**: `data/artifacts/` bind-mounted at `/data/artifacts`
  (`ARTIFACT_ROOT_URI`). One layout for every component:
  `raw/<bag_id>/...` and `raw/<bag_id>/chunks/<chunk_id>/...`, built by
  `wato_common.artifact_store`. Local filesystems only — `local_path` refuses
  remote URIs.
- **Artifact formats**: every artifact one component writes and another reads
  has one module in `wato_common.artifacts` (calibration, frame_index,
  lidar_sweeps, motion_proposals, ground, masklets, depth, lifted_labels,
  proposals) holding both its write and
  read halves, round-trip tested in `src/common/tests`. Consumer images install
  only `src/common` and their own package, so a reader can't live in the
  producer's package.
- **Metadata index**: artifact files themselves. Components write Parquet indexes,
  JSON manifests, and quality reports under `data/artifacts/`; no database
  service is required for the current pipeline.
- **Versioning**: none in the paths — a re-run overwrites. What produced an
  artifact (git commit, lockfile, model revisions, config, input hashes) is in
  the chunk's manifest (`wato_common.manifest`; CLAUDE.md "Provenance").

### Reusing outputs

A stage skips a chunk whose outputs exist only when it would make them from the
same settings and inputs. Otherwise it stops, names what changed and gives the
command that remakes them (`wato_common.made_from`).

- **Compared**: the parsed config, each input file's content, and which run made
  each upstream output. A comment, a setting that can't change the output
  (workers, device) and one inside a switched-off block don't count, and
  neither does an upstream stage rewriting its own manifest.
- **Not compared**: code. After a code change, `--force` the stage.
- **Outputs from before this was recorded** say nothing about how they were
  made, so the run stops at them too. If they were made with this profile, keep
  them by recording so once:

  ```bash
  watod pipeline --bag <bag> --profile <profile> --accept-existing
  ```

  It computes nothing. It refuses outputs whose old manifest contradicts it (an
  input file that has changed since, or another detector), and warns where a
  config file has been edited since.

## Configuration

- `watod-config.sh` — committed defaults (active components, GPU flag, registry).
- `watod-config.local.sh` — optional, git-ignored, sourced after the main
  config. Use it to override per-host values.
- `modules/.env` — auto-generated by `watod_scripts/watod-setup-env.sh`
  on every `watod` invocation. Never edit by hand.

## Development

```bash
# Lint/format locally.
pip install pre-commit && pre-commit install
pre-commit run --all-files

# Run src/common's tests, then a component's, inside its dev container.
watod test ingest
```

## Roadmap

Proposal generation (LiDAR-only first, then Segment-Lift-Fit) → tracking →
bootstrap label refinement (geometric) for the first auto-labels → learned
label refinement, open-vocabulary discovery, student training.
