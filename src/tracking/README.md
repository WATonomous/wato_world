# tracking

Tracks over proposal_generation's fused boxes, one chunk at a time, linked
across the spans neighbouring chunks share into the bag's tracks, and what
each track is: its class, and whether it is parked or moving. CPU only.
Appearance ReID from perception_2d's DINOv2 descriptors is built in and off
by default ("Appearance"). Measurements: `docs/tracking_measurements.md`.

## How a track is made

Per chunk, every frame with fused rows (`proposals.fused`) is one tracker
step; then the chunks' tracks are linked and judged:

- **Detections.** A fused row is a detection. It is *strong* when two sources
  agree on it (a lidar_mos + lifted pair), its lifted box has confidence ≥
  0.5 and ≥ 20 retained original seed points, or it is detector-only with
  score ≥ 0.5 (ByteTrack's high-score split).
  A detector box agreeing with a lifted one is not two sources: both rest on
  the cameras. A matched detector never promotes weak independent evidence
  to strong. A box backed only by the detector starts a track only when it
  scores ≥ 0.6 (ByteTrack's new-track threshold); below that it can only
  extend a track. Scan-cluster additions supply
  geometry, not camera evidence. Legacy proposals without the separate seed
  count use their original total labeled count. Its lifted member's instance id (SAM2's identity across
  frames) is its key. It is *confident* when LiDAR evidence backs it: a
  lidar_mos member, a lifted member proposal_generation verified against a
  distinct LiDAR segment (`lidar_verified`), or a detector-only box scored to
  start a track. It is *confirming* when, in addition, the lifted member's
  mask shows the thing its box is on (`mask_agrees`): only `confirmation`
  counts these.
- **Duplicates.** Before association, each frame's boxes go through
  CenterPoint's circle NMS: a box within 2 m of a higher-ranked car box (3.46 m
  truck, 3.16 m bus) is dropped. Motion/lifted boxes rank before detector-only
  additions; within each tier, strong first, then by LiDAR points. A
  second box on one object, about 1 m beside the box its track takes and not
  overlapping it, would otherwise start a second track. Pedestrians and
  two-wheelers aren't suppressed (CenterPoint's pedestrian radius removed real
  neighbours on nuScenes), nor class-less boxes.
- **Association** is `wato_common.tracking`'s constant-velocity Kalman filter,
  which Step F scores motion with, with SimpleTrack's cost: 1 − GIoU (3D),
  matched by the Hungarian method if GIoU > −0.5. GIoU, unlike IoU, still
  ranks a one-sided sliver beside its track's whole box. Tracking adds three
  cues: motion/lifted detections match before detector-only additions, with
  strong before weak within each tier (SimpleTrack); a box with the
  track's last key costs less; and such a box is held only to a 2 m centre
  distance, since a one-sided box's overlap swings as its visible face
  changes. Class is ignored by default. With `association.class_consistent`
  (opt-in) a box never continues a track of another known class, however well
  it fits (AB3DMOT and SimpleTrack track each class on its own, CenterPoint
  makes such a pair infeasible); a class-less box may continue any track, and
  a class-less track takes the first class it is given. It exists because a
  pedestrian's track beside a parked truck took the truck's box for 61 frames.
  It is off because a vehicle whose class flickers between car and truck then
  breaks at every change: ID switches 23 → 93 on the labelled WATO chunk,
  mostly on two objects (`docs/tracking_measurements.md`, "Class gate"). Turn
  it on once class is stable per track. A missed track coasts until the chunk ends
  (Immortal Tracker); only matched frames are output. `association.cost:
  chen` restores Chen et al.'s cost and gates, Step F's.
- **Re-linking** (`relink.py`, Offline-Poly's STWO), after the forward pass:
  two of a chunk's tracks that never exist at once are fused when, at some
  frame, their boxes overlap (BEV IoU > 0.1), one observed and the other
  predicted at most 1 s forward from its end or backward from its start (or
  both predicted); one to one by the blossom algorithm, repeated until
  nothing fuses. Known, different classes are never fused; tracks sharing a
  lifted instance fuse whatever their overlap when within 2 m.
- **Appearance** (`appearance.py`, off by default; below): two tracks whose
  masklets look alike count as sharing an identity in the re-link.
- **Filling gaps** (`gaps.py`, `gaps.enabled`, on by default):
  proposal_generation fuses a detector box nothing else matched only at score
  ≥ 0.6. Most of the rest are a real car's, in a frame where nothing else saw
  it, and whose they are is a question about a track. So once the chunk's
  tracks exist, each is offered the detector boxes no fused row holds, at any
  score proposal_generation keeps (≥ 0.08, the car's threshold), in the frames it missed between its first and
  last (ByteTrack's second association, over the whole chunk): boxes beside an
  object already labelled there go (the circle NMS above), the rest match one
  to one, with the association's cost and gate, to where each track was between
  its boxes before and after. A filled frame is neither strong nor confident,
  and such a box never starts a track, lengthens one or replaces its box.
- **Linking across chunks** (below): a chunk's track and the next chunk's
  that agree in their shared span are one track of the bag.
- **Motion state**, over the whole linked track, one frame per instant, by
  Step F's test (`wato_common.tracking.motion`, Chen et al. §III-D): moving
  iff the Kalman-filtered centre moved first → last further than the largest
  side of any of its boxes; `unknown` under 7 frames (3DAL). The boxes are
  fit to the visible points, so a parked car's centre drifts as its visible
  faces change, but stays on the car: a fixed 1 m (3DAL's and MS3D's, for
  amodal detector boxes) called parked cars and trucks moving. A vehicle
  that drives less than its own length passes that test as parked. So the
  track's detector boxes, which are the whole object, are asked too, where at
  least 7 frames have one: it is also moving if they travelled over 3DAL's and
  MS3D's 1 m (`wato_common.tracking.whole_box_travel`). Front and rear must
  both have gone that far (a new guess of the length moves the centre and one
  end), and the centre without its largest single step (a track that jumps to
  the next parked car covers the distance in one). This only adds moving
  verdicts: the detector may have seen just the part where the car stood.
  `track_confirmation.parquet` records what each verdict rests on: the net
  displacement, the largest side and `detector_travel_m`.
- **Class**: the score-weighted vote over its frames' classes.
- **Filter**: a track is dropped if it is both short (< 5 frames) and
  weak (no strong frame).
- **Confirmation** (`confirmation.enabled`, on by default; needs
  proposal_generation's `lifted.verification`, and stops on proposals
  without it): MS3D++'s retroactive
  labelling. A track is a label only with enough confirming instants over the
  linked track, one frame per instant — a vehicle (car, truck, bus) 7, a
  parked one 3, any other class 1 (MS3D++'s code defaults) — and then keeps
  its whole life, including the instants that weren't confirming. Parked means
  here that it stayed within its own size (the first test above), whatever its
  detector boxes say: that a car drove a few metres is no reason to doubt that
  it is there. So a track can be `moving` and need 3. A camera
  mask on the hedge in front of a car or the tree line behind it seldom gets
  a verified frame, but seldom isn't never: a small piece of hedge or sign
  inside the mask's frustum can verify in a few frames, and a parked track
  needs only 3, however long it is. proposal_generation's multi-frame
  verification (`aggregate_frames`, on in the WATO profile) stops many of
  these, and asking whether the mask shows the thing the returns are on
  (`mask_agrees`) stops more: it doesn't count a frame boxed on a hedge as
  evidence of the car. The same verdict isn't held against the box's geometry,
  since a real car's box on few returns misses its mask too; MS3D++'s own evidence (a detector box above 0.7) was tried in its
  place and dropped nearly every WATO parked car, which BEVFusion scores
  lower (`docs/research/lidar_verified_lifting.md`, "Parking lots"). A
  vehicle track shorter than 7 instants
  is "unknown" and needs 7, so it always goes. MS3D++ also drops standing
  pedestrians; that is left out, since on nuScenes it lost 31 true ones.
  What it costs on WATO: real cars beyond ~50 m with a few returns, and
  people standing against a hedge or storefront, whose returns merge with it
  at every scan-cluster scale (`docs/tracking_measurements.md`,
  "Confirmation on WATO").

- **Existence** (`existence.py`, `existence.enabled`, off by default): judges a
  vehicle track on all of its evidence, for and against, in place of the count
  above. Every instant between its first and last frame gives what four
  witnesses said, silence included: the detector's score, the lift and its
  LiDAR verdict, Step F's motion, and how many of the LiDAR beams that reached
  the box ended in it rather than passed through. How reliable each witness is
  comes from the recording itself, by Dawid & Skene's expectation-maximization
  over all its vehicle tracks, separately by how many beams reached the box; a
  track is kept when it is more likely an object than not. Neighbouring
  instants repeat each other, so a track's evidence is scaled to its number of
  independent looks. With under `min_tracks` (200) vehicle tracks the rates
  can't be told and confirmation decides. `track_confirmation.parquet` lists
  each track's `existence_log_odds`. It is off because it drops real cars half
  hidden behind others along with the hedges and signs
  (`docs/tracking_measurements.md`, "Whole-track existence").

lidar_preprocessing's `motion_clusters.parquet` `track_hint_id` is chunk-local
and geometry-only; tracking doesn't use it. Step F's evidence reaches a track
through its fused rows (`frac_lidar_mos`).

## Appearance

A box has an identity only while one SAM2 masklet lasts. When the object
changes camera, or SAM2 loses it and a later detection starts a new masklet,
geometry alone decides whether the new box continues the track. With
`appearance.enabled`, perception_2d's descriptors (one unit vector per masklet
per image, `masklet_embeddings.npz`) add what the two masklets look like:

- **Distance** between two masklets: the smallest cosine distance over their
  descriptor pairs, each masklet keeping at most `budget` (100) descriptors
  spread over its images. This is DeepSORT's gallery and GIAOTracker's
  GlobalLink cost; a track's gallery is the masklets of every box it took.
- **Use** (BoT-SORT's fusion): a pair that is within the association's 2 m
  distance gate and looks alike (distance under θ_emb) is feasible whatever
  its overlap, at cost min(geometric cost, distance / 2). Appearance never
  admits a pair past the distance gate and never penalises one. `relink`
  (default) applies it to two tracks that never exist at once;
  `association` applies it per frame and is off: it doubled the night
  scene's ID switches.
- **θ_emb** is calibrated per bag, since no published value fits these
  descriptors (BoT-SORT read its own off the distance histograms of matching
  and non-matching pairs). The bag labels its own pairs: two masklets lifting
  merged into one instance are one object; two of one class in one image
  with different instances are two. θ_emb is the distance at which both are
  wrong equally often; the manifest records it with both pair counts and
  error rates. A bag with no pair of either kind raises: set
  `appearance.max_cosine_distance` instead. That rule has no published
  precedent as a whole; the two parts do (BoT-SORT's histograms; Kuo et al.,
  CVPR 2010, for labelling pairs from a tracker's own output).

It is off by default because it does not pay yet on the scenes with ground
truth: most ID switches there are between two tracks alive at once on one
object, which no re-identification joins (`docs/tracking_measurements.md`,
"Appearance"). perception_2d therefore doesn't write the descriptors by
default. To turn appearance on, run `./watod run perception_2d embed --bag
<bag_id>` first, or perception_2d with `embeddings.enabled: true`; tracking
raises before its first chunk if any chunk has none. Descriptors are chunk-local like every id, so linking across chunks
does not use them.

## Run

```bash
./watod run tracking --bag <bag_id> [--force] \
    [--config /ws/src/tracking/config/tracking.yaml]
python /ws/src/tracking/scripts/eval_tracks.py <bag_id> [--canonical-lidar lidar_cc]
```

proposal_generation must have run on every chunk. The whole bag is tracked at
once (tracks are linked across chunks, so no chunk is tracked alone); it is
skipped if its tracks exist unless `--force`, and the run stops if they were
made with other settings or proposals ("Reusing outputs" in the root README).
Each chunk gets
`manifest_tracking.json`. `eval_tracks.py` scores against `gt_boxes.parquet`,
each labelled instant once, in the chunk that owns it: frame recall /
precision, true and false tracks, fragmentation, TrackEval's association
metrics (AssRe: one object split over tracks; AssPr: one track over objects;
AssA, HOTA, IDF1, IDSW, Frag; `wato_common.eval.mot`), purity (tracks
switching objects), seams (objects crossing a chunk seam kept in one track),
the parked / moving confusion, and each IDSW's cause as SimpleTrack splits
them (early termination: the old track had no box that frame; wrong
association: it was matched elsewhere), with flags for a detector-only birth,
a geometry-source change and a duplicate birth. Without ground truth (WATO) it reports
instance splits (the lifted instances whose rows land in several tracks) and
the symptom profile's ground-truth-free half. With or without, it writes the
track frames' symptom profile under `symptoms` (`wato_common.eval.symptoms`,
`GLOSSARY.md`); the IDSW events and their cause are the profile's.

## Output

Bag-level, through `wato_common.artifacts.tracks`:

- `tracks.parquet`: one `TrackRow` per (track, chunk, frame): the fused
  proposal it took in that chunk's frame (or the `fusion_detector` one that
  filled it), its box as proposed, the track's
  class on every row, `owned`, and `confident` (LiDAR evidence backs this
  frame's box; label_refinement takes a track's
  geometry from these frames). `track_id` is `<chunk_id>-<n>`, named after
  the track's first chunk. A linked track has rows from each of its chunks, so
  an instant of a shared span can have two rows, one per chunk; `owned` marks
  the one its chunk labels (`tracks.per_instant` keeps one per instant).
  The proposal's detector box, score, velocity and source come with it
  (`det_*`, `TrackFrame.detector`): evidence for a consumer, unused by
  tracking itself. A `tracks.parquet` written before them reads with none, and
  `tracks.records_detector` says so; re-run tracking to add them.
- `track_summaries.parquet`: one `TrackSummaryRow` per track, judged over one
  frame per instant: motion state, class, and the evidence behind them
  (instants, strong and confident frames, two-source and lidar_mos shares,
  net displacement, centre variance, points per frame). A file without
  `n_confident` or `confident` predates it: re-run tracking.
- `track_confirmation.parquet` (diagnostics, written first; no component
  reads it): every track that reached its summary, kept or dropped, with its
  motion state's evidence (net displacement, largest box side, and
  `detector_travel_m`, how far its detector boxes travelled; null under 7 of
  them), its
  confident instants by kind (lidar_mos, verified lift, detector-only), the
  unverified lifts, the verified ones whose mask shows something else, the
  confirming instants, the count it needed and the decision (`kept`,
  `short_weak`, `unconfirmed`).

Configuration: `config/tracking.yaml`; every field is documented in
[`config.py`](src/wato_tracking/config.py).

## Linking across chunks

Every id upstream is chunk-local: `sweep_id`, `camera_seq`, masklet ids, lifted
instance ids and `track_hint_id` all restart in each chunk, so an object
crossing a chunk seam is tracked once per chunk, with nothing in common but
time.

- **The shared span.** Neighbouring chunks k and k+1 both cover
  `[t_overlap_start_ns(k+1), t_overlap_end_ns(k)]` from `chunks/index.parquet`:
  3 × `chunk_overlap_seconds`, 6 s at ingest's defaults
  (`wato_common.chunk_spans`, which reads the bounds from the index). Both
  decode the same sweeps there: their world points are identical, and most
  boxes on them are too (`docs/tracking_measurements.md`).
- **Linking** (`stitch.py`, SUSHI's shared-frame link). A track of chunk k and
  one of chunk k+1 agree at an instant both saw in the span when their box
  centres are within 1 m. They are linked when they agree at ≥ 3 instants and
  at ≥ half the instants the shorter of the two saw in the span; one to one by
  the Hungarian method, maximising the instants agreed on, so a short
  fragment that agrees everywhere can't take the link from the object's long
  track. A chain of links is one track of the bag. Linking happens before the
  short-and-weak filter, which then judges the whole chain.
- **Ownership.** Each instant belongs to one chunk: chunk k before the midpoint
  `(t_end_ns(k) + t_start_ns(k+1)) / 2`, chunk k+1 from it. An owned instant
  is then at least half the span (3 s) from its chunk's nearest data edge (bag
  start and end aside), clear of the edge effects: SAM2 tracks starting at a
  detector keyframe, Step B's thinner evidence near a window edge, Step F's
  short `track_life` at a chunk start. Consumers read owned rows, so no
  instant is labelled twice; a track with no owned row (only the non-owning
  chunk saw it) is dropped.
- **Joining other data across chunks.** Join on time: a sweep by
  `(lidar_id, reference_timestamp_ns)`, an image by
  `(cam_id, camera_timestamp_ns)`, a proposal by its `reference_timestamp_ns`.
