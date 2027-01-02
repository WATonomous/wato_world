# tracking

Tracks over proposal_generation's fused boxes, one chunk at a time, linked
across the spans neighbouring chunks share into the bag's tracks, and what
each track is: its class, and whether it is parked or moving. CPU only.
Measurements: `docs/tracking_measurements.md`.

Everything rests on one rule, for every class: two things can't stand within
half a thing of each other. A box less than that from where a track should be is
the track's; one further away is something else, even if it is the nearest.

## How a track is made

Per chunk, every frame with proposals is one tracker step; then the chunks'
tracks are linked and judged:

- **Detections.** A fused row is a detection. It is *strong* when two sources
  agree on it (a lidar_mos + lifted pair), its lifted box has confidence ≥ 0.5
  and ≥ 20 retained original seed points, or it is detector-only with score ≥
  0.5 (ByteTrack's high-score split). A detector box agreeing with a lifted one
  is not two sources: both rest on the cameras. A matched detector never
  promotes weak independent evidence to strong. A box backed only by the
  detector starts a track only when it scores ≥ 0.6 (ByteTrack's new-track
  threshold); below that it can only extend a track (left-over boxes, below,
  have their own rule). Scan-cluster additions supply geometry, not camera
  evidence. Legacy proposals without the separate seed count use their original
  total labeled count. Its lifted member's instance id (SAM2's identity across
  frames) is its key. It is *confident* when LiDAR evidence backs it: a
  lidar_mos member, a lifted member proposal_generation verified against a
  distinct LiDAR segment (`lidar_verified`), or a detector-only box scored to
  start a track. It is *confirming* when, in addition, the lifted member's mask
  shows the thing its box is on (`mask_agrees`): only `confirmation` counts
  these.
- **Duplicates.** Before association, of two fused boxes of one vehicle class
  where the centre of one lies inside the other, one goes: CenterPoint's circle
  NMS, by the boxes themselves (its truck radius, 3.46 m, reaches the next lane).
  Motion/lifted boxes rank before detector-only additions; within each tier,
  strong first, then by LiDAR points. Pedestrians, two-wheelers and class-less
  boxes aren't asked.
- **Whole boxes and strips** (`places.py`). A row with a detector box is that
  box, the whole thing. So is a person's or a bicycle's own box, which
  proposal_generation extends to the class mean. Any other box is fit to the
  returns on the visible side only, a strip: it counts by the shift that brings
  it inside the thing.
- **Association** (`tracker.py`). A box continues a track only if its centre (for
  a strip: that shift) is less than half the thing's length along it and half its
  width across it from where the thing should be now. A strip follows a strip
  within half the class's mean size, along and across the driving direction above
  2 m/s, else within half the length in any direction. Kinds (vehicle, person,
  two-wheeler) never mix; car, truck and bus are one kind, since a vehicle's class
  flickers between them; a class-less row may continue any track. Among the pairs
  the rule allows, 1 − GIoU (SimpleTrack's cost) decides, by the Hungarian method;
  a box with the track's last key costs less. Motion/lifted detections match
  before detector-only additions, strong before weak within each tier
  (SimpleTrack).
- **The filter** is `wato_common.tracking`'s constant-velocity Kalman filter,
  which Step F scores motion with. A strip inside the thing's box moves nothing;
  one outside moves the track by the shift.
- **A track ends** once two standard deviations of its forecast exceed half the
  thing's length: a person without a box after well under a second, a standing
  car after a few. The noise behind it is per kind, measured on the July 7
  recording (`noise`, `config.py`). Only matched frames are output.
- **Left-over detector boxes.** proposal_generation fuses a detector box nothing
  else matched only at score ≥ 0.6. Most of the rest are a real object's, in a
  frame where nothing else saw it. From `association.min_left_over_score` (0.3)
  up, whatever their returns, they are matched after the frame's fused rows and
  may start a track. Each is confident but not confirming.
- **Seen twice.** A box within half a thing of a track that already has its row
  in the frame is that thing. It starts no track and changes none.
- **Re-linking** (`relink.py`, Offline-Poly's STWO), after the forward pass:
  two of a chunk's tracks that never exist at once are fused when, at some
  frame, their places lie within half a thing of each other, one observed and the
  other predicted at most 1 s forward from its end or backward from its start (or
  both predicted), and both are still known to half a thing; one to one by the
  blossom algorithm, repeated until nothing fuses. Known, different classes are
  never fused; of the pairs that may fuse, those sharing a lifted instance come
  first.
- **Filling gaps** (`gaps.py`, `gaps.enabled`, on by default): once the chunk's
  tracks exist, each is offered the detector boxes under 0.3 with at least 5
  returns, in the frames it missed between its first and last (ByteTrack's second
  association, over the whole chunk). Boxes beside an object already labelled
  there go; the rest match one to one, within half a thing, to where each track
  was between its boxes before and after. A filled frame is neither strong nor
  confident, and such a box never starts a track, lengthens one or replaces its
  box.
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
  proposal_generation's `lifted.verification`, and stops on proposals without
  it): MS3D++'s retroactive labelling. A track is a label only with enough
  confirming instants over the linked track, one frame per instant — a vehicle
  (car, truck, bus) 7, a parked one 3, any other class 1 (MS3D++'s code
  defaults) — or, whatever its class, with a detector box scored ≥ 0.3 in at
  least 10 instants (`min_detector_frames`: what the detector sees in one place
  that often is there). It then keeps its whole life, including the instants
  that weren't confirming. Parked means here that it stayed within its own size
  (the first test above), whatever its detector boxes say: that a car drove a
  few metres is no reason to doubt that it is there. So a track can be `moving`
  and need 3. A camera mask on the hedge in front of a car or the tree line
  behind it seldom gets a verified frame, but seldom isn't never: a small piece
  of hedge or sign inside the mask's frustum can verify in a few frames, and a
  parked track needs only 3, however long it is. proposal_generation's
  multi-frame verification (`aggregate_frames`, on in the WATO profile) stops
  many of these, and asking whether the mask shows the thing the returns are on
  (`mask_agrees`) stops more: it doesn't count a frame boxed on a hedge as
  evidence of the car. The same verdict isn't held against the box's geometry,
  since a real car's box on few returns misses its mask too; MS3D++'s own
  evidence (a detector box above 0.7) was tried in its place and dropped nearly
  every WATO parked car, which BEVFusion scores lower
  (`docs/research/lidar_verified_lifting.md`, "Parking lots"). A vehicle track
  shorter than 7 instants is "unknown" and needs 7, so it always goes. MS3D++
  also drops standing pedestrians; that is left out, since on nuScenes it lost
  31 true ones. What it costs on WATO: real cars beyond ~50 m with a few
  returns, and people standing against a hedge or storefront, whose returns
  merge with it at every scan-cluster scale (`docs/tracking_measurements.md`,
  "Confirmation on WATO").

- **False vehicles** (`false_vehicles.py`, `false_vehicles.enabled`, on by
  default): a confirmed vehicle track goes when it was within the 3D detector's
  range at 7 instants or more (`confirmation.min_confident_vehicle`: as many as
  it takes to believe in one not known to be parked) and the detector had no box there at any of its
  instants. A camera mask on a
  bus shelter, a hedge or a sign with a few returns behind it passes the count
  above; the detector looks at images and returns together and has nothing
  there.
  - One detector box is enough to stay, at any score proposal_generation reads:
    a box in one of the track's rows, or one of a vehicle class that holds the
    same returns (a trailer or construction vehicle joins no track). So a
    shelter the detector took for a car once stays.
  - Outside the detector's range (`detections_3d.RANGE_MIN` / `RANGE_MAX`) its
    silence says nothing, and neither does a frame it didn't run on. A track
    with fewer than those 7 instants isn't judged.
  - `track_confirmation.parquet` names these tracks `unseen_vehicle`, with the
    instants each was within range (`n_unseen_in_range`).
  - Measured in `docs/tracking_measurements.md`, "False vehicles".
- **Riders** (`riders.py`, `riders.enabled`, on by default): a person riding a
  bicycle or motorcycle and the two-wheeler are one object, as nuScenes labels
  them. Until here they are two, since in one image nothing tells a rider from
  someone beside a bicycle. Of the tracks kept, a person's and a two-wheeler's
  are joined when they are within half a thing of each other at most of the
  instants they share, and over those each moved further than its own largest
  side. The verdict is the whole track's: a rider who waits stays one, and
  another two-wheeler track at the rider's place (the same bicycle under another
  id) joins too. The track has the two-wheeler's class (the vote of its own
  rows), both masks, and the id of whichever was seen first. Its box is as long
  and wide as the two-wheeler's, in a frame that saw only the person as its
  other rows' median, from the lower bottom to the higher top; label_refinement
  takes it from there. What it can't do: tell riding from pushing. The one case
  measured pushes first and then rides; someone who only pushes a bicycle would
  become a cyclist too. And without a two-wheeler's track nothing is joined: the
  detector calling a person "bicycle" is not enough. The basis is three riders
  on nuScenes and four on July 7 (`docs/tracking_measurements.md`, "Riders").

lidar_preprocessing's `motion_clusters.parquet` `track_hint_id` is chunk-local
and geometry-only; tracking doesn't use it. Step F's evidence reaches a track
through its fused rows (`frac_lidar_mos`).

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
  proposal it took in that chunk's frame (or a `fusion_detector` one that
  no fused row holds), its box as proposed, the track's
  class on every row, `owned`, and `confident` (LiDAR evidence backs this
  frame's box; label_refinement takes a track's geometry from these frames).
  `track_id` is `<chunk_id>-<n>`, named after the track's first chunk. A linked
  track has rows from each of its chunks, so an instant of a shared span can
  have two rows, one per chunk; `owned` marks the one its chunk labels
  (`tracks.per_instant` keeps one per instant).
  The proposal's detector box, score, velocity and source come with it
  (`det_*`, `TrackFrame.detector`): the whole object's box, by which tracking
  places the row, and evidence for a consumer. A `tracks.parquet` written before
  them reads with none, and `tracks.records_detector` says so; re-run tracking
  to add them.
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
  confirming instants, the count it needed, the instants with a detector box
  ≥ 0.3 (`n_detector_frames`) and the decision (`kept`, `short_weak`,
  `unconfirmed`). A rider and their two-wheeler are judged, and listed, as the
  two tracks they were.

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
