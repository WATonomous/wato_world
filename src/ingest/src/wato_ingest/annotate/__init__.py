"""Browser annotation tool for ground-truth 3D boxes (`ingest annotate`).

Laid out after SUSTechPOINTS: a 3D view of one frame's LiDAR, top / side /
rear views of the selected box to edit it, the camera images with every box
projected, an object list and a timeline. It reads the chunk's artifacts
directly (world sweeps, frame_index images, calibration, poses) and starts
each frame from the pipeline's refined labels as drafts to accept, correct
or reject; detector boxes and fused proposals no label covers are offered as
possible misses.

Labels are kept per chunk in a label store (store.py), in the world frame,
and exported for the whole bag to gt_boxes (export.py), source "annotator".
Behind a login proxy several people label one chunk at once, each owning
objects (store.py's rules, login.py's logins).
Only frames marked done are exported: each is a labelled instant, so a done
frame without boxes is a labelled empty scene.

Modules: classes (the label taxonomy and its map onto the pipeline's),
store (the label store file), export (store → gt_boxes), chunk_data (what
the views draw), server (the HTTP API and the static app in static/).
"""
