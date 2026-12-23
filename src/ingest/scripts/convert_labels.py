"""Copy a bag's labels into the world frame of another ingest of the same bag.

Needed once per labelled bag whose pose topic changes: the labels are world
coordinates of the poses they were drawn on. Ingest the bag again under a new
--bag-id, then, in the ingest_dev container:

    python /ws/src/ingest/scripts/convert_labels.py <old_bag_id> <new_bag_id> \
        [--store <labels.json>]...

Writes gt_boxes.parquet, gt_instants.parquet, the annotator's stores and
labelling/converted_labels.json under the new bag; the old bag is only read,
and labels the new bag already has are never replaced. Boxes a pose step
spoiled are marked unsure and listed for redrawing (wato_ingest.label_frames).
"""

from __future__ import annotations

import argparse

from wato_ingest.label_frames import convert_bag, report_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("old_bag_id")
    ap.add_argument("new_bag_id")
    ap.add_argument(
        "--store",
        action="append",
        default=None,
        metavar="LABELS_JSON",
        help="annotator store to convert instead of the old bag's own (repeatable)",
    )
    args = ap.parse_args()
    r = convert_bag(args.old_bag_id, args.new_bag_id, args.store)
    print(
        f"{r['gt_boxes']} ground-truth boxes and {r['stores']} annotator store(s) "
        f"converted across {len(r['steps'])} pose step(s); "
        f"{len(r['redraw'])} box(es) to redraw {r['redraw_by_reason']}"
    )
    print(f"list: {report_path(args.new_bag_id)}")


if __name__ == "__main__":
    main()
