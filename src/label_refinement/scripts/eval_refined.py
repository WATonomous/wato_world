"""Score refined_labels.parquet against ground truth, beside the boxes it refined.

    # in any dev container:
    python /ws/src/label_refinement/scripts/eval_refined.py <bag_id> \
        [--canonical-lidar lidar_cc] [--out FILE.json]

At every labelled instant (wato_common.eval.instants), the owned refined boxes
there and the owned track boxes they came from (tracks.parquet, as proposed)
are each matched to the ground truth within --distance-m
(wato_common.eval.boxes). Reported by range band and by ground-truth class:
recall, precision, and the errors on matched boxes (IoU, centre, size, height
offset, heading modulo pi), so refinement's effect reads straight off the two
rows. Vehicles (car, truck, bus) are also reported by their ground-truth
motion state (by_gt_motion): a parked and a moving vehicle's heading come
from different evidence. And by the 3D detector's range (by_detector_range):
"within", "beyond" or, where it didn't run, "unknown", a hit or miss in its
ground truth's group and a false positive in its own; training takes the boxes
within.

Both sources also get the symptom profile (wato_common.eval.symptoms):
heading modulo 2π and flips, false positives in TIDE's categories, jitter
against the ground truth, overlapping boxes beside the ground truth's own,
identity switches, and the same without ground truth on every frame (so a
WATO bag without labels gets that half), under "symptoms".
"""

from __future__ import annotations

import argparse
import json
import os

from wato_common.artifact_store import bag_root, local_path
from wato_common.artifacts import detections_3d
from wato_common.eval import symptoms
from wato_common.eval.boxes import Tally, tally_frame
from wato_common.eval.instants import gt_by_time

VEHICLES = ("car", "truck", "bus")
RANGE_GROUP = {True: "within", False: "beyond", None: "unknown"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("bag_id")
    ap.add_argument("--canonical-lidar", default=None)
    ap.add_argument("--max-offset-ms", type=float, default=25.0)
    ap.add_argument("--distance-m", type=float, default=2.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    frames = symptoms.build_frames(
        args.bag_id,
        {
            "tracked": symptoms.track_preds(args.bag_id),
            "refined": symptoms.refined_preds(args.bag_id, args.distance_m),
        },
        args.canonical_lidar,
        args.max_offset_ms,
    )
    sources = list(frames)
    profiles = {k: symptoms.profile(frames[k], args.distance_m) for k in sources}
    path = args.out or os.path.join(
        local_path(bag_root(args.bag_id)), "eval", "eval_refined.json"
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not gt_by_time(args.bag_id):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(dict(bag_id=args.bag_id, symptoms=profiles), fh, indent=2)
        print(f"{args.bag_id}: no gt_boxes.parquet, symptoms without ground truth only")
        _print_symptoms(profiles)
        print(f"\nwrote {path}")
        return

    bands: dict[str, dict[str, Tally]] = {k: {} for k in sources}
    by_class: dict[str, dict[str, Tally]] = {k: {} for k in sources}
    by_motion: dict[str, dict[str, Tally]] = {k: {} for k in sources}
    by_range: dict[str, dict[str, Tally]] = {k: {} for k in sources}
    detector = {
        (cid, f.sweep_id): f
        for cid in {fr.origin[0] for fr in frames["refined"] if fr.truth is not None}
        if detections_3d.exists(args.bag_id, cid)
        for f in detections_3d.read(args.bag_id, cid)[0]
    }
    for k in sources:
        for fr in frames[k]:
            if fr.truth is None:
                continue
            inst = fr.origin[1]
            motion = [
                f"vehicle:{b.motion_state}" if b.cls in VEHICLES else None
                for b in inst.boxes
            ]
            tally_frame(
                bands[k],
                [p.scored() for p in fr.preds],
                list(fr.truth.boxes),
                args.distance_m,
                by_class=by_class[k],
                gt_groups=motion,
                by_group=by_motion[k],
            )
            seen = detector.get((fr.origin[0], inst.frame.reference_sweep_id))

            def group(box) -> str:
                return RANGE_GROUP[
                    seen.within_range(box.cx, box.cy, box.cz) if seen else None
                ]

            tally_frame(
                {},
                [p.scored() for p in fr.preds],
                list(fr.truth.boxes),
                args.distance_m,
                gt_groups=[group(g.box) for g in fr.truth.boxes],
                by_group=by_range[k],
                pred_groups=[group(p.box) for p in fr.preds],
            )
    n = sum(fr.truth is not None for fr in frames["refined"])

    out = dict(
        bag_id=args.bag_id,
        instants=n,
        distance_m=args.distance_m,
        by_band={
            k: {b: t.summary() for b, t in sorted(v.items())} for k, v in bands.items()
        },
        by_class={
            k: {c: t.summary() for c, t in sorted(v.items())}
            for k, v in by_class.items()
        },
        by_gt_motion={
            k: {c: t.summary() for c, t in sorted(v.items())}
            for k, v in by_motion.items()
        },
        by_detector_range={
            k: {c: t.summary() for c, t in sorted(v.items())}
            for k, v in by_range.items()
        },
        symptoms=profiles,
    )
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    def f(v, fmt="5.2f"):
        return format(v, fmt) if v is not None else "    -"

    print(
        f"{args.bag_id}: {n} labelled instants, matched within {args.distance_m:g} m; errors are medians, pred − gt"
    )
    print(
        f"{'':<8} {'band / class':<16} {'n_gt':>5} {'recall':>6} {'prec':>5} {'IoU':>5} {'ctr':>5} {'dl':>6} {'dw':>6} {'dh':>6} {'dz':>6} {'yaw':>5} {'yaw90':>5}"
    )
    for key, groups in (
        ("by_band", ["all", "0-15", "15-30", "30-50"]),
        ("by_class", ["car", "pedestrian", "truck"]),
        ("by_gt_motion", ["vehicle:moving", "vehicle:parked"]),
        ("by_detector_range", ["within", "beyond", "unknown"]),
    ):
        for g in groups:
            for k in sources:
                s = out[key][k].get(g)
                if not s:
                    continue
                prec = (
                    f(s["precision"])
                    if key in ("by_band", "by_detector_range")
                    else "    -"
                )
                print(
                    f"{k:<8} {g:<16} {s['n_gt']:>5} {f(s['recall'], '6.2f')} {prec} {f(s['median_iou'])} "
                    f"{f(s['median_centre_err_m'])} {f(s['median_dl_m'], '6.2f')} {f(s['median_dw_m'], '6.2f')} "
                    f"{f(s['median_dh_m'], '6.2f')} {f(s['median_dz_m'], '6.2f')} "
                    f"{f(s['median_yaw_err_deg'], '5.1f')} {f(s['p90_yaw_err_deg'], '5.1f')}"
                )
    _print_symptoms(profiles)
    print(f"\nwrote {path}")


def _print_symptoms(profiles: dict) -> None:
    for k, p in profiles.items():
        print()
        for line in symptoms.format_profile(p, k):
            print(line)


if __name__ == "__main__":
    main()
