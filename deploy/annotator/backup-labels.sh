#!/usr/bin/env bash
# Copies the label stores out of the cluster (its volumes aren't backed up):
# every chunk's labels.json, edits.jsonl and backups/ for the bag, into
# data/annotator_backups/<UTC time>/ in this checkout (gitignored: labels
# are data), and points data/annotator_backups/latest at it.
#
#   deploy/annotator/backup-labels.sh [--bag BAG]
#
# kubectl needs a live tsh session (tsh kube login; sessions last up to 12 h),
# so a scheduled run fails once it expires: log in again each labelling day.
# Run it on a schedule while people label (crontab -e):
#   */30 * * * * <checkout>/deploy/annotator/backup-labels.sh >> <checkout>/data/annotator_backups/cron.log 2>&1
set -euo pipefail

BAG=sensors_2026_07_07_23_01_24_2_with_eidos_mcap
NS=eve
while [[ $# -gt 0 ]]; do
    case "$1" in
        --bag) BAG="$2"; shift 2 ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
done

ROOT="$(cd "$(dirname "$0")/../.." && pwd)/data/annotator_backups"
OUT="${ROOT}/$(date -u +%Y%m%dT%H%M%SZ)"
POD="$(kubectl -n "${NS}" get pod -l app=eve-annotator -o jsonpath='{.items[0].metadata.name}')"
mkdir -p "${OUT}"
kubectl -n "${NS}" cp -c annotator \
    "${POD}:/data/artifacts/raw/${BAG}/labelling/annotator" "${OUT}/annotator"
# A copy that isn't valid JSON is no backup.
for f in "${OUT}"/annotator/*/labels.json; do
    python3 -c 'import json,sys; json.load(open(sys.argv[1]))' "$f"
done
ln -sfn "$(basename "${OUT}")" "${ROOT}/latest"
echo "$(date -u +%FT%TZ) ${OUT}: $(du -sh "${OUT}" | cut -f1)"
