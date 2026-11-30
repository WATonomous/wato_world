#!/usr/bin/env bash
# Streams one chunk's annotator inputs and its label store from this
# machine's artifact tree into the eve-annotator volume, then touches .ready
# so the pod starts the annotator.
#
#   deploy/annotator/upload-chunk.sh [--bag BAG] [--chunk CHUNK] [--artifacts DIR]
#
# --artifacts defaults to this checkout's data/artifacts.
#
# Only what the annotator reads goes up (2.2 GB for chunk 0005, out of
# 6.4 GB): the bag's and the chunk's parquet / json, the camera images and
# lidar_proc's world sweeps and dynamic masks. The label store goes as it is:
# from now on the copy in the cluster is the one people edit.
set -euo pipefail

BAG=sensors_2026_07_07_23_01_24_2_with_eidos_mcap
CHUNK=0005
ARTIFACTS="$(cd "$(dirname "$0")/../.." && pwd)/data/artifacts"
NS=eve
while [[ $# -gt 0 ]]; do
    case "$1" in
        --bag) BAG="$2"; shift 2 ;;
        --chunk) CHUNK="$2"; shift 2 ;;
        --artifacts) ARTIFACTS="$2"; shift 2 ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
done

B="raw/${BAG}"
C="${B}/chunks/${CHUNK}"
cd "${ARTIFACTS}"
for f in "${B}/calibration.json" "${B}/refined_labels.parquet" \
         "${B}/chunks/index.parquet" "${C}/frame_index.parquet" "${C}/poses.parquet"; do
    [[ -f "$f" ]] || { echo "missing ${ARTIFACTS}/$f" >&2; exit 1; }
done

LIST="$(mktemp)"
trap 'rm -f "${LIST}"' EXIT
{
    ls "${B}"/*.json "${B}"/*.parquet "${B}/chunks/index.parquet" \
       "${C}"/*.json "${C}"/*.parquet
    ls -d "${C}"/cam_*
    find "${C}/lidar_proc" -name '*_world.npz' -o -name '*_dynamic_mask.npy'
    [[ -d "${B}/labelling/annotator/${CHUNK}" ]] && echo "${B}/labelling/annotator/${CHUNK}"
} > "${LIST}"
echo "$(wc -l < "${LIST}") paths, $(du -shc $(cat "${LIST}") | tail -1 | cut -f1)"

POD="$(kubectl -n "${NS}" get pod -l app=eve-annotator -o jsonpath='{.items[0].metadata.name}')"
STATE="$(kubectl -n "${NS}" get pod "${POD}" \
    -o jsonpath='{.status.initContainerStatuses[0].state.running}')"
if [[ -z "${STATE}" ]]; then
    echo "${POD}'s wait-for-data isn't running: the volume already has .ready." >&2
    echo "To replace the data: kubectl -n ${NS} exec ${POD} -c annotator -- rm /data/artifacts/.ready," >&2
    echo "then kubectl -n ${NS} delete pod ${POD}, and rerun this." >&2
    exit 1
fi

# What kubectl cp does (tar over exec), but from a file list.
tar -cf - -T "${LIST}" \
    | kubectl -n "${NS}" exec -i "${POD}" -c wait-for-data -- \
        tar -xf - -C /data/artifacts
# The pod checks what arrived before it starts.
kubectl -n "${NS}" exec "${POD}" -c wait-for-data -- bash -c "
    set -e
    test -f /data/artifacts/${C}/frame_index.parquet
    echo \"\$(find /data/artifacts/${C}/lidar_proc -name '*_world.npz' | wc -l) world sweeps\"
    du -sh /data/artifacts/raw
    touch /data/artifacts/.ready"
echo "uploaded; the annotator starts now: kubectl -n ${NS} logs -f deploy/eve-annotator"
