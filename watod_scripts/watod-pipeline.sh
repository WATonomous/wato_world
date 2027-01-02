#!/usr/bin/env bash
# Run every implemented stage on one bag, each through watod-run.sh (so each
# stage uses its dev service when it is active as :dev, like `watod run`).
# Usage:
#   watod pipeline --bag <bag> [--bag-id <id>] [--profile <name>]
#                  [--force <stage>[,<stage>...]|all] [--from <stage>]
#                  [--to <stage>] [--sequential] [--accept-existing] [--dry-run]
#
# lidar_preprocessing starts with the whole recording's path (`laser-path`), which
# every later stage reads; it does nothing where the profile's config keeps the
# recorded one.
#
# Stages overlap chunk by chunk. After ingest and the path, three lanes run at once:
#   lidar:  lidar_preprocessing Steps A-C chunk by chunk, then the bag-level
#           Steps D-F (reduce, IWU, motion proposals);
#   gpu:    per chunk, once its LiDAR is done: perception_2d, then detection_3d
#           (the GPU stages; --gpu-lanes N runs N chunks' at once, each lane
#           taking every Nth chunk);
#   labels: per chunk, once its perception is done: semantic_lifting; then,
#           once the bag-level LiDAR steps and its detection are done:
#           proposal_generation.
# tracking and label_refinement then run on the whole bag. Each chunk's work is
# what a whole-bag run of the stage does for that chunk (`--chunk`); the lanes
# only change when it happens. --sequential runs the stages one after another
# over all chunks instead.
#
# Every stage skips the work it has already done, so a re-run only does what
# is missing. It skips only outputs made with the settings and inputs it has
# now, and otherwise stops, naming what changed. --force <stage> re-runs that
# stage and every later one, since their inputs change with it. Outputs made
# before stages recorded this need --accept-existing once: every stage then
# records its finished outputs as made with this profile, computing nothing.
# The bag-level LiDAR steps are never forced: they redo themselves when older than
# the chunks' Steps A-C. A stage not active as :dev runs its image as last
# built, so rebuild (`watod build`) after changing its code.
#
# --profile <name> picks each stage's config/<stage>.<name>.yaml, falling back
# to the longest existing prefix of <name> (wato_6cam → wato), then to
# <stage>.yaml: `--profile wato_6cam` runs ingest.wato_6cam.yaml with every
# other stage's .wato.yaml.
#
# --bag is what `watod run ingest --bag` takes (a path under /data/bags); later
# stages get its bag_id, derived as ingest derives it (or --bag-id). With
# --from past ingest, --bag may be the bag_id itself.

set -euo pipefail

: "${WATO_WORLD_DIR:?WATO_WORLD_DIR must be set}"

SCRIPTS_DIR="${WATO_WORLD_DIR}/watod_scripts"

# The stages, in dependency order.
STAGES=(ingest lidar_preprocessing detection_3d perception_2d semantic_lifting proposal_generation tracking label_refinement)

usage() {
    cat <<EOF
Usage: watod pipeline --bag <bag> [options]

Runs ${STAGES[*]}
on one bag. Each stage skips work it has already done.

Options:
  --bag BAG            Bag path as ingest takes it (/data/bags/...), or a bag_id
                       when --from is past ingest.
  --bag-id ID          Override the bag_id ingest derives from the bag's name.
  --profile NAME       Config profile, e.g. wato, wato_6cam, wato_vls128
                       (default: none, the nuScenes configs).
  --force STAGES       Re-run these stages (comma-separated, or "all") and
                       every stage after the first of them.
  --from STAGE         Start at STAGE (default: ingest).
  --to STAGE           Stop after STAGE (default: label_refinement).
  --gpu-lanes N        Chunks whose GPU stages run at once (default 1).
  --sequential         One stage at a time over all chunks, instead of
                       overlapping the stages chunk by chunk.
  --accept-existing    Compute nothing: record outputs that predate the record
                       of what made them as made with this profile's configs.
  --dry-run            Print each stage's command without running it.
  -h, --help           Show this help.

Examples:
  watod pipeline --bag /data/bags/NuScenes-v1.0-mini-scene-0061_0.mcap
  watod pipeline --bag /data/bags/sensors_2026_07_07-23_01_24_2_with_eidos.mcap \\
      --profile wato_no_lidar_nw
  watod pipeline --bag /data/bags/pano_lidar_cc_20261124_124947_2_with_eidos.mcap \\
      --profile wato_vls128
  watod pipeline --bag NuScenes_v1_0_mini_scene_0061_0_mcap --from tracking --force tracking
EOF
}

stage_index() {
    local i
    for i in "${!STAGES[@]}"; do
        if [[ "${STAGES[$i]}" == "$1" ]]; then
            echo "$i"
            return 0
        fi
    done
    echo "Unknown stage: $1 (stages: ${STAGES[*]})" >&2
    exit 64
}

# ingest's derive_bag_id: the bag's file or directory name, every run of
# characters other than [a-zA-Z0-9_] replaced by one "_", outer "_" stripped.
derive_bag_id() {
    local name
    name="$(basename "$1")"
    name="$(sed -E 's/[^a-zA-Z0-9_]+/_/g; s/^_+//; s/_+$//' <<<"${name}")"
    echo "${name:-bag}"
}

# config/<stage>.<profile>.yaml for the longest existing prefix of the
# profile, else <stage>.yaml; echoes the in-container path.
config_for() {
    local stage="$1" profile="$2" dir="${WATO_WORLD_DIR}/src/$1/config"
    while [[ -n "${profile}" ]]; do
        if [[ -f "${dir}/${stage}.${profile}.yaml" ]]; then
            echo "/ws/src/${stage}/config/${stage}.${profile}.yaml"
            return 0
        fi
        [[ "${profile}" == *_* ]] || break
        profile="${profile%_*}"
    done
    echo "/ws/src/${stage}/config/${stage}.yaml"
}

BAG=""
BAG_ID=""
PROFILE=""
FORCE_LIST=""
FROM="${STAGES[0]}"
TO="${STAGES[-1]}"
DRY_RUN=0
SEQUENTIAL=0
ACCEPT_EXISTING=0
GPU_LANES=1
# Worker processes for the bag-level LiDAR steps (Step F's per-chunk
# clustering), as the May 30 run used.
LIDAR_BAG_WORKERS=2
# And for laser-path, one chunk each. A VLS-128 chunk takes up to 950 MB, so four
# take 3.8 GB, and no other stage runs beside them.
LASER_PATH_WORKERS=4

while [[ $# -gt 0 ]]; do
    case "$1" in
        --bag)
            BAG="${2:?--bag needs a value}"
            shift 2
            ;;
        --bag-id)
            BAG_ID="${2:?--bag-id needs a value}"
            shift 2
            ;;
        --profile)
            PROFILE="${2:?--profile needs a value}"
            shift 2
            ;;
        --force)
            FORCE_LIST="${FORCE_LIST:+${FORCE_LIST},}${2:?--force needs a stage list}"
            shift 2
            ;;
        --from)
            FROM="${2:?--from needs a stage}"
            shift 2
            ;;
        --to)
            TO="${2:?--to needs a stage}"
            shift 2
            ;;
        --sequential)
            SEQUENTIAL=1
            shift
            ;;
        --accept-existing)
            ACCEPT_EXISTING=1
            SEQUENTIAL=1
            shift
            ;;
        --gpu-lanes)
            GPU_LANES="${2:?--gpu-lanes needs a count}"
            if ! [[ "${GPU_LANES}" =~ ^[1-9][0-9]*$ ]]; then
                echo "--gpu-lanes needs a positive count" >&2
                exit 64
            fi
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 64
            ;;
    esac
done

if [[ -z "${BAG}" ]]; then
    usage >&2
    exit 64
fi

if ((ACCEPT_EXISTING)) && [[ -n "${FORCE_LIST}" ]]; then
    echo "--accept-existing keeps the outputs --force would remake; use one" >&2
    exit 64
fi

FROM_I="$(stage_index "${FROM}")"
TO_I="$(stage_index "${TO}")"
if ((FROM_I > TO_I)); then
    echo "--from ${FROM} comes after --to ${TO}" >&2
    exit 64
fi

# The first forced stage; every stage from it on is forced.
FORCE_I=${#STAGES[@]}
if [[ -n "${FORCE_LIST}" ]]; then
    IFS=',' read -r -a forced <<<"${FORCE_LIST}"
    for s in "${forced[@]}"; do
        [[ -z "${s}" ]] && continue
        if [[ "${s}" == "all" ]]; then
            i=0
        else
            i="$(stage_index "${s}")"
        fi
        ((i < FORCE_I)) && FORCE_I=$i
    done
fi

RESOLVED_ID="${BAG_ID:-$(derive_bag_id "${BAG}")}"

echo "pipeline: bag ${BAG} → bag_id ${RESOLVED_ID}"
echo "  stages ${STAGES[FROM_I]} → ${STAGES[TO_I]}${PROFILE:+, profile ${PROFILE}}"
if ((FORCE_I <= TO_I)); then
    echo "  forced from ${STAGES[$((FORCE_I > FROM_I ? FORCE_I : FROM_I))]} on"
fi

# watod-run.sh's choice: the dev service (the working tree, bind-mounted)
# when the stage is active as :dev, else the image as last built.
code_of() {
    if [[ " ${SELECTED_SERVICES_STR:-} " == *" $1_dev "* ]]; then
        echo "dev, working tree"
    else
        echo "built image"
    fi
}

# ARGS := watod run arguments for a stage, optionally for one chunk.
stage_args() {
    local stage="$1" chunk="${2:-}" config
    config="$(config_for "${stage}" "${PROFILE}")"
    if [[ "${stage}" == "ingest" ]]; then
        ARGS=(--bag "${BAG}" --config "${config}")
        [[ -n "${BAG_ID}" ]] && ARGS+=(--bag-id "${BAG_ID}")
    else
        ARGS=(--bag "${RESOLVED_ID}" --config "${config}")
        [[ -n "${chunk}" ]] && ARGS+=(--chunk "${chunk}")
    fi
    return 0
}

in_range() {
    local i
    i="$(stage_index "$1")"
    ((i >= FROM_I && i <= TO_I))
}

forced() {
    local i
    i="$(stage_index "$1")"
    ((i >= FORCE_I))
}

# laser_path: the recording's own path, before anything is placed by it.
laser_path() {
    stage_args lidar_preprocessing
    ARGS+=(--workers "${LASER_PATH_WORKERS}")
    if forced lidar_preprocessing; then
        ARGS+=(--force)
    fi
    echo "==> laser path ($(code_of lidar_preprocessing)): watod run lidar_preprocessing laser-path ${ARGS[*]}"
    if ((DRY_RUN)); then
        return 0
    fi
    bash "${SCRIPTS_DIR}/watod-run.sh" lidar_preprocessing laser-path "${ARGS[@]}" </dev/null
}

t0=${SECONDS}

if ((SEQUENTIAL)); then
    n=$((TO_I - FROM_I + 1))
    for ((i = FROM_I; i <= TO_I; i++)); do
        stage="${STAGES[$i]}"
        if [[ "${stage}" == lidar_preprocessing ]] && ((!ACCEPT_EXISTING)); then
            laser_path || exit 1
        fi
        stage_args "${stage}"
        ((i >= FORCE_I)) && ARGS+=(--force)
        ((ACCEPT_EXISTING)) && ARGS+=(--accept-existing)
        echo ""
        echo "==> [$((i - FROM_I + 1))/${n}] ${stage} ($(code_of "${stage}")): watod run ${stage} ${ARGS[*]}"
        if ((DRY_RUN)); then
            continue
        fi
        t_stage=${SECONDS}
        if ! bash "${SCRIPTS_DIR}/watod-run.sh" "${stage}" "${ARGS[@]}"; then
            echo "" >&2
            echo "pipeline: ${stage} failed after $((SECONDS - t_stage)) s;" \
                "re-run with --from ${stage} once fixed" >&2
            exit 1
        fi
        echo "<== ${stage} done in $((SECONDS - t_stage)) s"
    done
    if ((!DRY_RUN)); then
        echo ""
        echo "pipeline: ${RESOLVED_ID} done in $((SECONDS - t0)) s"
    fi
    exit 0
fi

# ---------------------------------------------------------------------------
# Overlapped: lanes signal each other through marker files.
# ---------------------------------------------------------------------------
MARKS="$(mktemp -d)"
LANE_PIDS=()
cleanup() {
    local pid
    for pid in "${LANE_PIDS[@]}"; do
        kill "${pid}" 2>/dev/null || true
    done
    rm -rf "${MARKS}"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

mark() { touch "${MARKS}/$1"; }

# Block until marker $1 exists; give up when another lane failed.
wait_for() {
    while [[ ! -e "${MARKS}/$1" ]]; do
        [[ -e "${MARKS}/FAILED" ]] && return 1
        sleep 2
    done
}

# run <tag> <stage> [<chunk>]: one watod run, its output prefixed with the tag.
# A failure is recorded for the other lanes.
run() {
    local tag="$1" stage="$2" chunk="${3:-}" t
    stage_args "${stage}" "${chunk}"
    if [[ "${stage}" == lidar_preprocessing && -z "${chunk}" ]]; then
        # The bag-level Steps D-F, redone when older than the chunks' A-C;
        # never forced, which would redo every chunk's A-C.
        ARGS+=(--workers "${LIDAR_BAG_WORKERS}")
    else
        if forced "${stage}"; then
            ARGS+=(--force)
        fi
        if [[ "${stage}" == lidar_preprocessing ]]; then
            ARGS+=(--no-proposals) # Steps A-C; E and F are bag-level
        fi
    fi
    echo "==> ${tag} ($(code_of "${stage}")): watod run ${stage} ${ARGS[*]}"
    if ((DRY_RUN)); then
        return 0
    fi
    t=${SECONDS}
    # stdin from /dev/null: concurrent `docker compose run`s must not share
    # (or allocate) a TTY.
    if ! bash "${SCRIPTS_DIR}/watod-run.sh" "${stage}" "${ARGS[@]}" </dev/null 2>&1 |
        sed -u "s/^/[${tag}] /"; then
        echo "${tag}" >"${MARKS}/FAILED"
        echo "pipeline: ${tag} failed after $((SECONDS - t)) s" >&2
        return 1
    fi
    echo "<== ${tag} done in $((SECONDS - t)) s"
}

if in_range ingest; then
    run ingest ingest || exit 1
fi

# The chunks ingest wrote (its per-chunk manifest.json marks a finished chunk).
CHUNK_ROOT="${WATO_WORLD_DIR}/data/artifacts/raw/${RESOLVED_ID}/chunks"
CHUNKS=()
if [[ -d "${CHUNK_ROOT}" ]]; then
    while IFS= read -r c; do
        CHUNKS+=("${c}")
    done < <(find "${CHUNK_ROOT}" -mindepth 2 -maxdepth 2 -name manifest.json \
        -printf '%h\n' | xargs -r -n1 basename | sort)
fi
if ((${#CHUNKS[@]} == 0)); then
    if ((DRY_RUN)); then
        CHUNKS=("<chunk>")
    else
        echo "pipeline: no ingested chunks under ${CHUNK_ROOT}" >&2
        exit 1
    fi
fi
echo "  ${#CHUNKS[@]} chunk(s): ${CHUNKS[*]}"

# A stage outside --from/--to counts as done.
for stage in "${STAGES[@]}"; do
    if ! in_range "${stage}"; then
        mark "${stage}"
        for c in "${CHUNKS[@]}"; do mark "${stage}.${c}"; done
    fi
done

if in_range lidar_preprocessing; then
    laser_path || exit 1
fi

lane_lidar() {
    local c
    if in_range lidar_preprocessing; then
        for c in "${CHUNKS[@]}"; do
            run "lidar ${c}" lidar_preprocessing "${c}" || return 1
            mark "lidar_preprocessing.${c}"
        done
        run "lidar bag" lidar_preprocessing || return 1
    fi
    mark lidar_preprocessing
}

# lane_gpu <k>: chunks k, k + GPU_LANES, ...
lane_gpu() {
    local c i
    for ((i = $1; i < ${#CHUNKS[@]}; i += GPU_LANES)); do
        c="${CHUNKS[$i]}"
        wait_for "lidar_preprocessing.${c}" || return 1
        if in_range perception_2d; then
            run "perception ${c}" perception_2d "${c}" || return 1
            mark "perception_2d.${c}"
        fi
        if in_range detection_3d; then
            run "detection ${c}" detection_3d "${c}" || return 1
            mark "detection_3d.${c}"
        fi
    done
}

lane_labels() {
    local c
    for c in "${CHUNKS[@]}"; do
        wait_for "perception_2d.${c}" || return 1
        if in_range semantic_lifting; then
            run "lifting ${c}" semantic_lifting "${c}" || return 1
            mark "semantic_lifting.${c}"
        fi
        if in_range proposal_generation; then
            wait_for lidar_preprocessing || return 1
            wait_for "detection_3d.${c}" || return 1
            run "proposals ${c}" proposal_generation "${c}" || return 1
            mark "proposal_generation.${c}"
        fi
    done
}

if ((DRY_RUN)); then
    # Print each lane's commands in order.
    lane_lidar
    for c in "${CHUNKS[@]}"; do mark "lidar_preprocessing.${c}"; done
    for ((k = 0; k < GPU_LANES; k++)); do lane_gpu "${k}"; done
    for c in "${CHUNKS[@]}"; do mark "perception_2d.${c}" "detection_3d.${c}"; done
    lane_labels
else
    lane_lidar &
    LANE_PIDS+=($!)
    for ((k = 0; k < GPU_LANES; k++)); do
        lane_gpu "${k}" &
        LANE_PIDS+=($!)
    done
    lane_labels &
    LANE_PIDS+=($!)
    failed=0
    for pid in "${LANE_PIDS[@]}"; do
        wait "${pid}" || failed=1
    done
    LANE_PIDS=()
    if ((failed)) || [[ -e "${MARKS}/FAILED" ]]; then
        echo "" >&2
        echo "pipeline: $(cat "${MARKS}/FAILED" 2>/dev/null || echo "a lane") failed;" \
            "re-run once fixed (finished chunks are skipped)" >&2
        exit 1
    fi
fi

for stage in tracking label_refinement; do
    if in_range "${stage}"; then
        run "${stage}" "${stage}" || exit 1
    fi
done

if ((!DRY_RUN)); then
    echo ""
    echo "pipeline: ${RESOLVED_ID} done in $((SECONDS - t0)) s"
fi
