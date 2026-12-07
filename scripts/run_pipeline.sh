#!/usr/bin/env bash
# ==============================================================================
# SPWM Pipeline Runner (v0.16.2)
# Execution helper for:
#   1. sim-data   : Headless Unity batch generation of trajectories
#   2. train      : Phase 0 (representation) + Phase 1 (M1) training
#   3. train-m1   : Phase 1 (M1) training from frozen Phase 0 checkpoint
#   4. cw-sa      : Uniform Two-Stage Contact Stabilization (CW -> SA)
#   5. baselines  : Non-spiking comparative baselines
#   6. eval-ssot  : Full v0.16.2 Unity PIL benchmarks & three-regime energy profiling
#   7. figures    : Rebuild canonical TMLR Figures 1-4 from SSOT JSON
#   8. video      : Compose live Unity PIL supplementary videos (generate_supp_videos.py)
#   9. video-mppi : Export and render a single closed-loop MPPI episode video
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/matplotlib

if [[ -f ".venv/bin/activate" ]]; then
    # shellcheck source=/dev/null
    source ".venv/bin/activate"
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
if ! command -v "${PYTHON_BIN}" &>/dev/null; then
    PYTHON_BIN="python3"
fi

UNITY_BIN="${UNITY_BIN:-/Applications/Unity/Hub/Editor/6000.5.7f1/Unity.app/Contents/MacOS/Unity}"
if [[ ! -x "${UNITY_BIN}" ]]; then
    DETECTED_UNITY="$(find /Applications/Unity/Hub/Editor -name "Unity" -type f -perm +111 2>/dev/null | sort -V | tail -n 1 || true)"
    if [[ -n "${DETECTED_UNITY}" && -x "${DETECTED_UNITY}" ]]; then
        UNITY_BIN="${DETECTED_UNITY}"
    fi
fi

DEFAULT_MODEL_VERSION="$("${PYTHON_BIN}" -m spwm.version --format snake)"
DEFAULT_EPOCHS=160
DEFAULT_HORIZON=100
DEFAULT_TOTAL_TRAJECTORIES=4000
DEFAULT_EXPORT_DIR="ExportedTrajectories"
DEFAULT_OUTPUT_DIR="results/videos"
DEFAULT_CONFIG="configs/train_m1.yaml"
DEFAULT_CHECKPOINT="results/v0.16.2_parity/spwm_seed42/checkpoint_phase_4.pt"

find_latest_m1_ckpt_and_cfg() {
    local target_ver="${1:-}"
    if [[ -f "${DEFAULT_CHECKPOINT}" && -f "${DEFAULT_CONFIG}" ]]; then
        echo -e "${DEFAULT_CHECKPOINT}\t${DEFAULT_CONFIG}\t${DEFAULT_MODEL_VERSION}"
        return 0
    fi
    "${PYTHON_BIN}" -c "
import os, re, sys
target_ver = sys.argv[1].strip() if len(sys.argv) > 1 else ''
results_dir = 'results'
if not os.path.isdir(results_dir):
    sys.exit(1)
pattern = re.compile(r'^spwm_v(\d+)_(\d+)_(\d+)_train_m1$')
candidates = []
for entry in os.listdir(results_dir):
    full_path = os.path.join(results_dir, entry)
    m = pattern.match(entry)
    if not m or not os.path.isdir(full_path):
        continue
    ckpt = os.path.join(full_path, 'model.pt')
    cfg = os.path.join(full_path, 'config.yaml')
    if os.path.isfile(ckpt) and os.path.isfile(cfg):
        ver = f'spwm_v{m.group(1)}_{m.group(2)}_{m.group(3)}'
        if target_ver and target_ver != ver:
            continue
        candidates.append((tuple(int(x) for x in m.groups()), ckpt, cfg, ver))
if candidates:
    candidates.sort(key=lambda x: x[0], reverse=True)
    _, ckpt, cfg, ver = candidates[0]
    print(f'{ckpt}\t{cfg}\t{ver}')
    sys.exit(0)
sys.exit(1)
" "${target_ver}"
}

show_help() {
    cat <<EOF
==============================================================================
SPWM Pipeline Runner (v0.16.2)
==============================================================================

Usage: $(basename "$0") <command> [options]

Commands:
  sim-data     Run Unity headless batchmode to generate dataset trajectories.
  train        Train representation (Phase 0) followed by M1 (Phase 1).
  train-m1     Train M1 (Phase 1) using frozen Phase 0 representation.
  cw-sa        Run Uniform CW -> SA contact stabilization (3 seeds).
  baselines    Train non-spiking comparative baselines against SPWM.
  eval-ssot    Run full v0.16.2 Unity PIL benchmarks & three-regime energy profiling.
  figures      Rebuild canonical TMLR Figures 1-4 from SSOT JSON.
  video        Compose canonical live Unity PIL supplementary videos (generate_supp_videos.py).
  video-mppi   Export and render a single closed-loop Latent MPPI episode video.
  all          Run train -> cw-sa -> eval-ssot -> figures -> video.

Options:
  --trajectories <N>     Trajectories for sim-data (default: ${DEFAULT_TOTAL_TRAJECTORIES}).
  --export-dir <path>    Export directory inside sim/ (default: ${DEFAULT_EXPORT_DIR}).
  --epochs <N>           Epochs for training (default: ${DEFAULT_EPOCHS}).
  --config <path>        Path to experiment config.yaml.
  --checkpoint <path>    Path to model checkpoint (.pt).
  --model-version <tag>  Model version tag (default: ${DEFAULT_MODEL_VERSION}).
  --trajectory-id <ID>   Trajectory ID for video-mppi (default: 3622).
  --horizon <H>          Rollout horizon for video-mppi (default: ${DEFAULT_HORIZON}).
  --unity-port <port>    Unity PIL TCP bridge port (default: 5555).
  --device <cpu|mps|cuda> Target compute device (default: cpu).
  --output-video <path>  Output MP4 path for video-mppi.
  --output-dir <path>    Output directory for videos (default: ${DEFAULT_OUTPUT_DIR}).
  --logfile <path>       Unity batch export logfile (default: export_sim.log).
  --from-scratch         Force M1 training from scratch instead of resuming.
  -h, --help             Show this help message.
EOF
}

run_sim_data() {
    local trajectories="${TOTAL_TRAJECTORIES:-$DEFAULT_TOTAL_TRAJECTORIES}"
    local export_dir="${EXPORT_DIR:-$DEFAULT_EXPORT_DIR}"
    local logfile="${LOGFILE:-export_sim.log}"
    local sim_path="${PROJECT_ROOT}/sim"

    if [[ ! -x "${UNITY_BIN}" ]]; then
        echo "Error: Unity binary not found or not executable at '${UNITY_BIN}'." >&2
        exit 1
    fi

    echo ">>> Exporting ${trajectories} Unity trajectories to sim/${export_dir}..."
    "${UNITY_BIN}" \
        -batchmode \
        -projectPath "${sim_path}" \
        -executeMethod SPWM.Editor.GhostVisualizerSceneBuilder.HeadlessBatchExport \
        -totalTrajectories "${trajectories}" \
        -exportDir "${export_dir}" \
        -logfile "${logfile}" \
        -quit
}

ensure_simulation_trajectories() {
    local traj_count
    traj_count=$(find "sim/ExportedTrajectories" -maxdepth 1 -name "trajectory_*.json*" 2>/dev/null | wc -l | tr -d ' ')
    if [[ -z "${traj_count}" || "${traj_count}" -eq 0 ]]; then
        echo ">>> No simulation trajectories found; generating via Unity headless simulation..."
        run_sim_data
    else
        echo ">>> Found ${traj_count} trajectories in sim/ExportedTrajectories."
    fi
}

run_train() {
    local epochs="${EPOCHS:-$DEFAULT_EPOCHS}"
    local cfg="${CONFIG_PATH:-}"
    local ckpt="${CHECKPOINT_PATH:-}"

    if [[ -n "${ckpt}" ]]; then
        ensure_simulation_trajectories
        "${PYTHON_BIN}" experiments/training/train.py \
            --config "${cfg:-configs/train_m1.yaml}" \
            --mode "train_m1" \
            --epochs "${epochs}" \
            --checkpoint "${ckpt}"
        return 0
    fi

    ensure_simulation_trajectories
    "${PYTHON_BIN}" experiments/training/train.py \
        --config "${cfg:-configs/train_representation.yaml}" \
        --mode "train_representation" \
        --epochs "${epochs}"

    "${PYTHON_BIN}" experiments/training/train.py \
        --config "${cfg:-configs/train_m1.yaml}" \
        --mode "train_m1" \
        --epochs "${EPOCHS:-240}"
}

run_train_m1() {
    local epochs="${EPOCHS:-240}"
    local cfg="${CONFIG_PATH:-configs/train_m1.yaml}"
    local ckpt="${CHECKPOINT_PATH:-}"
    local from_scratch="${FROM_SCRATCH:-0}"

    ensure_simulation_trajectories
    local m1_cmd=("${PYTHON_BIN}" "experiments/training/train.py" "--config" "${cfg}" "--mode" "train_m1" "--epochs" "${epochs}" "--weighted-sampling")
    [[ -n "${ckpt}" ]] && m1_cmd+=("--checkpoint" "${ckpt}")
    [[ "${from_scratch}" -eq 1 ]] && m1_cmd+=("--from-scratch")
    "${m1_cmd[@]}"
}

run_cw_sa() {
    local device="${DEVICE:-cpu}"
    ensure_simulation_trajectories
    PYTHONPATH=. "${PYTHON_BIN}" experiments/training/train_m1_contact_stabilization.py --preset v0.16.2 --device "${device}"
}

run_baselines() {
    exec "${SCRIPT_DIR}/run_baselines.sh" "$@"
}

run_eval_ssot() {
    local port="${UNITY_PORT:-5555}"
    local device="${DEVICE:-cpu}"
    ensure_simulation_trajectories
    PYTHONPATH=. "${PYTHON_BIN}" scripts/eval/run_phase3a_nominal_n300.py --unity-port "${port}" --device "${device}"
    PYTHONPATH=. "${PYTHON_BIN}" scripts/eval/run_phase3b_tables_2_3_4_5.py --unity-port "${port}" --device "${device}"
    PYTHONPATH=. "${PYTHON_BIN}" experiments/eval/profile_energy_sops.py --three-regime
    PYTHONPATH=. "${PYTHON_BIN}" scripts/eval/run_task_b_eval_and_fig3.py --unity-port "${port}" --device "${device}"
    PYTHONPATH=. "${PYTHON_BIN}" scripts/eval/run_task_a_long_horizon_100step.py --unity-port "${port}" --device "${device}"
    PYTHONPATH=. "${PYTHON_BIN}" scripts/eval/run_task_a_followup_phi_all.py --unity-port "${port}" --device "${device}"
}

run_figures() {
    PYTHONPATH=. "${PYTHON_BIN}" scripts/figures/build_all_figs.py
}

run_video() {
    PYTHONPATH=. "${PYTHON_BIN}" scripts/generate_supp_videos.py
}

run_video_mppi() {
    local horizon="${HORIZON:-$DEFAULT_HORIZON}"
    local traj_id="${TRAJECTORY_ID:-3622}"
    local out_dir="${OUTPUT_DIR:-$DEFAULT_OUTPUT_DIR}"
    local json_file="${JSON_FILE:-sim/Assets/StreamingAssets/trajectory_ghost_mppi.json}"

    local ckpt="${CHECKPOINT_PATH:-}"
    local cfg="${CONFIG_PATH:-}"
    local ver="${MODEL_VERSION:-}"

    if [[ -z "${ckpt}" || -z "${cfg}" ]]; then
        local detected
        if detected="$(find_latest_m1_ckpt_and_cfg "${ver}")"; then
            [[ -z "${ckpt}" ]] && ckpt="$(echo "${detected}" | cut -f1)"
            [[ -z "${cfg}" ]] && cfg="$(echo "${detected}" | cut -f2)"
            [[ -z "${ver}" ]] && ver="$(echo "${detected}" | cut -f3)"
        else
            echo "Error: Could not resolve M1 checkpoint and config." >&2
            exit 1
        fi
    fi

    [[ -z "${ver}" ]] && ver="${DEFAULT_MODEL_VERSION}"
    local output_video="${OUTPUT_VIDEO:-${out_dir}/${ver}_mppi_control.mp4}"

    mkdir -p "$(dirname "${json_file}")" "$(dirname "${output_video}")"
    PYTHONPATH=. "${PYTHON_BIN}" experiments/export/export_mppi_trajectory.py \
        --checkpoint "${ckpt}" \
        --config "${cfg}" \
        --trajectory-id "${traj_id}" \
        --horizon "${horizon}" \
        --model-version "${ver}_mppi" \
        --output "${json_file}"

    PYTHONPATH=. "${PYTHON_BIN}" scripts/video/render_simulation_video.py \
        --json-file "${json_file}" \
        --output "${output_video}" \
        --horizon "${horizon}"
}

if [[ $# -eq 0 ]]; then
    show_help
    exit 0
fi

COMMAND="$1"
shift

if [[ "${COMMAND}" == "baselines" || "${COMMAND}" == "baseline" || "${COMMAND}" == "run-baselines" || "${COMMAND}" == "run_baselines" ]]; then
    run_baselines "$@"
    exit 0
fi

TOTAL_TRAJECTORIES=""
EXPORT_DIR=""
LOGFILE=""
EPOCHS=""
CONFIG_PATH=""
CHECKPOINT_PATH=""
MODEL_VERSION=""
HORIZON=""
JSON_FILE=""
OUTPUT_VIDEO=""
OUTPUT_DIR=""
TRAJECTORY_ID=""
FROM_SCRATCH=""
UNITY_PORT=""
DEVICE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --trajectories|-t) TOTAL_TRAJECTORIES="$2"; shift 2 ;;
        --trajectory-id) TRAJECTORY_ID="$2"; shift 2 ;;
        --export-dir) EXPORT_DIR="$2"; shift 2 ;;
        --logfile) LOGFILE="$2"; shift 2 ;;
        --epochs) EPOCHS="$2"; shift 2 ;;
        --config|--config-a) CONFIG_PATH="$2"; shift 2 ;;
        --checkpoint|--checkpoint-a|-a) CHECKPOINT_PATH="$2"; shift 2 ;;
        --model-version|--model-version-a) MODEL_VERSION="$2"; shift 2 ;;
        --horizon) HORIZON="$2"; shift 2 ;;
        --from-scratch) FROM_SCRATCH=1; shift 1 ;;
        --json-file) JSON_FILE="$2"; shift 2 ;;
        --output-video) OUTPUT_VIDEO="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        --unity-port) UNITY_PORT="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        -h|--help) show_help; exit 0 ;;
        *) echo "Unknown option: $1" >&2; show_help; exit 1 ;;
    esac
done

case "${COMMAND}" in
    sim-data|sim_data|export-data|export_data|data) run_sim_data ;;
    1|train) run_train ;;
    train-m1|train_m1|m1) run_train_m1 ;;
    cw-sa|cw_sa) run_cw_sa ;;
    eval-ssot|eval_ssot) run_eval_ssot ;;
    figures|figs) run_figures ;;
    2|video) run_video ;;
    video-mppi|mppi-video|mppi) run_video_mppi ;;
    all)
        run_train
        run_cw_sa
        run_eval_ssot
        run_figures
        run_video
        ;;
    -h|--help|help) show_help ;;
    *) echo "Error: Unknown command '${COMMAND}'" >&2; show_help; exit 1 ;;
esac
