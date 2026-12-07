#!/usr/bin/env bash
# ==============================================================================
# SpikeWM Unified Reproducibility Pipeline (v1.0.0)
#
# Linear end-to-end execution roadmap for a fresh checkout:
#   1. verify       : AST anti-fallback check + offline unit/contract test suite
#   2. sim-data     : Headless Unity 6000.5.7f1 export of 4,000 trajectories
#   3. train-stage1 : From-scratch Phase 0 + Phase 1 (spwm, spwm_lif, ann_rate)
#                     and pre-training of non-spiking baselines (3 seeds)
#   4. train-stage2 : Stage-2 CW->SA stabilization (spwm, spwm_lif, ann_rate)
#                     + DeepGRU eq_s Train-only ClosedLoopBuffer + RSSM CW-FT
#   5. train        : Convenience alias running train-stage1 -> train-stage2
#   6. eval-pil     : Unity PhysX 4 PIL evaluation on Test [3600, 3699]
#                     (Tables 2, 4, 5: 31_nominal, noise1pct_foff, ood_480kg,
#                      100_all, 100_window; --include-baselines adds RSSM/BC/Oracle)
#   7. eval-offline : Table 3 open-loop rollout, Table 11 paired stats/forensics,
#                     Table 6 three-regime 20 Hz energy, and Table 8 diagnostics
#   8. eval-ablations: Table 7 Val N=50 w_null sweep + Table 8 post-SA diagnostics
#   9. figures      : Rebuild canonical TMLR publication Figures 1-4
#  10. video        : Compose the 4 TMLR demo videos (scripts/video/generate_demo_videos.py)
#  11. all          : Run verify -> sim-data -> train -> eval-pil -> eval-offline -> figures
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -f ".venv/bin/activate" ]]; then
    # shellcheck source=/dev/null
    source ".venv/bin/activate"
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
if ! command -v "${PYTHON_BIN}" &>/dev/null; then
    PYTHON_BIN="python3"
fi

resolve_device() {
    if [[ -n "${DEVICE:-}" ]]; then
        echo "${DEVICE}"
        return 0
    fi
    "${PYTHON_BIN}" -c "import torch; print('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))"
}

resolve_unity_bin() {
    if [[ -n "${UNITY_BIN:-}" && -x "${UNITY_BIN}" ]]; then
        echo "${UNITY_BIN}"
        return 0
    fi
    if command -v Unity &>/dev/null; then
        command -v Unity
        return 0
    fi
    local candidates=(
        "/Applications/Unity/Hub/Editor/6000.5.7f1/Unity.app/Contents/MacOS/Unity"
        "${HOME}/Unity/Hub/Editor/6000.5.7f1/Editor/Unity"
        "C:/Program Files/Unity/Hub/Editor/6000.5.7f1/Editor/Unity.exe"
    )
    for cand in "${candidates[@]}"; do
        if [[ -x "${cand}" ]]; then
            echo "${cand}"
            return 0
        fi
    done
    return 1
}

PARITY_DIR="results/v0.16.2_parity"
BASELINES_DIR="results/baselines"
TEST_OUT="${PARITY_DIR}/test_n100"

DEFAULT_SEEDS="42 101 2024"
DEFAULT_ARCHS="spwm spwm_lif ann_rate deep_gru"
DEFAULT_TOTAL_TRAJECTORIES=4000
DEFAULT_EXPORT_DIR="ExportedTrajectories"
DEFAULT_UNITY_PORT=55556
DEFAULT_NUM_EPISODES=100

show_help() {
    cat <<EOF
==============================================================================
SpikeWM Unified Reproducibility Pipeline (v1.0.0)
==============================================================================

Usage: $(basename "$0") <command> [options]

Linear Execution Roadmap:
  verify          Run AST anti-fallback scan + offline pytest suite (no Unity).
  sim-data        Export 4,000 trajectories via headless Unity 6000.5.7f1.
  train-stage1    Train Phase 0 + Phase 1 (spwm, spwm_lif, ann_rate) & baselines.
  train-stage2    Run Stage-2 CW->SA stabilization, DeepGRU eq_s & RSSM CW-FT.
  train           Run train-stage1 followed by train-stage2.
  eval-pil        Run Unity PhysX 4 PIL suites on Test [3600, 3699] (Tables 2, 4, 5).
  eval-offline    Run Table 3 open-loop, Table 11 stats, Table 6 energy, Table 8 diag.
  eval-ablations  Run Table 7 Val w_null sweep & Table 8 post-SA diagnostics.
  figures         Rebuild canonical TMLR publication Figures 1-4.
  video           Compose the 4 TMLR supplementary demo videos (scripts/video/generate_demo_videos.py).
  all             Run verify -> sim-data -> train -> eval-pil -> eval-offline -> figures.

Options:
  --seeds "<s1 s2 ...>"    Space-separated seeds (default: "${DEFAULT_SEEDS}").
  --archs "<a1 a2 ...>"    Subset of: spwm spwm_lif ann_rate deep_gru baselines
                           (default: "${DEFAULT_ARCHS}").
  --device <cpu|mps|cuda>  Compute device (default: auto-detect).
  --trajectories <N>       Trajectories for sim-data (default: ${DEFAULT_TOTAL_TRAJECTORIES}).
  --export-dir <dir>       Export directory inside sim/ (default: ${DEFAULT_EXPORT_DIR}).
  --unity-port <port>      Unity PIL TCP bridge port (default: ${DEFAULT_UNITY_PORT}).
  --num-episodes <N>       Test episodes per seed for eval-pil (default: ${DEFAULT_NUM_EPISODES}).
  --include-baselines      Also evaluate Continuous RSSM & classical/BC in eval-pil.
  --logfile <path>         Unity batch export logfile (default: export_sim.log).
  -h, --help               Show this help message.
EOF
}

has_token() {
    local needle="$1"
    local haystack="$2"
    [[ " ${haystack} " == *" ${needle} "* ]]
}

ensure_simulation_trajectories() {
    local traj_count
    traj_count=$(find "sim/ExportedTrajectories" -maxdepth 1 -name "trajectory_*.json*" 2>/dev/null | wc -l | tr -d ' ')
    if [[ -z "${traj_count}" || "${traj_count}" -eq 0 ]]; then
        echo ">>> No simulation trajectories found in sim/ExportedTrajectories; running sim-data..."
        run_sim_data
    else
        echo ">>> Found ${traj_count} trajectories in sim/ExportedTrajectories."
    fi
}

run_verify() {
    echo ">>> [1/2] Running static AST anti-fallback scan..."
    "${PYTHON_BIN}" scripts/scan_fallbacks.py spwm/ experiments/ scripts/
    echo ">>> [2/2] Running offline unit & contract test suite..."
    "${PYTHON_BIN}" -m pytest tests/ --ignore=tests/test_unity_bridge_parity.py -q
}

run_sim_data() {
    local trajectories="${TOTAL_TRAJECTORIES:-$DEFAULT_TOTAL_TRAJECTORIES}"
    local export_dir="${EXPORT_DIR:-$DEFAULT_EXPORT_DIR}"
    local logfile="${LOGFILE:-export_sim.log}"
    local unity_exe
    if ! unity_exe="$(resolve_unity_bin)"; then
        echo "Error: Unity 6000.5.7f1 binary not found. Export UNITY_BIN=/path/to/Unity and retry." >&2
        exit 1
    fi
    echo ">>> Exporting ${trajectories} Unity PhysX 4 trajectories to sim/${export_dir}..."
    "${unity_exe}" \
        -batchmode \
        -projectPath "${PROJECT_ROOT}/sim" \
        -executeMethod SPWM.Editor.GhostVisualizerSceneBuilder.HeadlessBatchExport \
        -totalTrajectories "${trajectories}" \
        -exportDir "${export_dir}" \
        -logfile "${logfile}" \
        -quit
}

train_spwm_phase0_phase1() {
    local arch="$1"
    local seed="$2"
    local rep_cfg="$3"
    local m1_cfg="$4"
    local dev="$5"

    local out_dir="${PARITY_DIR}/${arch}_seed${seed}"
    local p0_dir="${out_dir}/phase0_rep"
    local p1_dir="${out_dir}/phase1_m1"
    local p1_handoff="${out_dir}/checkpoint_phase_1.pt"

    if [[ -f "${p1_handoff}" ]]; then
        echo "[SKIP] ${p1_handoff} already exists."
        return 0
    fi
    mkdir -p "${out_dir}"
    cp "${m1_cfg}" "${out_dir}/config.yaml"

    if [[ ! -f "${p0_dir}/model.pt" ]]; then
        echo ">>> [${arch} seed=${seed}] Phase 0 Representation (${rep_cfg}) on ${dev}..."
        "${PYTHON_BIN}" experiments/training/train.py \
            --config "${rep_cfg}" \
            --mode train_representation \
            --seed "${seed}" \
            --device "${dev}" \
            --output-dir "${p0_dir}"
    fi

    if [[ ! -f "${p1_dir}/model.pt" ]]; then
        echo ">>> [${arch} seed=${seed}] Phase 1 Nominal M1 (${m1_cfg}) on ${dev}..."
        "${PYTHON_BIN}" experiments/training/train.py \
            --config "${m1_cfg}" \
            --mode train_m1 \
            --seed "${seed}" \
            --device "${dev}" \
            --representation-checkpoint "${p0_dir}/model.pt" \
            --output-dir "${p1_dir}"
    fi

    cp "${p1_dir}/model.pt" "${p1_handoff}"
}

run_train_base() {
    local seeds="${SEEDS:-$DEFAULT_SEEDS}"
    local archs="${ARCHS:-$DEFAULT_ARCHS}"
    local dev
    dev="$(resolve_device)"
    ensure_simulation_trajectories

    for SEED in ${seeds}; do
        if has_token "spwm" "${archs}"; then
            train_spwm_phase0_phase1 "spwm" "${SEED}" "configs/train_representation.yaml" "configs/train_m1.yaml" "${dev}"
        fi

        if has_token "spwm_lif" "${archs}"; then
            train_spwm_phase0_phase1 "spwm_lif" "${SEED}" "configs/train_representation_lif.yaml" "configs/train_m1_lif.yaml" "${dev}"
        fi

        if has_token "ann_rate" "${archs}"; then
            local ann_dir="${PARITY_DIR}/ann_rate_seed${SEED}"
            local ann_p1="${ann_dir}/checkpoint_phase_1.pt"
            if [[ -f "${ann_p1}" ]]; then
                echo "[SKIP] ${ann_p1} already exists."
            else
                mkdir -p "${ann_dir}/phase1_ann"
                cp "configs/train_m1.yaml" "${ann_dir}/config.yaml"
                echo ">>> [ann_rate seed=${SEED}] Phase 0 + Phase 1 ANN-Rate ablation on ${dev}..."
                "${PYTHON_BIN}" experiments/training/train_ann_ablation.py \
                    --seed "${SEED}" \
                    --device "${dev}" \
                    --output-dir "${ann_dir}/phase1_ann" \
                    --prod-m1-dir "${PARITY_DIR}/spwm_seed${SEED}/phase1_m1" \
                    --prod-rep-dir "${PARITY_DIR}/spwm_seed${SEED}/phase0_rep"
                cp "${ann_dir}/phase1_ann/ann_rate_m1/model.pt" "${ann_p1}"
            fi
        fi

        if has_token "deep_gru" "${archs}" || has_token "baselines" "${archs}"; then
            local base_dir="${BASELINES_DIR}/seed_${SEED}"
            if [[ -f "${base_dir}/deep_gru/model.pt" ]]; then
                echo "[SKIP] ${base_dir}/deep_gru/model.pt already exists."
            else
                mkdir -p "${base_dir}"
                local ref_ckpt="${PARITY_DIR}/spwm_seed${SEED}/checkpoint_phase_1.pt"
                if [[ -f "${PARITY_DIR}/spwm_seed${SEED}/checkpoint_phase_4.pt" ]]; then
                    ref_ckpt="${PARITY_DIR}/spwm_seed${SEED}/checkpoint_phase_4.pt"
                fi
                echo ">>> [baselines seed=${SEED}] Pre-training comparative baselines on ${dev}..."
                "${PYTHON_BIN}" experiments/training/train_baselines.py \
                    --epochs 60 --patience 10 --total-trajectories "${TOTAL_TRAJECTORIES:-$DEFAULT_TOTAL_TRAJECTORIES}" \
                    --batch-size 32 --seed "${SEED}" --device "${dev}" \
                    --config configs/train_m1.yaml \
                    --checkpoint "${ref_ckpt}" \
                    --m1-metrics results/final_paper_ssot_n300.json \
                    --output-dir "${base_dir}"
            fi
        fi
    done
}

run_train_v0162() {
    local seeds="${SEEDS:-$DEFAULT_SEEDS}"
    local archs="${ARCHS:-$DEFAULT_ARCHS}"
    local dev
    dev="$(resolve_device)"
    ensure_simulation_trajectories

    local cache_main="${PARITY_DIR}/.cache"
    local cache_lif="${PARITY_DIR}/.cache_lif"
    mkdir -p "${cache_main}" "${cache_lif}"

    if [[ -f "${cache_main}/train_packed.pt" && ! -e "${cache_lif}/train_packed.pt" ]]; then
        ln -s "${PROJECT_ROOT}/${cache_main}/train_packed.pt" "${cache_lif}/train_packed.pt"
    fi
    if [[ -f "${cache_main}/val_packed.pt" && ! -e "${cache_lif}/val_packed.pt" ]]; then
        ln -s "${PROJECT_ROOT}/${cache_main}/val_packed.pt" "${cache_lif}/val_packed.pt"
    fi

    for SEED in ${seeds}; do
        if has_token "spwm" "${archs}"; then
            local dir="${PARITY_DIR}/spwm_seed${SEED}"
            if [[ -f "${dir}/checkpoint_phase_4.pt" ]]; then
                echo "[SKIP] ${dir}/checkpoint_phase_4.pt already exists."
            else
                cp configs/train_m1.yaml "${dir}/config.yaml"
                echo ">>> [spwm seed=${SEED}] Stage-2 v0.16.2 CW->SA stabilization on ${dev}..."
                "${PYTHON_BIN}" experiments/training/train_m1_contact_stabilization.py \
                    --preset v0.16.2 --model-type spwm --seeds "${SEED}" --device "${dev}" \
                    --c6b-epochs 50 --f4b-epochs 30 --val-end 3600 \
                    --output-dirs "${SEED}=${dir}" --cache-dir "${cache_main}"
            fi
        fi

        if has_token "spwm_lif" "${archs}"; then
            local dir="${PARITY_DIR}/spwm_lif_seed${SEED}"
            if [[ -f "${dir}/checkpoint_phase_4.pt" ]]; then
                echo "[SKIP] ${dir}/checkpoint_phase_4.pt already exists."
            else
                cp configs/train_m1_lif.yaml "${dir}/config.yaml"
                echo ">>> [spwm_lif seed=${SEED}] Stage-2 v0.16.2 CW->SA stabilization on ${dev}..."
                "${PYTHON_BIN}" experiments/training/train_m1_contact_stabilization.py \
                    --preset v0.16.2 --model-type spwm --seeds "${SEED}" --device "${dev}" \
                    --c6b-epochs 50 --f4b-epochs 30 --val-end 3600 \
                    --output-dirs "${SEED}=${dir}" --cache-dir "${cache_lif}"
            fi
        fi

        if has_token "ann_rate" "${archs}"; then
            local dir="${PARITY_DIR}/ann_rate_seed${SEED}"
            if [[ -f "${dir}/checkpoint_phase_4.pt" ]]; then
                echo "[SKIP] ${dir}/checkpoint_phase_4.pt already exists."
            else
                cp configs/train_m1.yaml "${dir}/config.yaml"
                echo ">>> [ann_rate seed=${SEED}] Stage-2 v0.16.2 CW->SA stabilization on ${dev}..."
                "${PYTHON_BIN}" experiments/training/train_m1_contact_stabilization.py \
                    --preset v0.16.2 --model-type ann_rate --seeds "${SEED}" --device "${dev}" \
                    --c6b-epochs 50 --f4b-epochs 30 --val-end 3600 \
                    --output-dirs "${SEED}=${dir}" --cache-dir "${cache_main}"
            fi
        fi

        if has_token "deep_gru" "${archs}"; then
            local dir="${PARITY_DIR}/deep_gru_seed${SEED}"
            if [[ -f "${dir}/deep_gru/model_best_s.pt" ]]; then
                echo "[SKIP] ${dir}/deep_gru/model_best_s.pt already exists."
            else
                mkdir -p "${dir}"
                echo ">>> [deep_gru seed=${SEED}] Train-only ClosedLoopBuffer eq_s fine-tuning on ${dev}..."
                "${PYTHON_BIN}" experiments/training/train_baselines.py \
                    --models deep_gru \
                    --config configs/train_m1.yaml \
                    --checkpoint "${PARITY_DIR}/spwm_seed${SEED}/checkpoint_phase_4.pt" \
                    --init-checkpoint "${BASELINES_DIR}/seed_${SEED}/deep_gru/model.pt" \
                    --enable-dagger-ar1 --contact-window-loss --selection-metric score_s \
                    --epochs 50 --patience 50 --ar1-target-alpha 0.25 \
                    --device "${dev}" --seed "${SEED}" --output-dir "${dir}"
            fi
        fi

        if has_token "baselines" "${archs}" || [[ "${INCLUDE_BASELINES:-0}" -eq 1 ]]; then
            local rdir="${PARITY_DIR}/rssm_cw_ft_seed${SEED}"
            local rinit="${BASELINES_DIR}/seed_${SEED}/continuous_rssm/model.pt"
            if [[ -f "${BASELINES_DIR}/seed_${SEED}/continuous_rssm/model_pre_dagger_60ep.pt" ]]; then
                rinit="${BASELINES_DIR}/seed_${SEED}/continuous_rssm/model_pre_dagger_60ep.pt"
            fi
            if [[ -f "${rdir}/continuous_rssm/model_best_s.pt" ]]; then
                echo "[SKIP] ${rdir}/continuous_rssm/model_best_s.pt already exists."
            elif [[ -f "${rinit}" ]]; then
                mkdir -p "${rdir}"
                echo ">>> [continuous_rssm CW-FT seed=${SEED}] 50-epoch CW fine-tuning (no DAgger) on ${dev}..."
                "${PYTHON_BIN}" experiments/training/train_baselines.py \
                    --models rssm \
                    --config configs/train_m1.yaml \
                    --checkpoint "${PARITY_DIR}/spwm_seed${SEED}/checkpoint_phase_4.pt" \
                    --init-checkpoint "${rinit}" \
                    --contact-window-loss --selection-metric score_s \
                    --epochs 50 --patience 50 \
                    --device "${dev}" --seed "${SEED}" --output-dir "${rdir}"
            fi
        fi
    done
}

eval_one_pil_model() {
    local arch="$1"
    local seed="$2"
    local cfg="$3"
    local mtype="$4"
    local ckpt="$5"
    local port="$6"
    local num_ep="$7"

    local base="${TEST_OUT}/${arch}_seed${seed}"
    echo "================ TEST [3600, $((3600 + num_ep - 1))] N=${num_ep}: ${arch} seed=${seed} ================"

    if [[ ! -f "${base}/31_nominal/mppi_benchmark_metrics.json" ]]; then
        "${PYTHON_BIN}" experiments/eval/benchmark_mppi_control.py \
            --config "${cfg}" --checkpoint "${ckpt}" --output-dir "${base}/31_nominal" \
            --split test --num-episodes "${num_ep}" --unity-pil --unity-port "${port}" \
            --model-type "${mtype}" --model-label "${arch}_s${seed}_31nom"
    fi

    if [[ ! -f "${base}/noise1pct_foff/mppi_benchmark_metrics.json" ]]; then
        "${PYTHON_BIN}" experiments/eval/benchmark_mppi_control.py \
            --config "${cfg}" --checkpoint "${ckpt}" --output-dir "${base}/noise1pct_foff" \
            --split test --num-episodes "${num_ep}" --unity-pil --unity-port "${port}" \
            --event-noise-prob 0.01 --disable-speckle-filter \
            --model-type "${mtype}" --model-label "${arch}_s${seed}_noise1pct"
    fi

    if [[ ! -f "${base}/ood_480kg/mppi_benchmark_metrics.json" ]]; then
        "${PYTHON_BIN}" scripts/eval/eval_table4_ood_480kg.py \
            --config "${cfg}" --checkpoint "${ckpt}" --output-dir "${base}/ood_480kg" \
            --model-type "${mtype}" --split test --unity-port "${port}" --num-episodes "${num_ep}"
    fi

    if [[ ! -f "${base}/100_all/mppi_benchmark_metrics.json" ]]; then
        "${PYTHON_BIN}" experiments/eval/benchmark_mppi_control.py \
            --config "${cfg}" --checkpoint "${ckpt}" --output-dir "${base}/100_all" \
            --split test --num-episodes "${num_ep}" --unity-pil --unity-port "${port}" \
            --t-start-override 5 --t-end-override 104 --force-phi-all-steps \
            --model-type "${mtype}" --model-label "${arch}_s${seed}_100all"
    fi

    if [[ ! -f "${base}/100_window/mppi_benchmark_metrics.json" ]]; then
        "${PYTHON_BIN}" experiments/eval/benchmark_mppi_control.py \
            --config "${cfg}" --checkpoint "${ckpt}" --output-dir "${base}/100_window" \
            --split test --num-episodes "${num_ep}" --unity-pil --unity-port "${port}" \
            --t-start-override 5 --t-end-override 104 \
            --model-type "${mtype}" --model-label "${arch}_s${seed}_100win"
    fi
}

run_eval_pil() {
    local seeds="${SEEDS:-$DEFAULT_SEEDS}"
    local archs="${ARCHS:-$DEFAULT_ARCHS}"
    local port="${UNITY_PORT:-$DEFAULT_UNITY_PORT}"
    local num_ep="${NUM_EPISODES:-$DEFAULT_NUM_EPISODES}"
    ensure_simulation_trajectories

    for SEED in ${seeds}; do
        if has_token "spwm" "${archs}"; then
            eval_one_pil_model "spwm" "${SEED}" "configs/train_m1.yaml" "spwm" "${PARITY_DIR}/spwm_seed${SEED}/checkpoint_phase_4.pt" "${port}" "${num_ep}"
        fi
        if has_token "spwm_lif" "${archs}"; then
            eval_one_pil_model "spwm_lif" "${SEED}" "configs/train_m1_lif.yaml" "spwm" "${PARITY_DIR}/spwm_lif_seed${SEED}/checkpoint_phase_4.pt" "${port}" "${num_ep}"
        fi
        if has_token "ann_rate" "${archs}"; then
            eval_one_pil_model "ann_rate" "${SEED}" "configs/train_m1.yaml" "ann_rate" "${PARITY_DIR}/ann_rate_seed${SEED}/checkpoint_phase_4.pt" "${port}" "${num_ep}"
        fi
        if has_token "deep_gru" "${archs}"; then
            eval_one_pil_model "deep_gru" "${SEED}" "configs/train_m1.yaml" "deep_gru" "${PARITY_DIR}/deep_gru_seed${SEED}/deep_gru/model_best_s.pt" "${port}" "${num_ep}"
        fi

        if [[ "${INCLUDE_BASELINES:-0}" -eq 1 ]]; then
            local rssm_ckpt="${BASELINES_DIR}/seed_${SEED}/continuous_rssm/model.pt"
            if [[ -f "${BASELINES_DIR}/seed_${SEED}/continuous_rssm/model_pre_dagger_60ep.pt" ]]; then
                rssm_ckpt="${BASELINES_DIR}/seed_${SEED}/continuous_rssm/model_pre_dagger_60ep.pt"
            fi
            if [[ -f "${rssm_ckpt}" && ! -f "${TEST_OUT}/rssm_pre_dagger_seed${SEED}/31_nominal/mppi_benchmark_metrics.json" ]]; then
                "${PYTHON_BIN}" experiments/eval/benchmark_mppi_control.py \
                    --config configs/train_m1.yaml --checkpoint "${rssm_ckpt}" \
                    --output-dir "${TEST_OUT}/rssm_pre_dagger_seed${SEED}/31_nominal" \
                    --split test --num-episodes "${num_ep}" --unity-pil --unity-port "${port}" \
                    --model-type rssm --model-label "rssm_pre_s${SEED}_31nom"
            fi
            local rssm_cw="${PARITY_DIR}/rssm_cw_ft_seed${SEED}/continuous_rssm/model_best_s.pt"
            if [[ -f "${rssm_cw}" && ! -f "${TEST_OUT}/rssm_eq_s_seed${SEED}/31_nominal/mppi_benchmark_metrics.json" ]]; then
                "${PYTHON_BIN}" experiments/eval/benchmark_mppi_control.py \
                    --config configs/train_m1.yaml --checkpoint "${rssm_cw}" \
                    --output-dir "${TEST_OUT}/rssm_eq_s_seed${SEED}/31_nominal" \
                    --split test --num-episodes "${num_ep}" --unity-pil --unity-port "${port}" \
                    --model-type rssm --model-label "rssm_cwft_s${SEED}_31nom"
            fi
        fi
    done

    if [[ "${INCLUDE_BASELINES:-0}" -eq 1 ]]; then
        "${PYTHON_BIN}" experiments/eval/benchmark_classical_and_bc.py \
            --config configs/train_m1.yaml \
            --output-dir "${TEST_OUT}/classical_and_bc" \
            --num-episodes "${num_ep}" --unity-pil --unity-port "${port}"
    fi
}

run_eval_offline() {
    local dev
    dev="$(resolve_device)"
    echo ">>> [1/4] Computing Table 11 paired significance tests & N=300 failure forensics..."
    "${PYTHON_BIN}" scripts/eval/eval_table11_stats_and_forensics.py

    if [[ -f "${PARITY_DIR}/spwm_seed42/checkpoint_phase_4.pt" && -f "${PARITY_DIR}/spwm_seed101/checkpoint_phase_4.pt" && -f "${PARITY_DIR}/spwm_seed2024/checkpoint_phase_4.pt" ]]; then
        ensure_simulation_trajectories
        echo ">>> [2/4] Computing Table 3 open-loop rollout fidelity (N=400) on ${dev}..."
        "${PYTHON_BIN}" scripts/eval/eval_table3_open_loop.py --device "${dev}"
        echo ">>> [3/4] Profiling Table 6 three-regime 20 Hz energy accounting..."
        "${PYTHON_BIN}" experiments/eval/profile_energy_sops.py --three-regime
        echo ">>> [4/4] Computing Table 8 post-SA Jacobian & null-space force diagnostics..."
        "${PYTHON_BIN}" scripts/eval/eval_table7_table8_ablations.py --table 8 --device "${dev}"
    else
        echo ">>> [INFO] Complete 3-seed .pt checkpoints not found; skipping Table 3 rollout, Table 6 live energy, and Table 8 diagnostics (using tracked SSOT metrics)."
    fi
}

run_eval_ablations() {
    local dev
    local port="${UNITY_PORT:-$DEFAULT_UNITY_PORT}"
    dev="$(resolve_device)"
    ensure_simulation_trajectories
    "${PYTHON_BIN}" scripts/eval/eval_table7_table8_ablations.py --table all --device "${dev}" --unity-port "${port}"
}

run_figures() {
    ensure_simulation_trajectories
    "${PYTHON_BIN}" scripts/figures/build_all_figs.py
}

run_video() {
    ensure_simulation_trajectories
    "${PYTHON_BIN}" scripts/video/generate_demo_videos.py
}

if [[ $# -eq 0 ]]; then
    show_help
    exit 0
fi

COMMAND="$1"
shift

SEEDS=""
ARCHS=""
DEVICE=""
TOTAL_TRAJECTORIES=""
EXPORT_DIR=""
UNITY_PORT=""
NUM_EPISODES=""
INCLUDE_BASELINES=0
LOGFILE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --seeds) SEEDS="$2"; shift 2 ;;
        --archs) ARCHS="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --trajectories|-t) TOTAL_TRAJECTORIES="$2"; shift 2 ;;
        --export-dir) EXPORT_DIR="$2"; shift 2 ;;
        --unity-port) UNITY_PORT="$2"; shift 2 ;;
        --num-episodes) NUM_EPISODES="$2"; shift 2 ;;
        --include-baselines) INCLUDE_BASELINES=1; shift 1 ;;
        --logfile) LOGFILE="$2"; shift 2 ;;
        -h|--help) show_help; exit 0 ;;
        *) echo "Unknown option: $1" >&2; show_help; exit 1 ;;
    esac
done

case "${COMMAND}" in
    verify) run_verify ;;
    sim-data|sim_data) run_sim_data ;;
    train-stage1|train_stage1|train-base|train_base) run_train_base ;;
    train-stage2|train_stage2|train-v0162|train_v0162) run_train_v0162 ;;
    train)
        run_train_base
        run_train_v0162
        ;;
    eval-pil|eval_pil) run_eval_pil ;;
    eval-offline|eval_offline) run_eval_offline ;;
    eval-ablations|eval_ablations) run_eval_ablations ;;
    figures|figs) run_figures ;;
    video) run_video ;;
    all)
        run_verify
        run_sim_data
        run_train_base
        run_train_v0162
        run_eval_pil
        run_eval_offline
        run_figures
        ;;
    -h|--help|help) show_help ;;
    *) echo "Error: Unknown command '${COMMAND}'" >&2; show_help; exit 1 ;;
esac
