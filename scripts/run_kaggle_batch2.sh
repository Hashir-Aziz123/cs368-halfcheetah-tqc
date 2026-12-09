#!/usr/bin/env bash
# Kaggle GPU T4 x2 Batch 2 (balanced 1.5M timesteps per GPU):
#   - cuda:0 -> TQC Base Seed 2 (1,000,000 steps) + Sweep lr_1e-4 (500,000 steps)
#   - cuda:1 -> Sweep lr_1e-3 (500k) + Sweep drop_quantiles_0 (500k) + Sweep drop_quantiles_5 (500k)

set -euo pipefail

OUTPUT_ROOT="${OUTPUT_ROOT:-results}"
RUNS_DIR="${OUTPUT_ROOT}/runs"
LOGS_DIR="${OUTPUT_ROOT}/launcher_logs"
mkdir -p "${RUNS_DIR}" "${LOGS_DIR}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

run_gpu0_queue() {
    python scripts/train.py \
        --config configs/tqc_base.yaml \
        --seed 2 \
        --device cuda:0 \
        --output-dir "${RUNS_DIR}" \
        > "${LOGS_DIR}/tqc_base_seed2.log" 2>&1

    python scripts/train.py \
        --config configs/tqc_base.yaml \
        --sweep-config configs/tqc_sweeps.yaml \
        --sweep lr_1e-4 \
        --seed 0 \
        --device cuda:0 \
        --output-dir "${RUNS_DIR}" \
        > "${LOGS_DIR}/sweep_lr_1e-4_seed0.log" 2>&1
}

run_gpu1_queue() {
    for SWEEP in lr_1e-3 drop_quantiles_0 drop_quantiles_5; do
        python scripts/train.py \
            --config configs/tqc_base.yaml \
            --sweep-config configs/tqc_sweeps.yaml \
            --sweep "${SWEEP}" \
            --seed 0 \
            --device cuda:1 \
            --output-dir "${RUNS_DIR}" \
            > "${LOGS_DIR}/sweep_${SWEEP}_seed0.log" 2>&1
    done
}

echo "[batch2] Launching GPU 0 queue (Seed 2 + lr_1e-4) and GPU 1 queue (3 sweeps)..."
run_gpu0_queue &
PID_GPU0=$!

run_gpu1_queue &
PID_GPU1=$!

wait "${PID_GPU0}"
STATUS_GPU0=$?
wait "${PID_GPU1}"
STATUS_GPU1=$?

if [[ "${STATUS_GPU0}" -ne 0 || "${STATUS_GPU1}" -ne 0 ]]; then
    echo "[batch2] Training failed (GPU0=${STATUS_GPU0}, GPU1=${STATUS_GPU1}). Tail of logs:"
    for LOG_FILE in "${LOGS_DIR}"/*.log; do
        echo "--- ${LOG_FILE} ---"
        tail -n 30 "${LOG_FILE}" || true
    done
    exit 1
fi

echo "[batch2] Evaluating Seed 2 checkpoint..."
python src/evaluation/evaluate.py \
    --mode eval \
    --run-dir "${RUNS_DIR}/tqc_base_seed2" \
    --n-episodes 20 \
    --seed 100 \
    --device cuda:0

echo "[batch2] Completed successfully."
echo "[batch2] Once Batch 1 and Batch 2 runs are merged under ${RUNS_DIR}, run:"
echo "  python src/evaluation/robustness.py --runs-root ${RUNS_DIR} --output-dir ${OUTPUT_ROOT}/robustness --device cuda:0"
echo "  python src/plotting/generate_plots.py --runs-root ${RUNS_DIR} --output-dir ${OUTPUT_ROOT}/plots --tables-dir ${OUTPUT_ROOT}/tables"
