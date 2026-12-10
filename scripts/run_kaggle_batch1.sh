#!/usr/bin/env bash
# Kaggle GPU T4 x2 Batch 1:
#   - cuda:0 -> TQC Base Seed 0 (1,000,000 timesteps)
#   - cuda:1 -> TQC Base Seed 1 (1,000,000 timesteps)
#   - Post-run: Random policy baseline (50 eps) + MP4 rollout videos

set -euo pipefail

OUTPUT_ROOT="${OUTPUT_ROOT:-results}"
RUNS_DIR="${OUTPUT_ROOT}/runs"
LOGS_DIR="${OUTPUT_ROOT}/launcher_logs"
mkdir -p "${RUNS_DIR}" "${LOGS_DIR}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

echo "[batch1] Launching Seed 0 on cuda:0 and Seed 1 on cuda:1..."

python scripts/train.py \
    --config configs/tqc_base.yaml \
    --seed 0 \
    --device cuda:0 \
    --output-dir "${RUNS_DIR}" \
    > "${LOGS_DIR}/tqc_base_seed0.log" 2>&1 &
PID_GPU0=$!

python scripts/train.py \
    --config configs/tqc_base.yaml \
    --seed 1 \
    --device cuda:1 \
    --output-dir "${RUNS_DIR}" \
    > "${LOGS_DIR}/tqc_base_seed1.log" 2>&1 &
PID_GPU1=$!

wait "${PID_GPU0}"
STATUS_GPU0=$?
wait "${PID_GPU1}"
STATUS_GPU1=$?

if [[ "${STATUS_GPU0}" -ne 0 || "${STATUS_GPU1}" -ne 0 ]]; then
    echo "[batch1] Training failed (GPU0=${STATUS_GPU0}, GPU1=${STATUS_GPU1}). Tail of logs:"
    echo "--- Seed 0 (cuda:0) ---"
    tail -n 40 "${LOGS_DIR}/tqc_base_seed0.log" || true
    echo "--- Seed 1 (cuda:1) ---"
    tail -n 40 "${LOGS_DIR}/tqc_base_seed1.log" || true
    exit 1
fi

echo "[batch1] Running empirical random policy baseline (50 episodes)..."
python src/evaluation/evaluate.py \
    --mode random \
    --env-id HalfCheetah-v4 \
    --n-episodes 50 \
    --seed 0 \
    --output "${OUTPUT_ROOT}/baselines/random_policy.json"

echo "[batch1] Evaluating trained Seed 0 and Seed 1 checkpoints (20 episodes each)..."
for SEED in 0 1; do
    python src/evaluation/evaluate.py \
        --mode eval \
        --run-dir "${RUNS_DIR}/tqc_base_seed${SEED}" \
        --n-episodes 20 \
        --seed 100 \
        --device cuda:0
done

echo "[batch1] Recording presentation MP4 rollouts (non-fatal if headless GL unavailable)..."
MUJOCO_GL=osmesa python src/evaluation/evaluate.py \
    --mode video \
    --env-id HalfCheetah-v4 \
    --seed 0 \
    --output "${OUTPUT_ROOT}/videos/random_policy.mp4" \
    || echo "[batch1] Warning: headless video rendering skipped (record MP4s locally from downloaded checkpoints)."

MUJOCO_GL=osmesa python src/evaluation/evaluate.py \
    --mode video \
    --run-dir "${RUNS_DIR}/tqc_base_seed0" \
    --seed 0 \
    --device cuda:0 \
    --output "${OUTPUT_ROOT}/videos/tqc_seed0_nominal.mp4" \
    || echo "[batch1] Warning: headless video rendering skipped (record MP4s locally from downloaded checkpoints)."

echo "[batch1] Completed successfully."
