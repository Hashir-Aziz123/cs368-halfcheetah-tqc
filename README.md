# CS-368 Reinforcement Learning Semester Project: HalfCheetah-v4 with TQC

Reproducible experimental pipeline for solving Gymnasium MuJoCo `HalfCheetah-v4` using **Truncated Quantile Critics (TQC)** via `stable-baselines3` and `sb3-contrib`, with `VecNormalize` observation/reward preprocessing, multi-seed convergence analysis, hyperparameter sensitivity sweeps, zero-shot MuJoCo physics robustness stress tests, and publication-grade 300 DPI plotting.

## Repository Structure

```text
.
├── configs/
│   ├── tqc_base.yaml             # Base TQC hyperparameters (1M steps)
│   └── tqc_sweeps.yaml           # 4 sensitivity sweep overrides (500k steps each)
├── src/
│   ├── config.py                 # YAML loading and deep-merge utilities
│   ├── envs/
│   │   ├── make_env.py           # Vectorized env factory and VecNormalize handling
│   │   └── wrappers.py           # MuJoCoPhysicsPerturbationWrapper (mass & friction)
│   ├── algorithms/
│   │   └── tqc_builder.py        # TQC factory, SB3 logger, and VecNormalize callbacks
│   ├── evaluation/
│   │   ├── evaluate.py           # Deterministic eval, random baseline, MP4 capture
│   │   └── robustness.py         # Mass/friction perturbation grid runner
│   └── plotting/
│       └── generate_plots.py     # 300 DPI Matplotlib figures and summary tables
├── scripts/
│   ├── train.py                  # Unified CLI training entry point
│   ├── run_kaggle_batch1.sh      # Dual-T4 parallel run: Seed 0 + Seed 1 + baselines/videos
│   └── run_kaggle_batch2.sh      # Dual-T4 parallel run: Seed 2 + 4 hyperparameter sweeps
├── results/                      # Checkpoints, VecNormalize stats, CSVs, plots, videos
├── requirements.txt
└── README.md
```

## Local Setup

Python 3.10–3.12 is recommended for PyTorch and MuJoCo wheel compatibility.

```bash
# Using uv (recommended)
uv venv --python 3.12 .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

uv pip install -r requirements.txt
```

Or with standard `pip`:

```bash
python -m venv .venv
pip install -r requirements.txt
```

## Quick Smoke Test (End-to-End Verification)

Verify training, checkpoint + `VecNormalize` saving, deterministic evaluation, random baseline, physics perturbation robustness, and plotting in under 2 minutes:

```bash
python scripts/train.py \
    --config configs/tqc_base.yaml \
    --seed 0 \
    --device cpu \
    --total-timesteps 5000 \
    --learning-starts 500 \
    --eval-freq 2500 \
    --n-eval-episodes 3 \
    --save-freq 5000 \
    --output-dir results/smoke_test/runs

python src/evaluation/evaluate.py \
    --mode random \
    --n-episodes 10 \
    --seed 0 \
    --output results/smoke_test/baselines/random_policy.json

python src/evaluation/evaluate.py \
    --mode eval \
    --run-dir results/smoke_test/runs/tqc_base_seed0 \
    --n-episodes 5 \
    --device cpu

python src/evaluation/robustness.py \
    --runs-root results/smoke_test/runs \
    --output-dir results/smoke_test/robustness \
    --scales 0.7 1.0 1.3 \
    --n-episodes 2 \
    --device cpu

python src/plotting/generate_plots.py \
    --runs-root results/smoke_test/runs \
    --random-baseline results/smoke_test/baselines/random_policy.json \
    --robustness-csv results/smoke_test/robustness/robustness_summary.csv \
    --output-dir results/smoke_test/plots \
    --tables-dir results/smoke_test/tables
```

## Full Experimental Reproduction on Kaggle (`GPU T4 x2`)

1. Create a Kaggle Notebook with **Accelerator: GPU T4 x2** and **Internet: On**.
2. Clone or upload this repository into `/kaggle/working/project` and install dependencies:
   ```bash
   pip install -q -r requirements.txt
   ```
3. **Notebook Run 1 (`Save & Run All`):** Run Seed 0 (`cuda:0`) and Seed 1 (`cuda:1`) in parallel, plus the 50-episode Random Policy baseline and MP4 rollout videos:
   ```bash
   bash scripts/run_kaggle_batch1.sh
   ```
4. **Notebook Run 2 (`Save & Run All`):** Run Seed 2 (`cuda:0`), `lr_1e-4` (`cuda:0`), and `lr_1e-3`, `drop_quantiles_0`, `drop_quantiles_5` (`cuda:1`):
   ```bash
   bash scripts/run_kaggle_batch2.sh
   ```
5. **Post-Processing (Robustness Suite & Publication Figures):**
   Merge the `results/runs/` folders from Batch 1 and Batch 2 into a single `results/runs/` directory, then execute:
   ```bash
   python src/evaluation/robustness.py \
       --runs-root results/runs \
       --pattern "tqc_base_seed*" \
       --output-dir results/robustness \
       --n-episodes 10 \
       --device cuda:0

   python src/plotting/generate_plots.py \
       --runs-root results/runs \
       --random-baseline results/baselines/random_policy.json \
       --robustness-csv results/robustness/robustness_summary.csv \
       --output-dir results/plots \
       --tables-dir results/tables
   ```

## Generated Figures and Tables

All figures are saved at **300 DPI** under `results/plots/` using the colorblind-friendly Okabe-Ito palette:
- `fig1_learning_curves.png`: Multi-seed TQC evaluation return (mean ± std) vs. PPO/SAC literature benchmarks and empirical Random Policy.
- `fig2_training_diagnostics.png`: Critic loss, actor loss, and entropy coefficient (`alpha`) trajectories across seeds.
- `fig3_baseline_comparison.png`: Bar chart with error bars comparing Random Policy, PPO (RL Zoo3), Vanilla SAC (RL Zoo3), and TQC, accompanied by `results/tables/benchmark_summary.md` and `.csv`.
- `fig4_hyperparameter_sensitivity.png`: Learning rate (`1e-4`, `3e-4`, `1e-3`) and quantile truncation (`drop=0, 2, 5`) sensitivity curves at 500k timesteps.
- `fig5_robustness_analysis.png`: 1D body-mass/geom-friction degradation curves and 2D Mass × Friction return heatmap across `[0.7, 0.85, 1.0, 1.15, 1.3]`.

## Key Implementation Notes

- **VecNormalize Synchronization:** Training environments normalize observations and rewards (`training=True, norm_reward=True`). `VecNormalizeEvalCallback` synchronizes running observation statistics before every periodic evaluation and saves `best_vecnormalize.pkl` alongside `best_model.zip`. All offline evaluation and robustness scripts load saved statistics with `training=False` and `norm_reward=False` so reported returns are unnormalized environment rewards.
- **Checkpoint Resuming:** Pass `--resume-from <path/to/model.zip>` to `scripts/train.py` to continue training; paired `VecNormalize` statistics are auto-detected or can be specified via `--resume-vecnormalize`.
