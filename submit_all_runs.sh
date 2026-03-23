#!/bin/bash
# submit_all_runs.sh
# Submits all 3 training runs as SLURM jobs.
# Run 2 depends on Run 1 finishing (--dependency=afterok)
# Usage: bash submit_all_runs.sh

set -e

echo "Submitting all 3 training runs..."

# ── Run 1 — baseline ──────────────────────────────────────────────────────────
JOB1=$(sbatch --parsable \
    --job-name=finetune_run1 \
    --partition=gpu \
    --gres=gpu:a100:1 \
    --mem=64G \
    --time=04:00:00 \
    --output=logs/run1_%j.out \
    --error=logs/run1_%j.err \
    --wrap="
        source ~/.bashrc && conda activate finetune_env
        export HF_HOME=\$SCRATCH/hf_cache
        export TRANSFORMERS_CACHE=\$SCRATCH/hf_cache
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        cd \$SLURM_SUBMIT_DIR
        python train_hpc.py --lora_r 16 --lr 2e-4 --epochs 2 --run_name run1_baseline
    "
)
echo "Run 1 submitted: Job $JOB1"

# ── Run 2 — lower LR (starts after Run 1 finishes) ───────────────────────────
JOB2=$(sbatch --parsable \
    --job-name=finetune_run2 \
    --partition=gpu \
    --gres=gpu:a100:1 \
    --mem=64G \
    --time=04:00:00 \
    --output=logs/run2_%j.out \
    --error=logs/run2_%j.err \
    --dependency=afterok:$JOB1 \
    --wrap="
        source ~/.bashrc && conda activate finetune_env
        export HF_HOME=\$SCRATCH/hf_cache
        export TRANSFORMERS_CACHE=\$SCRATCH/hf_cache
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        cd \$SLURM_SUBMIT_DIR
        python train_hpc.py --lora_r 16 --lr 5e-5 --epochs 2 --run_name run2_low_lr
    "
)
echo "Run 2 submitted: Job $JOB2 (starts after Job $JOB1)"

# ── Run 3 — best config, 3 epochs ────────────────────────────────────────────
JOB3=$(sbatch --parsable \
    --job-name=finetune_run3 \
    --partition=gpu \
    --gres=gpu:a100:1 \
    --mem=64G \
    --time=06:00:00 \
    --output=logs/run3_%j.out \
    --error=logs/run3_%j.err \
    --dependency=afterok:$JOB2 \
    --wrap="
        source ~/.bashrc && conda activate finetune_env
        export HF_HOME=\$SCRATCH/hf_cache
        export TRANSFORMERS_CACHE=\$SCRATCH/hf_cache
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        cd \$SLURM_SUBMIT_DIR
        python train_hpc.py --lora_r 16 --lr 2e-4 --epochs 3 --run_name run3_best
    "
)
echo "Run 3 submitted: Job $JOB3 (starts after Job $JOB2)"

echo ""
echo "All 3 jobs queued. Monitor with:"
echo "  squeue -u \$USER"
echo "  tail -f logs/run1_${JOB1}.out"
