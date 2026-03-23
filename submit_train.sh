#!/bin/bash
#SBATCH --job-name=mistral_finetune
#SBATCH --partition=gpu              # change to your GPU partition name
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1            # request 1 A100
#SBATCH --mem=64G
#SBATCH --time=06:00:00              # 6 hrs — plenty for 2 epochs
#SBATCH --output=logs/%j_train.out
#SBATCH --error=logs/%j_train.err
#SBATCH --mail-type=BEGIN,END,FAIL   # email when job starts/ends/fails
#SBATCH --mail-user=YOUR_EMAIL@university.edu

# ── Load modules (adjust to your HPC module names) ───────────────────────────
module purge
module load cuda/12.1
module load python/3.11

# ── Activate conda env ────────────────────────────────────────────────────────
source ~/.bashrc
conda activate finetune_env

# ── Navigate to project ───────────────────────────────────────────────────────
cd $SLURM_SUBMIT_DIR

# ── Environment variables ─────────────────────────────────────────────────────
export HF_HOME=$SCRATCH/hf_cache          # cache models in scratch, not home
export TRANSFORMERS_CACHE=$SCRATCH/hf_cache
export HF_DATASETS_CACHE=$SCRATCH/hf_cache
export MLFLOW_TRACKING_URI=$SLURM_SUBMIT_DIR/mlruns
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ── Print job info ────────────────────────────────────────────────────────────
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Start: $(date)"

# ── Run training ──────────────────────────────────────────────────────────────
python train_hpc.py \
    --lora_r 16 \
    --lr 2e-4 \
    --epochs 2 \
    --run_name "run1_baseline"

echo "Done: $(date)"
