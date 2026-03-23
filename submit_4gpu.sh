#!/bin/bash
#SBATCH --job-name=mistral_finetune_4gpu
#SBATCH --partition=gpu                  # change to your partition name
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4             # 1 process per GPU
#SBATCH --cpus-per-task=8               # 8 CPU cores per GPU process
#SBATCH --gres=gpu:a100:4               # all 4 A100s
#SBATCH --mem=256G
#SBATCH --time=02:00:00                 # 2 hrs covers all 3 runs
#SBATCH --output=logs/%j_%x.out
#SBATCH --error=logs/%j_%x.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=YOUR_EMAIL@university.edu

# ── Modules ───────────────────────────────────────────────────────────────────
module purge
module load cuda/12.1
module load python/3.11

# ── Conda ─────────────────────────────────────────────────────────────────────
source ~/.bashrc
conda activate finetune_env

# ── Paths ─────────────────────────────────────────────────────────────────────
cd $SLURM_SUBMIT_DIR
mkdir -p logs checkpoints

# ── Environment ───────────────────────────────────────────────────────────────
export HF_HOME=$SCRATCH/hf_cache
export TRANSFORMERS_CACHE=$SCRATCH/hf_cache
export HF_DATASETS_CACHE=$SCRATCH/hf_cache
export MLFLOW_TRACKING_URI=$SLURM_SUBMIT_DIR/mlruns
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

# ── Multi-GPU setup ───────────────────────────────────────────────────────────
export MASTER_ADDR=$(hostname)
export MASTER_PORT=29500
export WORLD_SIZE=4
export NCCL_DEBUG=INFO

# ── Print job info ─────────────────────────────────────────────────────────────
echo "========================================"
echo "Job ID    : $SLURM_JOB_ID"
echo "Node      : $SLURMD_NODENAME"
echo "GPUs      : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "Start     : $(date)"
echo "========================================"

# ── Run 1 — baseline lr=2e-4, 2 epochs ───────────────────────────────────────
echo ">>> Starting Run 1: baseline"
torchrun \
    --nproc_per_node=4 \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    train_hpc.py \
    --lora_r 16 \
    --lr 2e-4 \
    --epochs 2 \
    --run_name run1_baseline \
    --multi_gpu

echo ">>> Run 1 done: $(date)"

# ── Run 2 — lower lr=5e-5, 2 epochs ──────────────────────────────────────────
echo ">>> Starting Run 2: low_lr"
torchrun \
    --nproc_per_node=4 \
    --master_addr=$MASTER_ADDR \
    --master_port=$((MASTER_PORT + 1)) \
    train_hpc.py \
    --lora_r 16 \
    --lr 5e-5 \
    --epochs 2 \
    --run_name run2_low_lr \
    --multi_gpu

echo ">>> Run 2 done: $(date)"

# ── Run 3 — best config, 3 epochs ────────────────────────────────────────────
echo ">>> Starting Run 3: best config 3 epochs"
torchrun \
    --nproc_per_node=4 \
    --master_addr=$MASTER_ADDR \
    --master_port=$((MASTER_PORT + 2)) \
    train_hpc.py \
    --lora_r 16 \
    --lr 2e-4 \
    --epochs 3 \
    --run_name run3_best \
    --multi_gpu

echo ">>> Run 3 done: $(date)"
echo "All 3 runs complete: $(date)"
