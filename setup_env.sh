#!/bin/bash
# setup_env.sh — run this ONCE on the HPC login node to create the conda env
# Usage: bash setup_env.sh

set -e

ENV_NAME="finetune_env"
echo "Creating conda environment: $ENV_NAME"

conda create -n $ENV_NAME python=3.11 -y
conda activate $ENV_NAME

echo "Installing PyTorch with CUDA 12.1..."
pip install torch==2.2.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo "Installing training dependencies..."
pip install \
    transformers==4.41.0 \
    peft==0.10.0 \
    trl==0.8.6 \
    datasets==2.19.0 \
    accelerate==0.29.0 \
    bitsandbytes==0.43.0 \
    sentencepiece==0.2.0 \
    mlflow==2.12.0 \
    rouge-score==0.1.2 \
    fastapi==0.111.0 \
    uvicorn \
    pydantic==2.7.0 \
    prometheus-client==0.20.0 \
    pyyaml \
    scipy

echo "Verifying GPU access..."
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import bitsandbytes; print(f'bitsandbytes: OK')"
python -c "import peft; print(f'peft: OK')"
python -c "import trl; print(f'trl: OK')"

echo ""
echo "Environment ready. Activate with: conda activate $ENV_NAME"
