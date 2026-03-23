# LLM Fine-tuning + Production Serving Pipeline

![CI](https://github.com/YOUR_USERNAME/llm_finetune_pipeline/actions/workflows/eval.yml/badge.svg)

Fine-tuned **Mistral 7B** on [FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench) using **LoRA (bf16)** on an A100 GPU. Served via **FastAPI** with **Prometheus + Grafana** monitoring. Experiment tracking via **MLflow**.

🚀 **[Live Demo — Hugging Face Spaces](https://huggingface.co/spaces/YOUR_USERNAME/llm-finetune-pipeline)**

---

## Results

| Metric | Base Mistral 7B | Fine-tuned | Δ |
|--------|----------------|------------|---|
| ROUGE-L | — | — | — |
| Exact match | — | — | — |
| Hallucination rate ↓ | — | — | — |

_Fill in after running `eval/benchmark.py`. See [RESULTS.md](RESULTS.md) for full breakdown._

---

## Architecture

```
FinanceBench Dataset (10K Q&A)
        │
        ▼
  train/finetune.py          ← LoRA bf16, A100, MLflow tracking
        │
        ▼
  LoRA adapter weights       ← saved to HuggingFace Hub
        │
        ▼
  serve/api.py               ← FastAPI + Prometheus metrics
        │
   ┌────┴────┐
   ▼         ▼
Prometheus  Grafana          ← latency p50/p95, token throughput
```

---

## Project structure

```
llm_finetune_pipeline/
├── .github/workflows/
│   └── eval.yml             ← CI: unit tests + lint on every push
├── train/
│   ├── finetune.py          ← QLoRA/LoRA training script (A100)
│   ├── dataset.py           ← FinanceBench loader + chat formatter
│   └── config.yaml          ← hyperparameters
├── serve/
│   └── api.py               ← FastAPI: /generate /health /metrics /stats
├── eval/
│   └── benchmark.py         ← base vs fine-tuned: ROUGE, EM, hallucination
├── monitoring/
│   └── prometheus.yml       ← Prometheus scrape config
├── tests/
│   └── test_pipeline.py     ← unit tests for metrics + API schema
├── RESULTS.md               ← benchmark comparison table
├── Dockerfile
├── docker-compose.yml       ← API + MLflow + Prometheus + Grafana
└── requirements.txt
```

---

## Quickstart

### 1. Fine-tune (run in Google Colab on A100)

```python
# In Colab — mount Drive and install deps
!pip install -r requirements.txt

# Run 1 — baseline
!python train/finetune.py --config train/config.yaml

# Run 2 — lower LR (edit config.yaml: learning_rate: 5.0e-5)
!python train/finetune.py --config train/config.yaml

# Run 3 — best config, 3 epochs (edit config.yaml: num_train_epochs: 3)
!python train/finetune.py --config train/config.yaml
```

MLflow UI: `mlflow ui` → open `http://localhost:5000`

### 2. Benchmark

```bash
python eval/benchmark.py \
    --adapter checkpoints/<run_name>/lora_adapter \
    --n_samples 50 \
    --output RESULTS.md
```

### 3. Serve locally

```bash
# Set adapter path
export ADAPTER_PATH=checkpoints/best/lora_adapter

# Start all services (API + MLflow + Prometheus + Grafana)
docker compose up --build

# Test
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What was Apple gross profit in Q3 2023?",
    "context": "Apple reported gross profit of $36.4 billion in Q3 2023.",
    "max_new_tokens": 64
  }'
```

Grafana dashboard: `http://localhost:3000` (admin/admin)  
MLflow UI: `http://localhost:5000`  
Prometheus: `http://localhost:9090`

### 4. Tests

```bash
pytest tests/ -v
```

---

## MLflow experiments

| Run | LR | Epochs | LoRA r | Val loss | ROUGE-L |
|-----|----|--------|--------|----------|---------|
| run_1_baseline | 2e-4 | 2 | 16 | — | — |
| run_2_low_lr | 5e-5 | 2 | 16 | — | — |
| run_3_best | 2e-4 | 3 | 16 | — | — |

---

## Technical stack

| Component | Technology |
|-----------|-----------|
| Base model | Mistral 7B Instruct v0.3 |
| Fine-tuning | LoRA bf16 (r=16, α=32) via PEFT + TRL |
| GPU | A100 80GB (Google Colab Pro) |
| Experiment tracking | MLflow |
| Dataset | PatronusAI/FinanceBench (10K Q&A) |
| Serving | FastAPI + Uvicorn |
| Monitoring | Prometheus + Grafana |
| Containerisation | Docker + docker-compose |
| CI | GitHub Actions |
| Deployment | Hugging Face Spaces |

---

## Disclaimer

Educational project. Not financial advice.
