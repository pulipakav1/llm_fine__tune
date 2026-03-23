"""
api.py — FastAPI serving layer for the fine-tuned Mistral adapter.

Endpoints:
  POST /generate   — run inference
  GET  /health     — liveness check
  GET  /metrics    — Prometheus metrics
  GET  /stats      — model info

Run:
    uvicorn serve.api:app --host 0.0.0.0 --port 8000 --reload
"""

import time
import os
import logging
from contextlib import asynccontextmanager
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Prometheus metrics ────────────────────────────────────────────────────────
REQUEST_COUNT    = Counter("inference_requests_total", "Total inference requests", ["status"])
REQUEST_LATENCY  = Histogram("inference_latency_seconds", "Inference latency", buckets=[.5,1,2,3,5,10,20])
TOKEN_THROUGHPUT = Histogram("tokens_generated_total", "Tokens per request", buckets=[10,25,50,100,200])
MODEL_LOADED     = Gauge("model_loaded", "1 if model is loaded")

# ── Global model state ────────────────────────────────────────────────────────
_state: dict = {}

SYSTEM_PROMPT = (
    "You are a precise financial analyst. Answer questions about company "
    "financials using only the provided context. If the answer is not in "
    "the context, say 'I cannot determine this from the provided information'."
)


def load_model():
    base_model_name = os.getenv("BASE_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")
    adapter_path    = os.getenv("ADAPTER_PATH", "checkpoints/best/lora_adapter")

    logger.info(f"Loading tokenizer from {adapter_path}")
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    tokenizer.pad_token = tokenizer.eos_token

    logger.info(f"Loading base model {base_model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    logger.info(f"Loading LoRA adapter from {adapter_path}")
    model = PeftModel.from_pretrained(model, adapter_path)
    model = model.merge_and_unload()
    model.eval()

    _state["model"] = model
    _state["tokenizer"] = tokenizer
    _state["model_name"] = base_model_name
    _state["adapter_path"] = adapter_path
    MODEL_LOADED.set(1)
    logger.info("Model ready")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield
    MODEL_LOADED.set(0)


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="LLM Fine-tune Serving API",
    description="Mistral 7B fine-tuned on FinanceBench",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ───────────────────────────────────────────────────────────────────
class GenerateRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=2000)
    context: Optional[str] = Field(None, max_length=4000)
    max_new_tokens: int = Field(128, ge=10, le=512)
    temperature: float = Field(0.1, ge=0.0, le=2.0)


class GenerateResponse(BaseModel):
    answer: str
    tokens_generated: int
    latency_seconds: float
    model: str


# ── Inference ─────────────────────────────────────────────────────────────────
def build_prompt(question: str, context: Optional[str]) -> str:
    ctx_block = f"Context:\n{context}\n\n" if context else ""
    return (
        f"<s>[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<</SYS>>\n\n"
        f"{ctx_block}"
        f"Question: {question} [/INST]"
    )


def run_inference(request: GenerateRequest) -> tuple[str, int]:
    model     = _state["model"]
    tokenizer = _state["tokenizer"]

    prompt = build_prompt(request.question, request.context)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=request.max_new_tokens,
            do_sample=request.temperature > 0,
            temperature=request.temperature if request.temperature > 0 else 1.0,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return answer, len(new_tokens)


# ── Routes ────────────────────────────────────────────────────────────────────
@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest):
    if "model" not in _state:
        raise HTTPException(status_code=503, detail="Model not loaded")

    t0 = time.time()
    try:
        answer, n_tokens = run_inference(request)
        latency = time.time() - t0
        REQUEST_COUNT.labels(status="success").inc()
        REQUEST_LATENCY.observe(latency)
        TOKEN_THROUGHPUT.observe(n_tokens)
        return GenerateResponse(
            answer=answer,
            tokens_generated=n_tokens,
            latency_seconds=round(latency, 3),
            model=_state.get("model_name", "unknown"),
        )
    except Exception as e:
        REQUEST_COUNT.labels(status="error").inc()
        logger.error(f"Inference error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": "model" in _state,
        "device": str(next(_state["model"].parameters()).device) if "model" in _state else "none",
    }


@app.get("/stats")
async def stats():
    return {
        "base_model": _state.get("model_name"),
        "adapter_path": _state.get("adapter_path"),
        "dtype": "bfloat16",
        "dataset": "PatronusAI/financebench",
    }


@app.get("/metrics")
async def metrics():
    """Prometheus scrape endpoint."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
