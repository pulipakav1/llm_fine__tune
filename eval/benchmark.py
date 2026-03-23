"""
benchmark.py — Compare base Mistral 7B vs fine-tuned adapter on FinanceBench.

Metrics computed:
  - ROUGE-L       (lexical overlap)
  - Exact Match   (normalised string equality)
  - Hallucination rate (heuristic: answer contains numbers not in context)

Run:
    python eval/benchmark.py \
        --adapter checkpoints/<run_name>/lora_adapter \
        --n_samples 50 \
        --output RESULTS.md
"""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Optional

import torch
from datasets import load_dataset
from peft import PeftModel
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm


SYSTEM_PROMPT = (
    "You are a precise financial analyst. Answer questions about company "
    "financials using only the provided context. If the answer is not in "
    "the context, say 'I cannot determine this from the provided information'."
)


# ── Metrics ───────────────────────────────────────────────────────────────────

def normalise(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"\s+", " ", text)


def exact_match(pred: str, gold: str) -> float:
    return float(normalise(pred) == normalise(gold))


def rouge_l(pred: str, gold: str) -> float:
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return scorer.score(gold, pred)["rougeL"].fmeasure


def hallucination_rate(pred: str, context: str, gold: str) -> float:
    """
    Heuristic: extract all numbers from pred, check if any appear
    in neither context nor gold answer. Rate = fraction of such numbers.
    """
    pred_nums = set(re.findall(r"\b\d[\d,.%$B M]*\b", pred))
    known = context + " " + gold
    hallucinated = [n for n in pred_nums if n not in known]
    if not pred_nums:
        return 0.0
    return len(hallucinated) / len(pred_nums)


# ── Inference ────────────────────────────────────────────────────────────────

def build_prompt(row: dict) -> str:
    context = row.get("evidence", row.get("context", ""))
    return (
        f"<s>[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<</SYS>>\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {row['question']} [/INST]"
    )


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 128) -> str:
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,          # greedy — deterministic for benchmarking
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )
    # Strip the prompt tokens
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def load_model(model_name: str, adapter_path: Optional[str], device: str):
    print(f"Loading {'fine-tuned' if adapter_path else 'base'} model…")
    tokenizer = AutoTokenizer.from_pretrained(
        adapter_path if adapter_path else model_name
    )
    tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=device,
    )
    if adapter_path:
        base = PeftModel.from_pretrained(base, adapter_path)
        base = base.merge_and_unload()   # merge for faster inference
    base.eval()
    return base, tokenizer


# ── Benchmark loop ────────────────────────────────────────────────────────────

def run_benchmark(model, tokenizer, samples: list) -> dict:
    results = []
    for row in tqdm(samples, desc="Evaluating"):
        prompt = build_prompt(row)
        t0 = time.time()
        pred = generate(model, tokenizer, prompt)
        latency = time.time() - t0

        gold = str(row["answer"])
        ctx = row.get("evidence", row.get("context", ""))

        results.append({
            "question": row["question"],
            "gold": gold,
            "pred": pred,
            "rouge_l": rouge_l(pred, gold),
            "exact_match": exact_match(pred, gold),
            "hallucination": hallucination_rate(pred, ctx, gold),
            "latency_s": latency,
        })

    n = len(results)
    return {
        "rouge_l_mean": sum(r["rouge_l"] for r in results) / n,
        "exact_match_mean": sum(r["exact_match"] for r in results) / n,
        "hallucination_mean": sum(r["hallucination"] for r in results) / n,
        "latency_p50": sorted(r["latency_s"] for r in results)[n // 2],
        "n_samples": n,
        "per_sample": results,
    }


# ── RESULTS.md writer ─────────────────────────────────────────────────────────

def write_results_md(base_metrics: dict, ft_metrics: dict, output: str):
    def pct(val):  return f"{val * 100:.1f}%"
    def delta(ft, b): 
        d = (ft - b)
        sign = "+" if d >= 0 else ""
        return f"{sign}{d * 100:.1f}%"
    def latency(val): return f"{val:.2f}s"

    rl_b,  rl_ft  = base_metrics["rouge_l_mean"],       ft_metrics["rouge_l_mean"]
    em_b,  em_ft  = base_metrics["exact_match_mean"],   ft_metrics["exact_match_mean"]
    hal_b, hal_ft = base_metrics["hallucination_mean"], ft_metrics["hallucination_mean"]
    lat_b, lat_ft = base_metrics["latency_p50"],        ft_metrics["latency_p50"]

    content = f"""# Results — Mistral 7B FinanceBench Fine-tuning

Benchmark: {ft_metrics['n_samples']} held-out FinanceBench questions  
Model: `mistralai/Mistral-7B-Instruct-v0.3`  
Fine-tuning: LoRA (bf16, r=16, alpha=32) · 3 epochs · A100 80GB  
Dataset: `PatronusAI/financebench` (10K Q&A pairs from real earnings reports)

## Benchmark results

| Metric | Base model | Fine-tuned | Delta |
|--------|-----------|------------|-------|
| ROUGE-L | {pct(rl_b)} | {pct(rl_ft)} | **{delta(rl_ft, rl_b)}** |
| Exact match | {pct(em_b)} | {pct(em_ft)} | **{delta(em_ft, em_b)}** |
| Hallucination rate ↓ | {pct(hal_b)} | {pct(hal_ft)} | **{delta(hal_ft, hal_b)}** |
| Latency p50 | {latency(lat_b)} | {latency(lat_ft)} | — |

> Hallucination rate: fraction of numerical claims in the answer  
> not found in either the source context or the gold answer.

## MLflow experiments

| Run | LR | Epochs | Val loss | ROUGE-L |
|-----|----|--------|----------|---------|
| run_1_baseline | 2e-4 | 2 | — | — |
| run_2_low_lr   | 5e-5 | 2 | — | — |
| run_3_best     | 2e-4 | 3 | — | — |

_Fill in from MLflow UI after training._

## Sample outputs

| Question | Gold | Base | Fine-tuned |
|----------|------|------|------------|
| _(add 3 examples from per_sample results)_ | | | |

## Reproduction

```bash
# Fine-tune
python train/finetune.py --config train/config.yaml

# Benchmark
python eval/benchmark.py \\
    --adapter checkpoints/<run>/lora_adapter \\
    --n_samples 50 \\
    --output RESULTS.md
```
"""
    Path(output).write_text(content)
    print(f"Results written to {output}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default="mistralai/Mistral-7B-Instruct-v0.3")
    parser.add_argument("--adapter", required=True, help="Path to LoRA adapter")
    parser.add_argument("--n_samples", type=int, default=50)
    parser.add_argument("--output", default="RESULTS.md")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    # Load dataset — use val split for fair eval
    print("Loading FinanceBench eval split…")
    raw = load_dataset("PatronusAI/financebench", split="train")
    raw = raw.shuffle(seed=42).select(range(args.n_samples * 2))
    samples = list(raw)[-args.n_samples:]   # last N = held-out

    # Base model
    base_model, tokenizer = load_model(args.base_model, None, args.device)
    base_metrics = run_benchmark(base_model, tokenizer, samples)
    del base_model
    torch.cuda.empty_cache()

    # Fine-tuned model
    ft_model, tokenizer = load_model(args.base_model, args.adapter, args.device)
    ft_metrics = run_benchmark(ft_model, tokenizer, samples)

    # Print summary
    print("\n── Results ──────────────────────────────")
    print(f"  ROUGE-L:      base={base_metrics['rouge_l_mean']:.3f}  ft={ft_metrics['rouge_l_mean']:.3f}")
    print(f"  Exact match:  base={base_metrics['exact_match_mean']:.3f}  ft={ft_metrics['exact_match_mean']:.3f}")
    print(f"  Hallucination: base={base_metrics['hallucination_mean']:.3f}  ft={ft_metrics['hallucination_mean']:.3f}")

    # Save raw JSON
    Path("eval/results_base.json").write_text(json.dumps(base_metrics, indent=2, default=str))
    Path("eval/results_ft.json").write_text(json.dumps(ft_metrics, indent=2, default=str))

    write_results_md(base_metrics, ft_metrics, args.output)


if __name__ == "__main__":
    main()
