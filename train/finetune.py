"""
finetune.py — Mistral 7B LoRA fine-tuning on FinanceBench (A100 optimised).

Run:
    python train/finetune.py --config train/config.yaml

Logs every experiment to MLflow automatically.
"""

import argparse
import os
import yaml
import mlflow
import torch
from datetime import datetime
from pathlib import Path

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

from dataset import load_financebench


# ── MLflow callback ───────────────────────────────────────────────────────────

class MLflowCallback(TrainerCallback):
    """Log train/eval loss + learning rate to MLflow at every logging step."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and mlflow.active_run():
            step = state.global_step
            for k, v in logs.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(k, v, step=step)


# ── Main ──────────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_model_and_tokenizer(cfg: dict):
    model_name = cfg["model_name"]
    print(f"Loading base model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"   # required for SFT loss masking

    # A100 has 80GB — load in bf16, no quantisation needed
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.enable_input_require_grads()

    return model, tokenizer


def apply_lora(model, cfg: dict):
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["target_modules"],
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model


def build_training_args(cfg: dict, output_dir: str) -> TrainingArguments:
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=cfg["num_train_epochs"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg.get("per_device_eval_batch_size", 8),
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        bf16=cfg.get("bf16", True),
        fp16=False,
        warmup_ratio=cfg.get("warmup_ratio", 0.03),
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        logging_steps=cfg.get("logging_steps", 10),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",           # we handle MLflow manually
        dataloader_num_workers=4,
        group_by_length=True,       # speeds up training by ~15%
        optim="adamw_torch_fused",  # A100 fused kernels
    )


def main(config_path: str):
    cfg = load_config(config_path)

    run_name = (
        f"mistral7b_lora_r{cfg['lora_r']}_"
        f"lr{cfg['learning_rate']}_"
        f"ep{cfg['num_train_epochs']}_"
        f"{datetime.now().strftime('%m%d_%H%M')}"
    )
    output_dir = f"checkpoints/{run_name}"
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # ── MLflow setup ──────────────────────────────────────────────────────────
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "mlruns"))
    mlflow.set_experiment("financebench_mistral7b")

    with mlflow.start_run(run_name=run_name):
        # Log all hyperparams
        mlflow.log_params({
            "model": cfg["model_name"],
            "lora_r": cfg["lora_r"],
            "lora_alpha": cfg["lora_alpha"],
            "learning_rate": cfg["learning_rate"],
            "epochs": cfg["num_train_epochs"],
            "batch_size": cfg["per_device_train_batch_size"],
            "grad_accum": cfg["gradient_accumulation_steps"],
            "bf16": cfg.get("bf16", True),
            "dataset": "PatronusAI/financebench",
        })

        # ── Model + data ──────────────────────────────────────────────────────
        model, tokenizer = build_model_and_tokenizer(cfg)
        model = apply_lora(model, cfg)
        train_ds, val_ds = load_financebench(
            tokenizer,
            max_length=cfg.get("max_length", 1024),
        )

        training_args = build_training_args(cfg, output_dir)

        # SFTTrainer handles the completion-only loss masking
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            dataset_text_field="input_ids",   # already tokenized
            callbacks=[MLflowCallback()],
        )

        # ── Train ─────────────────────────────────────────────────────────────
        print(f"\nStarting run: {run_name}")
        train_result = trainer.train()

        # ── Log final metrics ─────────────────────────────────────────────────
        mlflow.log_metrics({
            "final_train_loss": train_result.training_loss,
            "total_steps": train_result.global_step,
            "train_runtime_sec": train_result.metrics["train_runtime"],
        })

        # ── Save adapter + tokenizer ──────────────────────────────────────────
        adapter_path = f"{output_dir}/lora_adapter"
        model.save_pretrained(adapter_path)
        tokenizer.save_pretrained(adapter_path)
        mlflow.log_artifacts(adapter_path, artifact_path="lora_adapter")

        print(f"\nDone. Adapter saved to: {adapter_path}")
        print(f"MLflow run ID: {mlflow.active_run().info.run_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="train/config.yaml",
        help="Path to config YAML",
    )
    args = parser.parse_args()
    main(args.config)
