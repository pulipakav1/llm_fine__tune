"""
train_hpc.py — Mistral 7B LoRA fine-tuning, 4x A100 40GB with torchrun.

4 GPUs x 40GB = 160GB total — runs full bf16 LoRA, no quantisation needed.

Submit:
    sbatch submit_4gpu.sh

Interactive multi-GPU:
    srun --partition=gpu --gres=gpu:a100:4 --mem=256G --pty bash
    torchrun --nproc_per_node=4 train_hpc.py --lora_r 16 --lr 2e-4 --epochs 2 --run_name run1 --multi_gpu

Interactive single GPU (for testing):
    python train_hpc.py --lora_r 16 --lr 2e-4 --epochs 1 --run_name test
"""

import argparse
import os
import torch
import mlflow
from datetime import datetime
from pathlib import Path

from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer


MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"

SYSTEM_PROMPT = (
    "You are a precise financial analyst. Answer questions about company "
    "financials using only the provided context. If the answer is not in "
    "the context, say 'I cannot determine this from the provided information'."
)


def is_main_process():
    return int(os.environ.get("LOCAL_RANK", 0)) == 0


def log(msg):
    if is_main_process():
        print(msg, flush=True)


def format_row(row):
    ctx = row.get("evidence", row.get("context", ""))
    return {
        "text": (
            f"<s>[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<</SYS>>\n\n"
            f"Context:\n{ctx}\n\n"
            f"Question: {row['question']} [/INST] "
            f"{row['answer']} </s>"
        )
    }


def load_financebench(seed=42):
    log("Loading FinanceBench...")
    raw = load_dataset("PatronusAI/financebench", split="train")
    formatted = raw.map(format_row, remove_columns=raw.column_names)
    split = formatted.train_test_split(test_size=0.15, seed=seed)
    log(f"  Train: {len(split['train'])} | Val: {len(split['test'])}")
    return split["train"], split["test"]


class MLflowCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not is_main_process() or not logs or not mlflow.active_run():
            return
        for k, v in logs.items():
            if isinstance(v, (int, float)):
                mlflow.log_metric(k, v, step=state.global_step)


def main(args):
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    output_dir = f"checkpoints/{args.run_name}"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(exist_ok=True)

    if is_main_process():
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print("=" * 60)
        print(f"Run      : {args.run_name}")
        print(f"GPUs     : {world_size}x {torch.cuda.get_device_name(0)}")
        print(f"VRAM     : {vram:.0f}GB per GPU / {vram * world_size:.0f}GB total")
        print(f"Mode     : Full bf16 LoRA — no quantisation needed")
        print(f"LR       : {args.lr} | LoRA r: {args.lora_r} | Epochs: {args.epochs}")
        print("=" * 60)

    log("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    log("Loading model in full bf16...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map={"": local_rank},
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.enable_input_require_grads()

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    if is_main_process():
        model.print_trainable_parameters()

    train_ds, val_ds = load_financebench()

    # effective batch = 4 per_device x 4 grad_accum x 4 GPUs = 64
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        bf16=True,
        tf32=True,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        logging_steps=5,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        report_to="none",
        optim="adamw_torch_fused",
        dataloader_num_workers=4,
        group_by_length=True,
        ddp_find_unused_parameters=False,
        local_rank=local_rank,
    )

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "mlruns"))
    mlflow.set_experiment("financebench_mistral7b")

    with mlflow.start_run(run_name=args.run_name):
        if is_main_process():
            mlflow.log_params({
                "model":      MODEL_NAME,
                "lora_r":     args.lora_r,
                "lora_alpha": args.lora_r * 2,
                "lr":         args.lr,
                "epochs":     args.epochs,
                "n_gpus":     world_size,
                "quant":      "none_full_bf16",
                "eff_batch":  4 * 4 * world_size,
                "dataset":    "PatronusAI/financebench",
                "slurm_job":  os.getenv("SLURM_JOB_ID", "interactive"),
            })

        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            dataset_text_field="text",
            tokenizer=tokenizer,
            callbacks=[MLflowCallback()],
            max_seq_length=512,
        )

        log(f"\nStarting: {args.run_name}")
        result = trainer.train()

        if is_main_process():
            mlflow.log_metrics({
                "final_train_loss": result.training_loss,
                "total_steps":      result.global_step,
                "train_runtime_hr": result.metrics["train_runtime"] / 3600,
                "samples_per_sec":  result.metrics.get("train_samples_per_second", 0),
            })

            adapter_path = f"{output_dir}/lora_adapter"
            model.save_pretrained(adapter_path)
            tokenizer.save_pretrained(adapter_path)
            log(f"\nAdapter saved : {adapter_path}")
            log(f"Runtime       : {result.metrics['train_runtime'] / 3600:.2f} hrs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora_r",    type=int,            default=16)
    parser.add_argument("--lr",        type=float,          default=2e-4)
    parser.add_argument("--epochs",    type=int,            default=2)
    parser.add_argument("--run_name",  type=str,            default="run1_baseline")
    parser.add_argument("--multi_gpu", action="store_true", default=False)
    main(parser.parse_args())
