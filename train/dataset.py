"""
FinanceBench dataset loader.
HuggingFace: PatronusAI/financebench
Formats rows into instruction-tuning chat templates for Mistral.
"""

from datasets import load_dataset
from transformers import AutoTokenizer
from typing import Tuple
import re


SYSTEM_PROMPT = (
    "You are a precise financial analyst. Answer questions about company "
    "financials using only the provided context. If the answer is not in "
    "the context, say 'I cannot determine this from the provided information'."
)


def format_prompt(row: dict) -> str:
    """Convert a FinanceBench row to Mistral chat format."""
    context = row.get("evidence", row.get("context", ""))
    question = row["question"]
    answer = row["answer"]

    return (
        f"<s>[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<</SYS>>\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question} [/INST] "
        f"{answer} </s>"
    )


def load_financebench(
    tokenizer: AutoTokenizer,
    max_length: int = 1024,
    train_ratio: float = 0.85,
    seed: int = 42,
) -> Tuple:
    """
    Load FinanceBench, format, tokenize, split 85/15 train/val.
    Returns (train_dataset, val_dataset).
    """
    print("Loading FinanceBench from HuggingFace...")
    raw = load_dataset("PatronusAI/financebench", split="train")
    print(f"  Loaded {len(raw)} rows")

    def tokenize(batch):
        texts = [format_prompt(row) for row in batch]  # noqa — batch is list of dicts
        return tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )

    # Map formatting + tokenization
    formatted = raw.map(
        lambda row: {"text": format_prompt(row)},
        remove_columns=raw.column_names,
    )

    tokenized = formatted.map(
        lambda batch: tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
        ),
        batched=True,
        remove_columns=["text"],
    )
    tokenized.set_format("torch")

    # Train / val split
    split = tokenized.train_test_split(
        test_size=1 - train_ratio,
        seed=seed,
    )
    train_ds = split["train"]
    val_ds = split["test"]

    print(f"  Train: {len(train_ds)} | Val: {len(val_ds)}")
    return train_ds, val_ds


if __name__ == "__main__":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.3")
    tok.pad_token = tok.eos_token
    train, val = load_financebench(tok)
    print("Sample keys:", train[0].keys())
