"""
tests/ — unit tests for eval metrics and API schema.
Run: pytest tests/ -v
"""

import pytest
from eval.benchmark import normalise, exact_match, rouge_l, hallucination_rate


# ── Metric unit tests ─────────────────────────────────────────────────────────

class TestNormalise:
    def test_lowercase(self):
        assert normalise("Apple Inc.") == "apple inc"

    def test_strips_punctuation(self):
        assert normalise("$1,234.56") == "1234.56" or "1234" in normalise("$1,234.56")

    def test_collapses_whitespace(self):
        assert normalise("hello   world") == "hello world"


class TestExactMatch:
    def test_exact(self):
        assert exact_match("apple", "apple") == 1.0

    def test_case_insensitive(self):
        assert exact_match("Apple Inc.", "apple inc") == 1.0

    def test_no_match(self):
        assert exact_match("Microsoft", "Apple") == 0.0


class TestRougeL:
    def test_perfect(self):
        assert rouge_l("the revenue was 10 billion", "the revenue was 10 billion") == pytest.approx(1.0)

    def test_partial(self):
        score = rouge_l("revenue was 10 billion dollars", "the revenue was 10 billion")
        assert 0.5 < score < 1.0

    def test_no_overlap(self):
        score = rouge_l("xyz abc", "the revenue")
        assert score < 0.3


class TestHallucinationRate:
    def test_no_hallucination(self):
        pred    = "The revenue was $10.5 billion"
        context = "The revenue was $10.5 billion in Q3"
        gold    = "$10.5 billion"
        assert hallucination_rate(pred, context, gold) == 0.0

    def test_hallucination_detected(self):
        pred    = "The revenue was $99 billion"
        context = "The revenue was $10.5 billion in Q3"
        gold    = "$10.5 billion"
        rate = hallucination_rate(pred, context, gold)
        assert rate > 0.0

    def test_no_numbers_in_pred(self):
        pred    = "The company performed well"
        context = "Revenue was $10B"
        gold    = "well"
        assert hallucination_rate(pred, context, gold) == 0.0


# ── API schema tests ──────────────────────────────────────────────────────────

class TestGenerateRequestSchema:
    def test_valid_request(self):
        from serve.api import GenerateRequest
        req = GenerateRequest(
            question="What was the gross profit?",
            context="Gross profit was $5.2B",
            max_new_tokens=64,
            temperature=0.1,
        )
        assert req.question == "What was the gross profit?"
        assert req.max_new_tokens == 64

    def test_no_context(self):
        from serve.api import GenerateRequest
        req = GenerateRequest(question="What was the revenue?")
        assert req.context is None

    def test_defaults(self):
        from serve.api import GenerateRequest
        req = GenerateRequest(question="What is EBITDA?")
        assert req.max_new_tokens == 128
        assert req.temperature == 0.1


# ── Dataset format test ───────────────────────────────────────────────────────

class TestPromptFormat:
    def test_prompt_contains_question(self):
        from train.dataset import format_prompt
        row = {
            "question": "What was net income?",
            "answer": "$5B",
            "evidence": "Net income was $5B",
        }
        prompt = format_prompt(row)
        assert "What was net income?" in prompt
        assert "$5B" in prompt
        assert "[INST]" in prompt

    def test_prompt_contains_system(self):
        from train.dataset import format_prompt
        row = {"question": "Q?", "answer": "A", "evidence": "E"}
        assert "financial analyst" in format_prompt(row).lower()
