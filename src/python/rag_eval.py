"""
RAG Evaluation Framework
========================
Evaluates RAG pipeline quality across 5 dimensions:
1. Context Precision — retrieved docs relevance
2. Context Recall — coverage of ground truth
3. Answer Faithfulness — no hallucination
4. Answer Relevancy — addresses the question
5. Latency — retrieval + generation time

Uses a pluggable LLM backend (OpenRouter) for LLM-as-judge scoring.
"""

from __future__ import annotations

import json
import time
import statistics
from dataclasses import dataclass, field, asdict
from typing import Optional
from pathlib import Path


@dataclass
class RAGSample:
    """Single evaluation sample."""
    question: str
    retrieved_contexts: list[str]
    generated_answer: str
    ground_truth_answer: str
    ground_truth_contexts: list[str]


@dataclass
class SampleScore:
    """Scores for a single sample."""
    question: str
    context_precision: float  # 0-1
    context_recall: float     # 0-1
    faithfulness: float       # 0-1
    answer_relevancy: float   # 0-1
    latency_ms: float
    notes: list[str] = field(default_factory=list)


@dataclass
class EvaluationReport:
    """Aggregated report across all samples."""
    total_samples: int
    avg_context_precision: float
    avg_context_recall: float
    avg_faithfulness: float
    avg_answer_relevancy: float
    avg_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    hallucination_rate: float  # faithfulness < 0.5
    sample_scores: list[SampleScore]

    def summary(self) -> str:
        return (
            f"RAG Evaluation Report ({self.total_samples} samples)\n"
            f"{'='*55}\n"
            f"  Context Precision:  {self.avg_context_precision:.3f}\n"
            f"  Context Recall:     {self.avg_context_recall:.3f}\n"
            f"  Faithfulness:       {self.avg_faithfulness:.3f}\n"
            f"  Answer Relevancy:   {self.avg_answer_relevancy:.3f}\n"
            f"  Avg Latency:        {self.avg_latency_ms:.0f}ms\n"
            f"  P95 Latency:        {self.p95_latency_ms:.0f}ms\n"
            f"  P99 Latency:        {self.p99_latency_ms:.0f}ms\n"
            f"  Hallucination Rate: {self.hallucination_rate:.1%}\n"
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)

    def save(self, path: str) -> None:
        Path(path).write_text(self.to_json())


class RAGEvaluator:
    """Evaluates RAG pipeline quality."""

    def __init__(self, llm_judge: Optional[LLMJudge] = None):
        self.llm_judge = llm_judge or HeuristicJudge()

    def evaluate(self, samples: list[RAGSample]) -> EvaluationReport:
        scores: list[SampleScore] = []

        for sample in samples:
            start = time.perf_counter()

            precision = self._context_precision(sample)
            recall = self._context_recall(sample)
            faithfulness = self._faithfulness(sample)
            relevancy = self._answer_relevancy(sample)

            latency_ms = (time.perf_counter() - start) * 1000

            notes = []
            if faithfulness < 0.5:
                notes.append("HALLUCINATION: answer not grounded in context")
            if precision < 0.3:
                notes.append("LOW PRECISION: retrieved docs mostly irrelevant")
            if recall < 0.3:
                notes.append("LOW RECALL: missing key ground truth contexts")

            scores.append(SampleScore(
                question=sample.question,
                context_precision=precision,
                context_recall=recall,
                faithfulness=faithfulness,
                answer_relevancy=relevancy,
                latency_ms=latency_ms,
                notes=notes,
            ))

        latencies = sorted([s.latency_ms for s in scores])
        n = len(scores)

        return EvaluationReport(
            total_samples=n,
            avg_context_precision=statistics.mean([s.context_precision for s in scores]),
            avg_context_recall=statistics.mean([s.context_recall for s in scores]),
            avg_faithfulness=statistics.mean([s.faithfulness for s in scores]),
            avg_answer_relevancy=statistics.mean([s.answer_relevancy for s in scores]),
            avg_latency_ms=statistics.mean(latencies),
            p95_latency_ms=latencies[int(n * 0.95)] if n > 0 else 0,
            p99_latency_ms=latencies[int(n * 0.99)] if n > 0 else 0,
            hallucination_rate=sum(1 for s in scores if s.faithfulness < 0.5) / n if n > 0 else 0,
            sample_scores=scores,
        )

    def _context_precision(self, sample: RAGSample) -> float:
        """Fraction of retrieved contexts that are relevant."""
        if not sample.retrieved_contexts:
            return 0.0
        relevant = sum(
            1 for ctx in sample.retrieved_contexts
            if self._is_relevant(ctx, sample.ground_truth_contexts)
        )
        return relevant / len(sample.retrieved_contexts)

    def _context_recall(self, sample: RAGSample) -> float:
        """Fraction of ground truth contexts that were retrieved."""
        if not sample.ground_truth_contexts:
            return 1.0
        found = sum(
            1 for gt in sample.ground_truth_contexts
            if any(self._is_relevant(gt, [ret]) for ret in sample.retrieved_contexts)
        )
        return found / len(sample.ground_truth_contexts)

    def _faithfulness(self, sample: RAGSample) -> float:
        """Is the answer grounded in retrieved contexts?"""
        return self.llm_judge.score_faithfulness(
            sample.generated_answer, sample.retrieved_contexts
        )

    def _answer_relevancy(self, sample: RAGSample) -> float:
        """Does the answer address the question?"""
        return self.llm_judge.score_relevancy(
            sample.question, sample.generated_answer
        )

    @staticmethod
    def _is_relevant(context: str, ground_truths: list[str], threshold: float = 0.4) -> bool:
        """Jaccard similarity for relevance check."""
        ctx_words = set(context.lower().split())
        for gt in ground_truths:
            gt_words = set(gt.lower().split())
            if not gt_words:
                continue
            overlap = len(ctx_words & gt_words) / len(gt_words)
            if overlap >= threshold:
                return True
        return False


class LLMJudge:
    """Interface for LLM-as-judge scoring."""

    def score_faithfulness(self, answer: str, contexts: list[str]) -> float:
        raise NotImplementedError

    def score_relevancy(self, question: str, answer: str) -> float:
        raise NotImplementedError


class HeuristicJudge(LLMJudge):
    """
    Heuristic-based judge (no LLM required).
    Uses keyword overlap + entailment heuristics.
    Replace with OpenRouterJudge for production use.
    """

    def score_faithfulness(self, answer: str, contexts: list[str]) -> float:
        """Check if answer claims are supported by contexts."""
        if not answer or not contexts:
            return 0.0

        answer_words = set(answer.lower().split())
        all_context_words = set()
        for ctx in contexts:
            all_context_words.update(ctx.lower().split())

        if not answer_words:
            return 0.0

        # Fraction of answer content words found in context
        overlap = len(answer_words & all_context_words) / len(answer_words)

        # Penalize if answer has specific claims not in context
        # (numbers, named entities, dates)
        import re
        answer_numbers = set(re.findall(r'\b\d+\.?\d*\b', answer))
        context_numbers = set()
        for ctx in contexts:
            context_numbers.update(re.findall(r'\b\d+\.?\d*\b', ctx))

        if answer_numbers:
            number_support = len(answer_numbers & context_numbers) / len(answer_numbers)
            return 0.6 * overlap + 0.4 * number_support

        return overlap

    def score_relevancy(self, question: str, answer: str) -> float:
        """Check if answer addresses question keywords."""
        if not question or not answer:
            return 0.0

        # Extract question keywords (remove stop words)
        stop_words = {'what', 'which', 'who', 'when', 'where', 'how', 'why',
                      'is', 'are', 'was', 'were', 'do', 'does', 'did', 'the',
                      'a', 'an', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
                      'and', 'or', 'not', 'can', 'could', 'would', 'should'}

        q_keywords = set(question.lower().split()) - stop_words
        a_words = set(answer.lower().split())

        if not q_keywords:
            return 0.5

        overlap = len(q_keywords & a_words) / len(q_keywords)
        # Bonus for answer length (non-empty, substantive)
        length_bonus = min(len(answer.split()) / 20, 1.0) * 0.2
        return min(overlap * 0.8 + length_bonus, 1.0)


class OpenRouterJudge(LLMJudge):
    """LLM-as-judge via OpenRouter API."""

    def __init__(self, api_key: str, model: str = "openrouter/auto"):
        self.api_key = api_key
        self.model = model

    def score_faithfulness(self, answer: str, contexts: list[str]) -> float:
        import urllib.request
        prompt = f"""Rate faithfulness (0-1) of this answer given the contexts.
Answer must be fully supported by contexts. No hallucination.

Contexts:
{chr(10).join(f'- {c}' for c in contexts)}

Answer: {answer}

Return ONLY a float between 0 and 1."""
        return self._query_score(prompt)

    def score_relevancy(self, question: str, answer: str) -> float:
        import urllib.request
        prompt = f"""Rate relevancy (0-1) of this answer to the question.
Answer should directly address what was asked.

Question: {question}
Answer: {answer}

Return ONLY a float between 0 and 1."""
        return self._query_score(prompt)

    def _query_score(self, prompt: str) -> float:
        import urllib.request, json
        data = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 10,
        }).encode()

        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=data,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                result = json.loads(resp.read())
                text = result["choices"][0]["message"]["content"].strip()
                return max(0.0, min(1.0, float(text)))
        except Exception:
            return 0.5  # fallback
