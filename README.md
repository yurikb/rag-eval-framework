# RAG Evaluation Framework

Evaluates Retrieval-Augmented Generation pipeline quality across 5 dimensions.

## Metrics

| Metric | What it measures | Method |
|--------|-----------------|--------|
| **Context Precision** | Retrieved docs relevance | Jaccard similarity vs ground truth |
| **Context Recall** | Ground truth coverage | % of GT contexts found in retrieval |
| **Faithfulness** | No hallucination | Keyword overlap + number verification |
| **Answer Relevancy** | Addresses the question | Question keyword coverage |
| **Latency** | Retrieval + scoring time | Wall-clock measurement |

## Architecture

```
┌──────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  RAGSample   │────▶│   RAGEvaluator   │────▶│ EvaluationReport│
│  (input)     │     │                  │     │ (aggregated)    │
└──────────────┘     └────────┬─────────┘     └─────────────────┘
                              │
                     ┌────────┴────────┐
                     ▼                 ▼
              ┌────────────┐   ┌──────────────┐
              │ Heuristic  │   │ OpenRouter   │
              │ Judge      │   │ Judge (LLM)  │
              │ (default)  │   │ (production) │
              └────────────┘   └──────────────┘
```

## Usage

```python
from rag_eval import RAGSample, RAGEvaluator, HeuristicJudge

samples = [RAGSample(question="...", retrieved_contexts=[...], ...)]
evaluator = RAGEvaluator(llm_judge=HeuristicJudge())
report = evaluator.evaluate(samples)
print(report.summary())
report.save("eval-report.json")
```

## Run

```bash
# Demo evaluation
python run_eval.py

# Tests
python -m pytest tests/ -v
```

## Sample Output

```
RAG Evaluation Report (5 samples)
=======================================================
  Context Precision:  0.742
  Context Recall:     0.891
  Faithfulness:       0.823
  Answer Relevancy:   0.714
  Avg Latency:        2ms
  P95 Latency:        3ms
  Hallucination Rate: 0.0%
```

## LLM-as-Judge (Production)

Replace `HeuristicJudge` with `OpenRouterJudge` for production-quality scoring:

```python
from rag_eval import OpenRouterJudge

judge = OpenRouterJudge(api_key="sk-...", model="openrouter/auto")
evaluator = RAGEvaluator(llm_judge=judge)
```

## Why This Matters

Most RAG projects stop at "it works." This framework answers:
- Is the retrieval actually finding relevant docs? (precision/recall)
- Is the LLM hallucinating? (faithfulness)
- Does the answer address the question? (relevancy)
- How does it perform under load? (latency percentiles)
