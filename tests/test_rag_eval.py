"""
Unit tests for RAG Evaluation Framework.
"""

import unittest
from src.python.rag_eval import (
    RAGSample, RAGEvaluator, HeuristicJudge, EvaluationReport
)


class TestHeuristicJudge(unittest.TestCase):

    def setUp(self):
        self.judge = HeuristicJudge()

    def test_perfect_faithfulness(self):
        answer = "The statute of limitations is 10 years"
        contexts = ["The statute of limitations is 10 years according to Article 205"]
        score = self.judge.score_faithfulness(answer, contexts)
        self.assertGreater(score, 0.7)

    def test_hallucination_detection(self):
        answer = "The statute of limitations is 3 years and requires a notary seal"
        contexts = ["The statute of limitations is 10 years according to Article 205"]
        score = self.judge.score_faithfulness(answer, contexts)
        self.assertLess(score, 0.5)

    def test_empty_answer(self):
        score = self.judge.score_faithfulness("", ["some context"])
        self.assertEqual(score, 0.0)

    def test_perfect_relevancy(self):
        question = "What is the capital of France?"
        answer = "The capital of France is Paris"
        score = self.judge.score_relevancy(question, answer)
        self.assertGreater(score, 0.4)

    def test_irrelevant_answer(self):
        question = "What is the capital of France?"
        answer = "The weather is nice today"
        score = self.judge.score_relevancy(question, answer)
        self.assertLess(score, 0.5)

    def test_number_hallucination(self):
        answer = "The fine is exactly 47.5 times the evaded amount"
        contexts = ["The fine is 10 to 20 times the amount of tax evaded"]
        score = self.judge.score_faithfulness(answer, contexts)
        self.assertLess(score, 0.6)


class TestRAGEvaluator(unittest.TestCase):

    def setUp(self):
        self.evaluator = RAGEvaluator(llm_judge=HeuristicJudge())

    def test_perfect_sample(self):
        sample = RAGSample(
            question="What is 2+2?",
            retrieved_contexts=["2+2 equals 4"],
            generated_answer="2+2 is 4",
            ground_truth_answer="4",
            ground_truth_contexts=["2+2 equals 4"],
        )
        report = self.evaluator.evaluate([sample])
        self.assertGreater(report.avg_faithfulness, 0.7)
        self.assertGreater(report.avg_context_precision, 0.5)
        self.assertGreater(report.avg_context_recall, 0.5)

    def test_hallucination_sample(self):
        sample = RAGSample(
            question="What is the capital of France?",
            retrieved_contexts=["France is a country in Europe"],
            generated_answer="The capital is Berlin with 5 million people",
            ground_truth_answer="Paris",
            ground_truth_contexts=["Paris is the capital of France"],
        )
        report = self.evaluator.evaluate([sample])
        self.assertLess(report.avg_faithfulness, 0.5)
        self.assertGreater(report.hallucination_rate, 0)

    def test_empty_contexts(self):
        sample = RAGSample(
            question="What is X?",
            retrieved_contexts=[],
            generated_answer="X is unknown",
            ground_truth_answer="X is Y",
            ground_truth_contexts=["X is Y"],
        )
        report = self.evaluator.evaluate([sample])
        self.assertEqual(report.avg_context_precision, 0.0)

    def test_report_summary(self):
        samples = [
            RAGSample(
                question="Q1",
                retrieved_contexts=["context 1"],
                generated_answer="answer 1",
                ground_truth_answer="answer 1",
                ground_truth_contexts=["context 1"],
            ),
            RAGSample(
                question="Q2",
                retrieved_contexts=["context 2"],
                generated_answer="answer 2",
                ground_truth_answer="answer 2",
                ground_truth_contexts=["context 2"],
            ),
        ]
        report = self.evaluator.evaluate(samples)
        self.assertEqual(report.total_samples, 2)
        summary = report.summary()
        self.assertIn("RAG Evaluation Report", summary)
        self.assertIn("2 samples", summary)

    def test_report_serialization(self):
        sample = RAGSample(
            question="Q",
            retrieved_contexts=["ctx"],
            generated_answer="ans",
            ground_truth_answer="ans",
            ground_truth_contexts=["ctx"],
        )
        report = self.evaluator.evaluate([sample])
        json_str = report.to_json()
        self.assertIn("avg_faithfulness", json_str)
        self.assertIn("hallucination_rate", json_str)


class TestContextMetrics(unittest.TestCase):

    def setUp(self):
        self.evaluator = RAGEvaluator(llm_judge=HeuristicJudge())

    def test_precision_all_relevant(self):
        sample = RAGSample(
            question="Q",
            retrieved_contexts=["exact ground truth context"],
            generated_answer="answer",
            ground_truth_answer="answer",
            ground_truth_contexts=["exact ground truth context"],
        )
        report = self.evaluator.evaluate([sample])
        self.assertGreater(report.avg_context_precision, 0.5)

    def test_precision_none_relevant(self):
        sample = RAGSample(
            question="Q",
            retrieved_contexts=["completely unrelated text about cooking"],
            generated_answer="answer",
            ground_truth_answer="answer",
            ground_truth_contexts=["the actual relevant context about law"],
        )
        report = self.evaluator.evaluate([sample])
        self.assertLess(report.avg_context_precision, 0.3)

    def test_recall_missing_contexts(self):
        sample = RAGSample(
            question="Q",
            retrieved_contexts=["only one context"],
            generated_answer="answer",
            ground_truth_answer="answer",
            ground_truth_contexts=["context A completely different", "context B unrelated", "context C nothing matches"],
        )
        report = self.evaluator.evaluate([sample])
        self.assertLess(report.avg_context_recall, 0.5)


if __name__ == "__main__":
    unittest.main()
