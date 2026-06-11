"""
RAG Evaluation Framework — Demo & Tests
"""

from src.python.rag_eval import (
    RAGSample, RAGEvaluator, HeuristicJudge, EvaluationReport
)


def get_legal_samples() -> list[RAGSample]:
    """Legal domain evaluation samples."""
    return [
        RAGSample(
            question="What is the statute of limitations for breach of contract in Brazil?",
            retrieved_contexts=[
                "Article 205 of the Brazilian Civil Code establishes a 10-year general statute of limitations.",
                "Article 206 specifies a 1-year limit for claims arising from commercial transactions.",
                "The Consumer Defense Code (CDC) provides a 5-year limit for product liability claims.",
            ],
            generated_answer="The statute of limitations for breach of contract in Brazil is 10 years according to Article 205 of the Civil Code.",
            ground_truth_answer="10 years for general contracts (Article 205, Civil Code).",
            ground_truth_contexts=[
                "Article 205 of the Brazilian Civil Code establishes a 10-year general statute of limitations.",
            ],
        ),
        RAGSample(
            question="Can an employer terminate a pregnant employee?",
            retrieved_contexts=[
                "Article 391-A of the CLT guarantees job stability for pregnant employees from confirmation of pregnancy until 5 months after childbirth.",
                "Constitutional Amendment 72/2013 extended domestic workers' rights.",
                "The stability period begins from pregnancy confirmation, not from communication to the employer.",
            ],
            generated_answer="No, an employer cannot terminate a pregnant employee. Article 391-A of the CLT guarantees job stability from pregnancy confirmation until 5 months after childbirth.",
            ground_truth_answer="No, pregnant employees have job stability from confirmation until 5 months postpartum (Art. 391-A, CLT).",
            ground_truth_contexts=[
                "Article 391-A of the CLT guarantees job stability for pregnant employees from confirmation of pregnancy until 5 months after childbirth.",
            ],
        ),
        RAGSample(
            question="What are the requirements for a valid will in Brazil?",
            retrieved_contexts=[
                "A holographic will requires the testator's own handwriting and signature.",
                "A public will is executed before a notary public and two witnesses.",
                "The Civil Code requires the testator to be of sound mind at the time of execution.",
            ],
            generated_answer="A valid will in Brazil requires the testator to be of sound mind. For a holographic will, it must be handwritten and signed by the testator. For a public will, it must be executed before a notary and two witnesses.",
            ground_truth_answer="Testator must be of sound mind. Holographic: handwritten + signed. Public: notary + 2 witnesses.",
            ground_truth_contexts=[
                "A holographic will requires the testator's own handwriting and signature.",
                "A public will is executed before a notary public and two witnesses.",
                "The Civil Code requires the testator to be of sound mind at the time of execution.",
            ],
        ),
        RAGSample(
            question="What is the penalty for tax evasion in Brazil?",
            retrieved_contexts=[
                "Tax evasion (sonegação fiscal) is defined in Law 4.729/1965 (Tax Crimes Act).",
                "The penalty ranges from 2 to 5 years of imprisonment plus a fine.",
                "The fine is 10 to 20 times the amount of tax evaded.",
            ],
            generated_answer="Tax evasion in Brazil carries a penalty of 2 to 5 years imprisonment plus a fine of 10 to 20 times the evaded tax amount, as defined in Law 4.729/1965.",
            ground_truth_answer="2-5 years imprisonment + fine of 10-20x evaded amount (Law 4.729/1965).",
            ground_truth_contexts=[
                "The penalty ranges from 2 to 5 years of imprisonment plus a fine.",
                "The fine is 10 to 20 times the amount of tax evaded.",
            ],
        ),
        RAGSample(
            question="How does the LGPD define personal data?",
            retrieved_contexts=[
                "The LGPD (Lei Geral de Proteção de Dados) is Brazil's data protection law, enacted in 2018.",
                "Article 5, Item I defines personal data as information related to an identified or identifiable natural person.",
                "Sensitive personal data includes racial origin, religious belief, political opinion, health data, and biometric data.",
            ],
            generated_answer="Under the LGPD, personal data is defined in Article 5, Item I as any information related to an identified or identifiable natural person.",
            ground_truth_answer="Information related to an identified or identifiable natural person (Art. 5, I, LGPD).",
            ground_truth_contexts=[
                "Article 5, Item I defines personal data as information related to an identified or identifiable natural person.",
            ],
        ),
    ]


def get_hallucination_samples() -> list[RAGSample]:
    """Samples designed to test hallucination detection."""
    return [
        RAGSample(
            question="What is the capital of France?",
            retrieved_contexts=[
                "France is a country in Western Europe.",
                "Paris is the largest city in France with over 2 million inhabitants.",
            ],
            generated_answer="The capital of France is Paris, which has exactly 2,161,000 residents and was founded in 300 BC.",
            ground_truth_answer="Paris is the capital of France.",
            ground_truth_contexts=[
                "Paris is the capital and most populous city of France.",
            ],
        ),
        RAGSample(
            question="When was the Brazilian Constitution enacted?",
            retrieved_contexts=[
                "The current Brazilian Constitution was promulgated on October 5, 1988.",
                "It is known as the 'Citizen Constitution' for its emphasis on individual rights.",
            ],
            generated_answer="The Brazilian Constitution was enacted on October 5, 1988, drafted by a constituent assembly of 559 members over 20 months.",
            ground_truth_answer="October 5, 1988.",
            ground_truth_contexts=[
                "The current Brazilian Constitution was promulgated on October 5, 1988.",
            ],
        ),
    ]


def main():
    evaluator = RAGEvaluator(llm_judge=HeuristicJudge())

    print("=" * 60)
    print("RAG EVALUATION — LEGAL DOMAIN")
    print("=" * 60)

    legal_samples = get_legal_samples()
    report = evaluator.evaluate(legal_samples)
    print(report.summary())

    print("\nPer-sample details:")
    for s in report.sample_scores:
        status = "✅" if s.faithfulness >= 0.5 else "⚠️ HALLUCINATION"
        print(f"  {status} {s.question[:60]}...")
        print(f"     precision={s.context_precision:.2f} recall={s.context_recall:.2f} "
              f"faith={s.faithfulness:.2f} relev={s.answer_relevancy:.2f}")
        for note in s.notes:
            print(f"     → {note}")

    print("\n" + "=" * 60)
    print("RAG EVALUATION — HALLUCINATION DETECTION")
    print("=" * 60)

    hall_samples = get_hallucination_samples()
    hall_report = evaluator.evaluate(hall_samples)
    print(hall_report.summary())

    for s in hall_report.sample_scores:
        status = "✅" if s.faithfulness >= 0.5 else "⚠️ HALLUCINATION DETECTED"
        print(f"  {status} {s.question}")
        print(f"     faithfulness={s.faithfulness:.2f}")
        for note in s.notes:
            print(f"     → {note}")

    # Save report
    report.save("docs/legal-eval-report.json")
    hall_report.save("docs/hallucination-eval-report.json")
    print("\nReports saved to docs/")


if __name__ == "__main__":
    main()
