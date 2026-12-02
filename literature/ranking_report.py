"""
Generate and export a paper-ranking evaluation report.
"""

import csv
import os

from literature.ranking_evaluation import evaluate_ranking_strategies
from literature.retrieval_evaluation_dataset import EVALUATION_DATASET


def export_ranking_report(results, output_path):
    """Export ranking strategy metrics and query details to CSV."""

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as csvfile:

        fieldnames = [
            "strategy",
            "query",
            "predicted_paper",
            "relevant_papers",
            "correct",
            "reciprocal_rank",
            "accuracy",
            "mrr"
        ]

        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for strategy, metrics in results.items():

            for detail in metrics["details"]:

                writer.writerow({
                    "strategy": strategy,
                    "query": detail["query"],
                    "predicted_paper": detail["predicted_paper"],
                    "relevant_papers": "; ".join(
                        detail["relevant_papers"]
                    ),
                    "correct": detail["correct"],
                    "reciprocal_rank": detail["reciprocal_rank"],
                    "accuracy": metrics["accuracy"],
                    "mrr": metrics["mrr"]
                })


def generate_ranking_report():
    """Run evaluation and generate the CSV report."""

    results = evaluate_ranking_strategies(EVALUATION_DATASET)

    print("\nRANKING STRATEGY EVALUATION REPORT")
    print("-" * 45)

    for strategy, metrics in results.items():

        print(f"\nStrategy: {strategy}")
        print(f"Accuracy: {metrics['accuracy']:.2f}")
        print(f"MRR: {metrics['mrr']:.2f}")

    best_strategy = max(
        results,
        key=lambda strategy: (
            results[strategy]["accuracy"],
            results[strategy]["mrr"]
        )
    )

    print("\nBest Ranking Strategy:", best_strategy)

    output_path = "reports/ranking_evaluation_report.csv"

    export_ranking_report(results, output_path)

    print("\nCSV report saved to:", output_path)

    return results


if __name__ == "__main__":
    generate_ranking_report()