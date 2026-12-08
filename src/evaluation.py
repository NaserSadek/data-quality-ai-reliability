
"""
Decision Reliability and Evaluation Module
Trustworthy AI Decision Support System
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.data_generator import generate_data
from src.database import build_reference_dataset
from src.corruption import corrupt_data
from src.validation import (
    validate_data,
    median_imputation
)
from src.imputation import ml_imputation
from src.ranking import rank_data


def evaluate_ranking(data, reference, capacity=10_000):
    """Evaluate agreement with the synthetic reference."""

    if not 1 <= capacity <= min(len(data), len(reference)):
        raise ValueError("Invalid selection capacity.")

    reference_ranked = rank_data(reference)
    ranked = rank_data(data)

    # 1. Reference and predicted selections
    reference_top = set(
        reference_ranked.head(capacity).household_id
    )

    selected = set(
        ranked.head(capacity).household_id
    )

    # 2. Correct and incorrect selections
    recovered = len(selected & reference_top)

    false_positives = len(selected - reference_top)
    false_negatives = len(reference_top - selected)

    duplicate_slots = capacity - len(selected)

    # 3. Classification metrics
    precision = recovered / len(selected)
    recall = recovered / len(reference_top)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    jaccard = recovered / len(
        selected | reference_top
    )

    # 4. Ranking displacement
    reference_positions = pd.Series(
        np.arange(1, len(reference_ranked) + 1),
        index=reference_ranked.household_id.to_numpy()
    )

    unique_ranked = ranked.drop_duplicates(
        "household_id"
    )

    positions = pd.Series(
        np.arange(1, len(unique_ranked) + 1),
        index=unique_ranked.household_id.to_numpy()
    )

    aligned = reference_positions.reindex(
        positions.index
    )

    rank_mae = (positions - aligned).abs().mean()

    rank_correlation = positions.corr(aligned)

    return {
        "recovery_pct": 100 * recall,
        "precision_pct": 100 * precision,
        "f1_pct": 100 * f1,
        "jaccard_pct": 100 * jaccard,
        "correct_selections": recovered,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "duplicate_slots": duplicate_slots,
        "wrong_slots": capacity - recovered,
        "rank_mae": rank_mae,
        "rank_correlation": rank_correlation
    }


def compare_methods(datasets, reference, capacity=10_000):
    """Compare different data processing methods."""

    return pd.DataFrame({
        name: evaluate_ranking(
            data,
            reference,
            capacity
        )
        for name, data in datasets.items()
    }).T


def export_results(results):
    """Save evaluation results and figures."""

    output = Path("results/v3")
    output.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output / "evaluation_results.csv",
        index_label="method"
    )

    ax = results.recovery_pct.plot.bar(
        figsize=(10, 6),
        color=["#dc6666", "#e0ad55", "#6495ed", "#2e9d78"],
        rot=0
    )

    ax.set_title("Decision Reliability Comparison")
    ax.set_ylabel("Reference Recovery (%)")
    ax.set_ylim(0, 110)

    ax.bar_label(
        ax.containers[0],
        fmt="%.2f%%",
        padding=3
    )

    plt.tight_layout()

    plt.savefig(
        output / "recovery_comparison.png",
        dpi=200
    )

    plt.close()


if __name__ == "__main__":

    households, members = generate_data()

    reference = build_reference_dataset(
        households, members
    )

    raw = corrupt_data(reference)

    validated = validate_data(raw)

    median_data = median_imputation(validated)

    ml_data = ml_imputation(validated)

    datasets = {
        "Raw": raw,
        "Validated": validated,
        "Median": median_data,
        "Machine Learning": ml_data
    }

    results = compare_methods(
        datasets,
        reference
    )

    print("=" * 60)
    print("DECISION RELIABILITY EVALUATION")
    print("=" * 60)

    print("\nRECOVERY AND ACCURACY")

    print(results[
        [
            "recovery_pct",
            "precision_pct",
            "f1_pct",
            "jaccard_pct"
        ]
    ].round(2).to_string())

    print("\nSELECTION ERRORS")

    print(results[
        [
            "correct_selections",
            "false_positives",
            "false_negatives",
            "duplicate_slots",
            "wrong_slots"
        ]
    ].astype(int).to_string())

    print("\nRANKING STABILITY")

    print(results[
        [
            "rank_mae",
            "rank_correlation"
        ]
    ].round(4).to_string())

    export_results(results)

    print("\nResults saved to results/v3/")
    print("Evaluation completed successfully.")
