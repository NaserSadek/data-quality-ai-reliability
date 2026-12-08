
"""
Human-in-the-Loop Review Module
Trustworthy AI Decision Support System
"""

from pathlib import Path

import pandas as pd

from src.data_generator import generate_data
from src.database import build_reference_dataset
from src.corruption import corrupt_data
from src.validation import validate_data
from src.imputation import ml_imputation
from src.ranking import rank_data


def build_review_queue(
    data,
    capacity=10_000,
    threshold_margin=1.0
):
    """Identify records requiring potential human review."""

    if not 1 <= capacity <= len(data):
        raise ValueError("Invalid capacity.")

    if threshold_margin < 0:
        raise ValueError("Invalid threshold margin.")

    ranked = rank_data(data)

    cutoff = ranked.score.iloc[capacity - 1]

    # 1. Determine selection status
    ranked["selected"] = ranked["rank"] <= capacity

    # 2. Calculate distance from decision boundary
    ranked["cutoff_distance"] = (
        ranked.score - cutoff
    ).abs()

    # 3. Identify borderline decisions
    ranked["borderline"] = (
        ranked.cutoff_distance <= threshold_margin
    )

    # 4. Determine potential review requirement
    ranked["needs_review"] = (
        ranked.review_flag
        | ranked.borderline
    )

    # 5. Calculate a heuristic review priority
    ranked["review_priority"] = (
        3 * ranked.conflict.astype(int)
        + 2 * ranked.bad_income.astype(int)
        + 2 * ranked.bad_cost.astype(int)
        + 2 * ranked.bad_size.astype(int)
        + 4 * ranked.borderline.astype(int)
    )

    # 6. Build review queue
    queue = ranked[
        ranked.needs_review
    ].copy()

    queue = queue.sort_values(
        [
            "review_priority",
            "cutoff_distance",
            "household_id"
        ],
        ascending=[False, True, True]
    )

    return ranked, queue


def evaluate_review(ranked, reference, capacity=10_000):
    """Evaluate review flags against the synthetic reference."""

    reference_top = set(
        rank_data(reference)
        .head(capacity)
        .household_id
    )

    reference_selected = ranked.household_id.isin(
        reference_top
    )

    # Incorrectly selected households
    false_positive = (
        ranked.selected
        & ~reference_selected
    )

    # Incorrectly excluded households
    false_negative = (
        ~ranked.selected
        & reference_selected
    )

    mismatch = false_positive | false_negative

    flagged = ranked.needs_review

    total_errors = int(mismatch.sum())

    detected_errors = int(
        (mismatch & flagged).sum()
    )

    review_recall = (
        100 * detected_errors / total_errors
        if total_errors else 0.0
    )

    return {
        "total_households": len(ranked),

        "selected_households":
            int(ranked.selected.sum()),

        "total_flagged":
            int(flagged.sum()),

        "selected_flagged":
            int((flagged & ranked.selected).sum()),

        "excluded_flagged":
            int((flagged & ~ranked.selected).sum()),

        "false_positives":
            int(false_positive.sum()),

        "false_negatives":
            int(false_negative.sum()),

        "total_decision_errors":
            total_errors,

        "flagged_decision_errors":
            detected_errors,

        "unflagged_decision_errors":
            total_errors - detected_errors,

        "review_recall_pct":
            review_recall
    }


def regional_audit(ranked, reference, capacity=10_000):
    """Compare reference recovery across fictional regions."""

    reference_top = rank_data(reference).head(
        capacity
    ).copy()

    selected_ids = set(
        ranked.loc[
            ranked.selected,
            "household_id"
        ]
    )

    reference_top["recovered"] = (
        reference_top.household_id.isin(selected_ids)
    )

    regional = reference_top.groupby("region").agg(
        reference_households=("household_id", "count"),
        recovered_households=("recovered", "sum"),
        recovery_rate=("recovered", "mean")
    )

    regional["recovery_pct"] = (
        regional.recovery_rate * 100
    )

    return regional.drop(columns="recovery_rate")


if __name__ == "__main__":

    households, members = generate_data()

    reference = build_reference_dataset(
        households, members
    )

    raw = corrupt_data(reference)

    validated = validate_data(raw)

    ml_data = ml_imputation(validated)

    ranked, queue = build_review_queue(ml_data)

    report = evaluate_review(
        ranked,
        reference
    )

    regional = regional_audit(
        ranked,
        reference
    )

    print("=" * 60)
    print("HUMAN REVIEW ENGINE")
    print("=" * 60)

    print("\nREVIEW EVALUATION")

    for key, value in report.items():

        if isinstance(value, float):
            print(f"{key}: {value:.2f}")
        else:
            print(f"{key}: {value:,}")

    print("\nTOP 10 REVIEW PRIORITIES")

    print(queue[
        [
            "household_id",
            "rank",
            "selected",
            "score",
            "review_priority"
        ]
    ].head(10).round(2).to_string(index=False))

    print("\nREGIONAL AUDIT")
    print(regional.round(2).to_string())

    output = Path("results/v3")
    output.mkdir(parents=True, exist_ok=True)

    queue.to_csv(
        output / "review_queue.csv",
        index=False
    )

    pd.DataFrame([report]).to_csv(
        output / "review_summary.csv",
        index=False
    )

    regional.to_csv(
        output / "region_audit.csv"
    )

    print("\nReview results saved to results/v3/")
    print("Human review engine completed successfully.")
