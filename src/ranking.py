
"""
Household Ranking Engine
Trustworthy AI Decision Support System

Uses a synthetic scoring rule for research experiments.
Not a real-world humanitarian eligibility policy.
"""

import pandas as pd

from src.data_generator import generate_data
from src.database import build_reference_dataset
from src.corruption import corrupt_data
from src.validation import (
    validate_data,
    median_imputation
)
from src.imputation import ml_imputation


def rank_data(data):
    """Calculate and rank household priority scores."""

    ranked = data.copy()

    # Prevent division by zero
    size = ranked.reported_size.clip(lower=1)

    # Calculate synthetic priority score
    ranked["score"] = (
        2 * size
        + 3 * ranked.children
        + 1.5 * ranked.older_adults
        - 0.045 * ranked.income.fillna(0) / size
        + 0.015 * ranked.housing_cost.fillna(0) / size
    )

    # Sort by priority score
    ranked = ranked.sort_values(
        ["score", "household_id"],
        ascending=[False, True],
        kind="stable"
    ).reset_index(drop=True)

    # Assign ranking position
    ranked["rank"] = range(1, len(ranked) + 1)

    return ranked


def select_households(data, capacity=10_000):
    """Select records under a fixed assistance capacity."""

    if not 1 <= capacity <= len(data):
        raise ValueError("Invalid assistance capacity.")

    ranked = rank_data(data)

    return ranked.head(capacity).copy()


def selection_summary(data, capacity=10_000):
    """Summarise selected records and duplicate slots."""

    selected = select_households(data, capacity)

    unique_households = selected.household_id.nunique()

    return {
        "selected_records": len(selected),
        "unique_households": unique_households,
        "duplicate_slots": (
            len(selected) - unique_households
        ),
        "cutoff_score": selected.score.iloc[-1]
    }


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
        "Reference": reference,
        "Raw": raw,
        "Validated": validated,
        "Median": median_data,
        "Machine Learning": ml_data
    }

    print("=" * 60)
    print("HOUSEHOLD RANKING ENGINE")
    print("=" * 60)

    results = pd.DataFrame({
        name: selection_summary(data)
        for name, data in datasets.items()
    }).T

    print("\nSELECTION SUMMARY")
    print(results.round(2).to_string())

    selected = select_households(ml_data)

    print("\nTOP 10 HOUSEHOLDS - ML CLEANED DATA")

    print(
        selected[
            [
                "rank",
                "household_id",
                "actual_size",
                "children",
                "income",
                "score"
            ]
        ].head(10).round(2).to_string(index=False)
    )

    print("\nRanking completed successfully.")
