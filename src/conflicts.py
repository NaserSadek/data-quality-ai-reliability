
"""
Multi-source Conflict Detection Engine
Trustworthy AI Decision Support System
Version 4.0

Detects and quantifies disagreement between
multiple observations of the same household field.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_generator import generate_data
from src.database import build_reference_dataset
from src.provenance import generate_source_data


def detect_conflicts(
    provenance,
    threshold=0.20,
    high_threshold=0.50
):
    """Measure disagreement between data sources."""

    if not 0 <= threshold < high_threshold:
        raise ValueError("Invalid conflict thresholds.")

    data = provenance.copy()

    # 1. Identify available observations
    data["available_source"] = data["source"].where(
        data.reported_value.notna()
    )

    # 2. Group observations by household and field
    grouped = data.groupby(
        ["household_id", "field"]
    )

    conflicts = grouped.agg(

        total_observations=(
            "observation_id", "count"
        ),

        total_sources=(
            "source", "nunique"
        ),

        valid_observations=(
            "reported_value", "count"
        ),

        valid_sources=(
            "available_source", "nunique"
        ),

        min_value=(
            "reported_value", "min"
        ),

        max_value=(
            "reported_value", "max"
        ),

        median_value=(
            "reported_value", "median"
        ),

        mean_value=(
            "reported_value", "mean"
        ),

        std_value=(
            "reported_value", "std"
        )

    ).reset_index()

    # 3. Count missing observations
    conflicts["missing_observations"] = (
        conflicts.total_observations
        - conflicts.valid_observations
    )

    # 4. Calculate absolute disagreement
    conflicts["absolute_disagreement"] = (
        conflicts.max_value
        - conflicts.min_value
    )

    # 5. Calculate relative disagreement
    denominator = (
        conflicts.median_value.abs()
        .clip(lower=1)
    )

    conflicts["relative_disagreement"] = (
        conflicts.absolute_disagreement
        / denominator
    )

    # A single source cannot establish agreement
    comparable = conflicts.valid_sources >= 2

    conflicts.loc[
        ~comparable,
        "relative_disagreement"
    ] = np.nan

    # 6. Classify conflict severity
    conditions = [

        conflicts.valid_sources == 0,

        conflicts.valid_sources == 1,

        conflicts.relative_disagreement
        >= high_threshold,

        conflicts.relative_disagreement
        >= threshold
    ]

    categories = [
        "all_missing",
        "single_source",
        "high_conflict",
        "moderate_conflict"
    ]

    conflicts["conflict_level"] = np.select(
        conditions,
        categories,
        default="low_disagreement"
    )

    # 7. Identify significant conflicts
    conflicts["has_conflict"] = (
        conflicts.conflict_level.isin([
            "high_conflict",
            "moderate_conflict"
        ])
    )

    # 8. Identify fields needing potential review
    conflicts["needs_review"] = (
        conflicts.conflict_level.isin([
            "all_missing",
            "single_source",
            "high_conflict",
            "moderate_conflict"
        ])
    )

    return conflicts


def summarise_conflicts(conflicts):
    """Summarise disagreement across fields."""

    summary = pd.crosstab(
        conflicts["field"],
        conflicts["conflict_level"]
    )

    categories = [
        "all_missing",
        "single_source",
        "low_disagreement",
        "moderate_conflict",
        "high_conflict"
    ]

    return summary.reindex(
        columns=categories,
        fill_value=0
    )


def household_conflict_summary(conflicts):
    """Summarise quality risks at household level."""

    return conflicts.groupby(
        "household_id"
    ).agg(

        conflicting_fields=(
            "has_conflict", "sum"
        ),

        fields_needing_review=(
            "needs_review", "sum"
        ),

        max_disagreement=(
            "relative_disagreement", "max"
        ),

        available_sources=(
            "valid_sources", "max"
        )

    ).reset_index()


if __name__ == "__main__":

    households, members = generate_data()

    reference = build_reference_dataset(
        households,
        members
    )

    provenance = generate_source_data(
        reference
    )

    conflicts = detect_conflicts(
        provenance
    )

    summary = summarise_conflicts(
        conflicts
    )

    household_summary = household_conflict_summary(
        conflicts
    )

    print("=" * 65)
    print("MULTI-SOURCE CONFLICT DETECTION - V4")
    print("=" * 65)

    print(
        f"\nAnalysed household fields: "
        f"{len(conflicts):,}"
    )

    print(
        f"Conflicting fields: "
        f"{conflicts.has_conflict.sum():,}"
    )

    print(
        f"Fields needing review: "
        f"{conflicts.needs_review.sum():,}"
    )

    affected = household_summary[
        household_summary.conflicting_fields > 0
    ]

    print(
        f"Households with conflicts: "
        f"{len(affected):,}"
    )

    print("\nCONFLICT SUMMARY")

    print(summary.to_string())

    print("\nTOP 10 FIELD CONFLICTS")

    top_conflicts = conflicts[
        conflicts.has_conflict
    ].nlargest(
        10,
        "relative_disagreement"
    )

    print(
        top_conflicts[
            [
                "household_id",
                "field",
                "valid_sources",
                "min_value",
                "max_value",
                "relative_disagreement",
                "conflict_level"
            ]
        ].round(3).to_string(index=False)
    )

    # Export experimental results
    output = Path("results/v4")

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    summary.to_csv(
        output / "conflict_summary.csv"
    )

    conflicts.to_csv(
        output / "field_conflicts.csv",
        index=False
    )

    household_summary.to_csv(
        output / "household_conflicts.csv",
        index=False
    )

    print("\nResults saved to results/v4/")
    print("Conflict detection completed successfully.")
