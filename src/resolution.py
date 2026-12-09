
"""
Multi-source Conflict Resolution Engine
Trustworthy AI Decision Support System
Version 4.0

Compares five strategies for resolving conflicting
observations without accessing reference values.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_generator import generate_data
from src.database import build_reference_dataset
from src.advanced_corruption import generate_advanced_data


# Initial hypothetical source weights
SOURCE_WEIGHTS = {
    "registration": 1.0,
    "field_survey": 3.0,
    "partner_database": 2.0
}


METHODS = [
    "latest",
    "mean",
    "median",
    "source_weighted",
    "source_recency"
]


def resolve_conflicts(
    provenance,
    half_life_days=90
):
    """Resolve observations using five strategies."""

    if half_life_days <= 0:
        raise ValueError("Invalid half-life.")

    keys = ["household_id", "field"]

    # 1. Preserve all household-field combinations
    result = provenance.groupby(keys).agg(
        total_observations=(
            "observation_id", "count"
        )
    )

    # 2. Keep available and valid observations
    valid = provenance[
        provenance.reported_value.between(20, 3500)
    ].copy()

    # 3. Assign hypothetical source weights
    valid["source_weight"] = (
        valid.source.map(SOURCE_WEIGHTS)
    )

    if valid.source_weight.isna().any():
        raise ValueError("Unknown data source.")

    # 4. Apply temporal decay
    valid["recency_weight"] = np.exp2(
        -valid.age_days / half_life_days
    )

    valid["combined_weight"] = (
        valid.source_weight
        * valid.recency_weight
    )

    # 5. Calculate weighted values
    valid["source_product"] = (
        valid.reported_value
        * valid.source_weight
    )

    valid["combined_product"] = (
        valid.reported_value
        * valid.combined_weight
    )

    grouped = valid.groupby(keys)

    result["valid_sources"] = (
        grouped.source.nunique()
    )

    result["valid_sources"] = (
        result.valid_sources
        .fillna(0)
        .astype(int)
    )

    # METHOD 1: Latest available observation
    latest = valid.sort_values(
        ["age_days", "observation_id"]
    ).drop_duplicates(
        keys,
        keep="first"
    ).set_index(keys)

    result["latest"] = latest.reported_value

    result["latest_source"] = latest.source

    result["latest_observation_id"] = (
        latest.observation_id
    )

    # METHOD 2: Arithmetic mean
    result["mean"] = (
        grouped.reported_value.mean()
    )

    # METHOD 3: Median
    result["median"] = (
        grouped.reported_value.median()
    )

    # METHOD 4: Source-weighted mean
    result["source_weighted"] = (
        grouped.source_product.sum()
        / grouped.source_weight.sum()
    )

    # METHOD 5: Source and recency weighted mean
    result["source_recency"] = (
        grouped.combined_product.sum()
        / grouped.combined_weight.sum()
    )

    return result.reset_index()


def evaluate_resolution(resolved, reference):
    """Evaluate estimates against synthetic reference values."""

    # Reference values are used ONLY for evaluation
    truth = reference.melt(

        id_vars=["household_id"],

        value_vars=[
            "income",
            "housing_cost"
        ],

        var_name="field",

        value_name="reference_value"
    )

    comparison = truth.merge(

        resolved,

        on=["household_id", "field"],

        how="left",

        validate="one_to_one"
    )

    results = []

    for field in ["income", "housing_cost"]:

        field_data = comparison[
            comparison.field.eq(field)
        ]

        subsets = {

            "all_households": field_data,

            "multiple_sources": field_data[
                field_data.valid_sources >= 2
            ]
        }

        for subset, data in subsets.items():

            for method in METHODS:

                available = data[method].notna()

                evaluated = data.loc[available]

                errors = (
                    evaluated[method]
                    - evaluated.reference_value
                )

                results.append({

                    "field": field,

                    "subset": subset,

                    "method": method,

                    "total_fields": len(data),

                    "estimated_fields":
                        int(available.sum()),

                    "coverage_pct":
                        100 * available.mean()
                        if len(data) else np.nan,

                    "mae":
                        errors.abs().mean(),

                    "rmse":
                        np.sqrt(
                            (errors ** 2).mean()
                        ),

                    "mean_bias":
                        errors.mean()
                })

    return pd.DataFrame(results)


if __name__ == "__main__":

    households, members = generate_data()

    reference = build_reference_dataset(
        households,
        members
    )

    baseline, advanced, audit = (
        generate_advanced_data(reference)
    )

    print("=" * 65)
    print("CONFLICT RESOLUTION ENGINE - V4")
    print("=" * 65)

    reports = []

    for scenario, observations in [

        ("Baseline", baseline),

        ("Advanced", advanced)

    ]:

        print(f"\nSCENARIO: {scenario}")

        resolved = resolve_conflicts(
            observations
        )

        metrics = evaluate_resolution(
            resolved,
            reference
        )

        metrics.insert(
            0,
            "scenario",
            scenario
        )

        reports.append(metrics)

        print("\nMEAN ABSOLUTE ERROR")

        summary = metrics[
            metrics.subset.eq("all_households")
        ].pivot(
            index="method",
            columns="field",
            values="mae"
        )

        print(summary.round(2).to_string())

        print("\nMULTI-SOURCE CASES ONLY")

        multi = metrics[
            metrics.subset.eq("multiple_sources")
        ].pivot(
            index="method",
            columns="field",
            values="mae"
        )

        print(multi.round(2).to_string())

        print("\nALL-MISSING FIELDS:")

        print(
            resolved[
                resolved.valid_sources.eq(0)
            ].groupby("field").size().to_string()
        )

    final_report = pd.concat(
        reports,
        ignore_index=True
    )

    output = Path("results/v4")

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    final_report.to_csv(

        output / "resolution_comparison.csv",

        index=False
    )

    print("\nResults saved to results/v4/")

    print(
        "Conflict resolution completed successfully."
    )
