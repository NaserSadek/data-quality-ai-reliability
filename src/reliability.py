
"""
Data-driven Source Reliability Estimation
Trustworthy AI Decision Support System
Version 4.0

Learns field-specific source weights from a simulated
verified calibration sample and evaluates the learned
weights on separate households.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_generator import generate_data
from src.database import build_reference_dataset
from src.advanced_corruption import generate_advanced_data
from src.resolution import resolve_conflicts, METHODS


def split_households(
    reference,
    calibration_rate=0.05,
    seed=2029
):
    """Create disjoint calibration and test sets."""

    if not 0 < calibration_rate < 1:
        raise ValueError("Invalid calibration rate.")

    rng = np.random.default_rng(seed)

    ids = reference.household_id.to_numpy()

    n_calibration = int(
        len(ids) * calibration_rate
    )

    if not 1 <= n_calibration < len(ids):
        raise ValueError("Invalid calibration size.")

    calibration_ids = rng.choice(
        ids,
        size=n_calibration,
        replace=False
    )

    mask = reference.household_id.isin(
        calibration_ids
    )

    calibration = reference.loc[mask].copy()

    test = reference.loc[~mask].copy()

    return calibration, test


def learn_source_weights(
    observations,
    verified_data
):
    """Estimate source weights from verified observations."""

    truth = verified_data.melt(

        id_vars=["household_id"],

        value_vars=[
            "income",
            "housing_cost"
        ],

        var_name="field",

        value_name="verified_value"
    )

    matched = observations.merge(

        truth,

        on=["household_id", "field"],

        how="inner",

        validate="many_to_one"
    )

    matched = matched[
        matched.reported_value.between(20, 3500)
    ].copy()

    # Calculate estimation errors
    matched["error"] = (
        matched.reported_value
        - matched.verified_value
    )

    matched["absolute_error"] = (
        matched.error.abs()
    )

    matched["squared_error"] = (
        matched.error ** 2
    )

    # Learn separate weights for each source and field
    reliability = matched.groupby(
        ["source", "field"]
    ).agg(

        verified_observations=(
            "observation_id", "count"
        ),

        mae=(
            "absolute_error", "mean"
        ),

        mse=(
            "squared_error", "mean"
        ),

        mean_bias=(
            "error", "mean"
        )

    ).reset_index()

    reliability["rmse"] = np.sqrt(
        reliability.mse
    )

    # Inverse mean squared error weighting
    reliability["raw_weight"] = (
        1 / reliability.mse.clip(lower=1)
    )

    # Normalise weights within each field
    reliability["learned_weight"] = (
        reliability.raw_weight
        / reliability.groupby("field")
        .raw_weight.transform("sum")
    )

    return reliability


def resolve_learned(
    observations,
    reliability,
    half_life_days=90
):
    """Resolve conflicts using learned source weights."""

    if half_life_days <= 0:
        raise ValueError("Invalid half-life.")

    keys = ["household_id", "field"]

    # Keep all five existing baseline strategies
    resolved = resolve_conflicts(
        observations,
        half_life_days=half_life_days
    )

    valid = observations[
        observations.reported_value.between(
            20, 3500
        )
    ].copy()

    valid = valid.merge(

        reliability[
            [
                "source",
                "field",
                "learned_weight"
            ]
        ],

        on=["source", "field"],

        how="left",

        validate="many_to_one"
    )

    if valid.learned_weight.isna().any():
        raise ValueError(
            "Missing learned source weights."
        )

    # METHOD 6: Learned source weighting
    valid["weighted_value"] = (
        valid.reported_value
        * valid.learned_weight
    )

    # METHOD 7: Learned source + recency weighting
    valid["recency_weight"] = np.exp2(
        -valid.age_days / half_life_days
    )

    valid["combined_weight"] = (
        valid.learned_weight
        * valid.recency_weight
    )

    valid["combined_value"] = (
        valid.reported_value
        * valid.combined_weight
    )

    grouped = valid.groupby(keys)

    estimates = pd.DataFrame({

        "learned_source": (
            grouped.weighted_value.sum()
            / grouped.learned_weight.sum()
        ),

        "learned_recency": (
            grouped.combined_value.sum()
            / grouped.combined_weight.sum()
        )

    }).reset_index()

    return resolved.merge(

        estimates,

        on=keys,

        how="left",

        validate="one_to_one"
    )


def evaluate_methods(resolved, test_reference):
    """Evaluate seven strategies on independent households."""

    methods = METHODS + [
        "learned_source",
        "learned_recency"
    ]

    truth = test_reference.melt(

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

            for method in methods:

                available = data[method].notna()

                errors = (
                    data.loc[available, method]
                    - data.loc[
                        available,
                        "reference_value"
                    ]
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

    calibration, test = split_households(
        reference
    )

    calibration_observations = advanced[
        advanced.household_id.isin(
            calibration.household_id
        )
    ].copy()

    test_observations = advanced[
        advanced.household_id.isin(
            test.household_id
        )
    ].copy()

    print("=" * 65)
    print("LEARNING SOURCE RELIABILITY - V4")
    print("=" * 65)

    print(
        f"\nCalibration households: "
        f"{len(calibration):,}"
    )

    print(
        f"Independent test households: "
        f"{len(test):,}"
    )

    # Learn weights without using test reference values
    reliability = learn_source_weights(
        calibration_observations,
        calibration
    )

    print("\nLEARNED SOURCE RELIABILITY")

    print(
        reliability[
            [
                "source",
                "field",
                "verified_observations",
                "mae",
                "rmse",
                "learned_weight"
            ]
        ].round(4).to_string(index=False)
    )

    resolved = resolve_learned(
        test_observations,
        reliability
    )

    # Test truth is used only at evaluation time
    results = evaluate_methods(
        resolved,
        test
    )

    print("\nALL HOUSEHOLDS - MAE")

    summary = results[
        results.subset.eq("all_households")
    ].pivot(
        index="method",
        columns="field",
        values="mae"
    )

    print(summary.round(2).to_string())

    print("\nMULTIPLE SOURCES ONLY - MAE")

    multi = results[
        results.subset.eq("multiple_sources")
    ].pivot(
        index="method",
        columns="field",
        values="mae"
    )

    print(multi.round(2).to_string())

    print("\nBEST METHODS - MULTIPLE SOURCES")

    for field in multi.columns:

        best = multi[field].idxmin()

        print(
            f"{field}: {best} "
            f"(MAE = {multi.loc[best, field]:.2f})"
        )

    output = Path("results/v4")

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    reliability.to_csv(
        output / "learned_source_weights.csv",
        index=False
    )

    results.to_csv(
        output / "learned_resolution_comparison.csv",
        index=False
    )

    print("\nResults saved to results/v4/")

    print(
        "Source reliability learning "
        "completed successfully."
    )
