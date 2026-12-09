
"""
Multi-source Decision Impact Evaluation
Trustworthy AI Decision Support System
Version 4.0

Evaluates how different conflict resolution strategies
affect fixed-capacity household selection.
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error

from src.data_generator import generate_data
from src.database import build_reference_dataset
from src.advanced_corruption import generate_advanced_data

from src.reliability import (
    split_households,
    learn_source_weights,
    resolve_learned
)

from src.evaluation import evaluate_ranking


METHODS = [
    "latest",
    "mean",
    "median",
    "source_weighted",
    "source_recency",
    "learned_source",
    "learned_recency"
]


FIELDS = [
    "income",
    "housing_cost"
]


def build_decision_dataset(
    features,
    resolved,
    calibration,
    method
):
    """Construct decision data without using test truth."""

    if method not in METHODS:
        raise ValueError("Unknown resolution method.")

    # 1. Convert field-level estimates into household records
    estimates = resolved.pivot(
        index="household_id",
        columns="field",
        values=method
    )

    estimates = estimates.reindex(
        columns=FIELDS
    ).reset_index()

    # 2. Merge estimates with available household features
    data = features.merge(
        estimates,
        on="household_id",
        how="left",
        validate="one_to_one"
    )

    missing_counts = {}

    # 3. Handle fields with no available source values
    # All methods use the same calibration-based fallback
    for field in FIELDS:

        missing = data[field].isna()

        missing_counts[field] = int(
            missing.sum()
        )

        data[f"{field}_imputed"] = missing

        group_medians = calibration.groupby(
            ["region", "actual_size"]
        )[field].median()

        keys = pd.MultiIndex.from_frame(
            data[["region", "actual_size"]]
        )

        fallback = group_medians.reindex(
            keys
        ).to_numpy()

        fallback = pd.Series(
            fallback,
            index=data.index
        )

        data[field] = (
            data[field]
            .fillna(fallback)
            .fillna(calibration[field].median())
            .clip(20, 3500)
        )

    # 4. Validate final dataset
    if len(data) != len(features):
        raise ValueError("Household count mismatch.")

    if not data.household_id.is_unique:
        raise ValueError("Duplicate households detected.")

    if data[FIELDS].isna().any().any():
        raise ValueError("Unresolved missing values.")

    return data, missing_counts


def run_decision_evaluation():

    # 1. Generate synthetic reference population
    households, members = generate_data()

    reference = build_reference_dataset(
        households,
        members
    )

    # 2. Generate advanced multi-source observations
    baseline, advanced, audit = (
        generate_advanced_data(reference)
    )

    # 3. Separate calibration and test households
    calibration, test = split_households(
        reference
    )

    assert not set(
        calibration.household_id
    ).intersection(
        test.household_id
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

    # 4. Learn weights using calibration truth only
    reliability = learn_source_weights(
        calibration_observations,
        calibration
    )

    resolved = resolve_learned(
        test_observations,
        reliability
    )

    # 5. Remove hidden test target values
    features = test.drop(
        columns=FIELDS
    ).copy()

    capacity = int(len(test) * 0.10)

    results = []

    print(
        f"\nCalibration households: "
        f"{len(calibration):,}"
    )

    print(
        f"Test households: {len(test):,}"
    )

    print(
        f"Selection capacity: {capacity:,}"
    )

    # 6. Compare all seven strategies
    for method in METHODS:

        print(
            f"\nEvaluating: {method}",
            flush=True
        )

        decision_data, missing_counts = (
            build_decision_dataset(
                features,
                resolved,
                calibration,
                method
            )
        )

        # Test reference values are accessed
        # only after estimates have been generated.

        metrics = evaluate_ranking(
            decision_data,
            test,
            capacity
        )

        truth = test.set_index("household_id")

        estimated = decision_data.set_index(
            "household_id"
        )

        aligned_truth = truth.reindex(
            estimated.index
        )

        income_mae = mean_absolute_error(
            aligned_truth.income,
            estimated.income
        )

        housing_mae = mean_absolute_error(
            aligned_truth.housing_cost,
            estimated.housing_cost
        )

        results.append({

            "method": method,

            "test_households": len(test),

            "capacity": capacity,

            "income_mae": income_mae,

            "housing_mae": housing_mae,

            "income_fallback_count":
                missing_counts["income"],

            "housing_fallback_count":
                missing_counts["housing_cost"],

            **metrics
        })

    return pd.DataFrame(results)


def export_results(results):
    """Save decision evaluation tables and figures."""

    output = Path("results/v4")

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        output / "decision_impact.csv",
        index=False
    )

    ordered = results.sort_values(
        "recovery_pct"
    )

    ax = ordered.plot.barh(

        x="method",

        y="recovery_pct",

        figsize=(11, 6),

        legend=False,

        color="#369b80"
    )

    ax.set_title(
        "Decision Reliability by Resolution Strategy"
    )

    ax.set_xlabel(
        "Reference Recovery (%)"
    )

    ax.set_ylabel("")

    ax.set_xlim(0, 110)

    ax.bar_label(
        ax.containers[0],
        fmt="%.2f%%",
        padding=3
    )

    plt.tight_layout()

    plt.savefig(
        output / "decision_impact.png",
        dpi=200
    )

    plt.close()


if __name__ == "__main__":

    print("=" * 65)
    print("MULTI-SOURCE DECISION IMPACT - V4")
    print("=" * 65)

    results = run_decision_evaluation()

    print("\nVALUE ESTIMATION PERFORMANCE")

    print(
        results[
            [
                "method",
                "income_mae",
                "housing_mae"
            ]
        ].round(2).to_string(index=False)
    )

    print("\nDECISION RELIABILITY")

    print(
        results[
            [
                "method",
                "recovery_pct",
                "correct_selections",
                "false_negatives",
                "false_positives"
            ]
        ].round(2).to_string(index=False)
    )

    print("\nRANKING STABILITY")

    print(
        results[
            [
                "method",
                "rank_mae",
                "rank_correlation"
            ]
        ].round(4).to_string(index=False)
    )

    print("\nMISSING DATA FALLBACK")

    print(
        results[
            [
                "method",
                "income_fallback_count",
                "housing_fallback_count"
            ]
        ].to_string(index=False)
    )

    best_recovery = results.loc[
        results.recovery_pct.idxmax()
    ]

    best_income = results.loc[
        results.income_mae.idxmin()
    ]

    print("\nBEST STRATEGIES")

    print(
        f"Best income estimation: "
        f"{best_income['method']}"
    )

    print(
        f"Best decision recovery: "
        f"{best_recovery['method']}"
    )

    print(
        f"Best recovery: "
        f"{best_recovery['recovery_pct']:.2f}%"
    )

    export_results(results)

    print("\nResults saved to results/v4/")

    print(
        "Decision impact evaluation "
        "completed successfully."
    )
