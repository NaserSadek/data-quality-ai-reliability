
"""
Uncertainty Quantification Engine
Trustworthy AI Decision Support System
Version 5.0

Split conformal prediction for multi-source data
with independent training, calibration and test sets.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_generator import generate_data
from src.database import build_reference_dataset
from src.advanced_corruption import generate_advanced_data

from src.reliability import (
    learn_source_weights,
    resolve_learned
)

from src.decision_impact import (
    build_decision_dataset,
    FIELDS
)


METHOD = "learned_recency"

ALPHA = 0.10

MIN_CALIBRATION = 30


def split_population(reference, seed=2030):
    """Create three independent household partitions."""

    rng = np.random.default_rng(seed)

    ids = rng.permutation(
        reference.household_id.to_numpy()
    )

    n = len(ids)

    n_train = int(n * 0.05)

    n_calibration = int(n * 0.10)

    train_ids = ids[:n_train]

    calibration_ids = ids[
        n_train:n_train + n_calibration
    ]

    test_ids = ids[
        n_train + n_calibration:
    ]

    partitions = []

    for group in [
        train_ids,
        calibration_ids,
        test_ids
    ]:

        partitions.append(
            reference[
                reference.household_id.isin(group)
            ].copy()
        )

    return tuple(partitions)


def prepare_estimates(
    observations,
    features,
    training,
    reliability
):
    """Build estimates without accessing target truth."""

    resolved = resolve_learned(
        observations,
        reliability
    )

    estimated, _ = build_decision_dataset(
        features,
        resolved,
        training,
        METHOD
    )

    long_data = estimated.melt(

        id_vars=["household_id"],

        value_vars=FIELDS,

        var_name="field",

        value_name="estimate"
    )

    long_data = long_data.merge(

        resolved[
            [
                "household_id",
                "field",
                "valid_sources"
            ]
        ],

        on=["household_id", "field"],

        how="left",

        validate="one_to_one"
    )

    long_data["valid_sources"] = (
        long_data.valid_sources
        .fillna(0)
        .astype(int)
    )

    return long_data


def attach_reference(estimates, reference):
    """Attach verified values for calibration or evaluation."""

    truth = reference.melt(

        id_vars=["household_id"],

        value_vars=FIELDS,

        var_name="field",

        value_name="reference_value"
    )

    return estimates.merge(

        truth,

        on=["household_id", "field"],

        how="left",

        validate="one_to_one"
    )


def conformal_quantile(errors, alpha=ALPHA):
    """Calculate a finite-sample conformal quantile."""

    if not 0 < alpha < 1:
        raise ValueError("Invalid alpha.")

    errors = np.asarray(
        errors,
        dtype=float
    )

    n = len(errors)

    if not np.isfinite(errors).all():
        raise ValueError("Invalid calibration errors.")

    k = int(
        np.ceil((n + 1) * (1 - alpha))
    )

    # Conservative fallback for very small groups
    if n < MIN_CALIBRATION or k > n:
        return np.inf

    return float(
        np.partition(errors, k - 1)[k - 1]
    )


def calibrate_intervals(
    estimates,
    calibration,
    alpha=ALPHA
):
    """Learn uncertainty widths from calibration residuals."""

    data = attach_reference(
        estimates,
        calibration
    )

    data["absolute_error"] = (

        data.reference_value
        - data.estimate

    ).abs()

    widths = data.groupby(

        ["field", "valid_sources"]

    ).absolute_error.agg(

        calibration_count="count",

        q=lambda x: conformal_quantile(
            x,
            alpha
        )

    ).reset_index()

    return widths


def predict_intervals(estimates, widths):
    """Construct prediction intervals for unseen households."""

    data = estimates.merge(

        widths,

        on=["field", "valid_sources"],

        how="left",

        validate="many_to_one"
    )

    # Unknown groups receive the full permitted range
    data["q"] = data.q.fillna(np.inf)

    data["lower_bound"] = (

        data.estimate - data.q

    ).clip(20, 3500)

    data["upper_bound"] = (

        data.estimate + data.q

    ).clip(20, 3500)

    data["interval_width"] = (

        data.upper_bound
        - data.lower_bound
    )

    return data


def evaluate_intervals(intervals, reference):
    """Evaluate coverage on independent test households."""

    data = attach_reference(
        intervals,
        reference
    )

    data["covered"] = (

        data.reference_value.ge(
            data.lower_bound
        )

        & data.reference_value.le(
            data.upper_bound
        )
    )

    data["absolute_error"] = (

        data.reference_value
        - data.estimate

    ).abs()

    summary = data.groupby(

        ["field", "valid_sources"]

    ).agg(

        test_count=("household_id", "count"),

        coverage=("covered", "mean"),

        mean_width=("interval_width", "mean"),

        mae=("absolute_error", "mean")

    ).reset_index()

    summary["coverage_pct"] = (
        summary.coverage * 100
    )

    summary = summary.drop(
        columns="coverage"
    )

    overall = data.groupby("field").agg(

        test_count=("household_id", "count"),

        coverage=("covered", "mean"),

        mean_width=("interval_width", "mean"),

        mae=("absolute_error", "mean")
    )

    overall["coverage_pct"] = (
        overall.coverage * 100
    )

    overall = overall.drop(
        columns="coverage"
    )

    return overall, summary


if __name__ == "__main__":

    print("=" * 65)
    print("UNCERTAINTY QUANTIFICATION - V5")
    print("=" * 65)

    # 1. Generate synthetic population

    households, members = generate_data()

    reference = build_reference_dataset(
        households,
        members
    )

    _, observations, _ = (
        generate_advanced_data(reference)
    )

    # 2. Separate training, calibration and testing

    training, calibration, test = (
        split_population(reference)
    )

    print(f"\nTraining: {len(training):,}")
    print(f"Calibration: {len(calibration):,}")
    print(f"Testing: {len(test):,}")

    train_obs = observations[
        observations.household_id.isin(
            training.household_id
        )
    ].copy()

    calibration_obs = observations[
        observations.household_id.isin(
            calibration.household_id
        )
    ].copy()

    test_obs = observations[
        observations.household_id.isin(
            test.household_id
        )
    ].copy()

    # 3. Learn source reliability from training only

    reliability = learn_source_weights(
        train_obs,
        training
    )

    # 4. Estimate calibration values

    calibration_estimates = prepare_estimates(

        calibration_obs,

        calibration.drop(columns=FIELDS),

        training,

        reliability
    )

    # 5. Calibrate uncertainty intervals

    widths = calibrate_intervals(

        calibration_estimates,

        calibration,

        alpha=ALPHA
    )

    print("\nCALIBRATED UNCERTAINTY WIDTHS")

    print(
        widths.round(2).to_string(index=False)
    )

    # 6. Estimate unseen test values

    test_estimates = prepare_estimates(

        test_obs,

        test.drop(columns=FIELDS),

        training,

        reliability
    )

    intervals = predict_intervals(
        test_estimates,
        widths
    )

    # 7. Evaluate only after prediction

    overall, summary = evaluate_intervals(
        intervals,
        test
    )

    print(
        f"\nTarget coverage: "
        f"{100 * (1 - ALPHA):.0f}%"
    )

    print("\nOVERALL TEST COVERAGE")

    print(
        overall.round(2).to_string()
    )

    print("\nCOVERAGE BY NUMBER OF SOURCES")

    print(
        summary.round(2).to_string(index=False)
    )

    print("\nPREDICTION INTERVAL SAMPLE")

    print(
        intervals[
            [
                "household_id",
                "field",
                "valid_sources",
                "estimate",
                "lower_bound",
                "upper_bound"
            ]
        ].head(10).round(2).to_string(index=False)
    )

    # 8. Export aggregate results

    output = Path("results/v5")

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    widths.to_csv(
        output / "calibration_widths.csv",
        index=False
    )

    overall.to_csv(
        output / "uncertainty_overall.csv"
    )

    summary.to_csv(
        output / "uncertainty_by_sources.csv",
        index=False
    )

    print("\nResults saved to results/v5/")

    print(
        "Uncertainty quantification "
        "completed successfully."
    )
