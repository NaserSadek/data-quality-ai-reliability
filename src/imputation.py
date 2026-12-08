
"""
Machine Learning Imputation Module
Trustworthy AI Decision Support System
"""

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from src.data_generator import generate_data
from src.database import build_reference_dataset
from src.corruption import corrupt_data
from src.validation import (
    validate_data,
    median_imputation,
    check_data
)


FEATURES = [
    "region",
    "employed",
    "actual_size",
    "children",
    "older_adults",
    "housing_cost"
]


def prepare_features(data):
    """Prepare input features for machine learning."""

    features = data[FEATURES].copy()

    features["region"] = pd.Categorical(
        features.region,
        categories=range(5)
    )

    return pd.get_dummies(
        features,
        columns=["region"],
        dtype=float
    )


def create_model():
    """Create the machine learning model."""

    return HistGradientBoostingRegressor(
        max_iter=60,
        max_leaf_nodes=15,
        random_state=42
    )


def ml_imputation(data, holdout=False):
    """Estimate missing income using machine learning."""

    # 1. Select reliable observed records
    eligible = data[
        data.income.notna()
        & ~data.conflict
        & ~data.bad_income
    ]

    if len(eligible) < 10:
        raise ValueError(
            "Insufficient reliable training records."
        )

    # 2. Evaluate using a holdout dataset
    if holdout:

        train, test = train_test_split(
            eligible,
            test_size=0.2,
            random_state=42
        )

        model = create_model()

        model.fit(
            prepare_features(train),
            train.income
        )

        predictions = model.predict(
            prepare_features(test)
        )

        group_median = train.groupby(
            ["region", "actual_size"]
        ).income.median()

        keys = pd.MultiIndex.from_frame(
            test[["region", "actual_size"]]
        )

        median_predictions = pd.Series(
            group_median.reindex(keys).to_numpy()
        ).fillna(train.income.median())

        print("\nHOLDOUT EVALUATION")

        print(
            f"Training records: {len(train):,}"
        )

        print(
            f"Testing records: {len(test):,}"
        )

        print(
            f"Median MAE: "
            f"{mean_absolute_error(test.income, median_predictions):.2f}"
        )

        print(
            f"ML MAE: "
            f"{mean_absolute_error(test.income, predictions):.2f}"
        )

    # 3. Train final model
    model = create_model()

    model.fit(
        prepare_features(eligible),
        eligible.income
    )

    # 4. Apply statistical baseline
    output = median_imputation(data)

    missing = data.income.isna()

    # 5. Predict missing income
    if missing.any():

        predictions = model.predict(
            prepare_features(data.loc[missing])
        )

        output.loc[missing, "income"] = np.clip(
            predictions,
            20,
            3500
        )

    return output


if __name__ == "__main__":

    households, members = generate_data()

    reference = build_reference_dataset(
        households, members
    )

    raw = corrupt_data(reference)

    validated = validate_data(raw)

    median_data = median_imputation(validated)

    print("=" * 60)
    print("MACHINE LEARNING IMPUTATION")
    print("=" * 60)

    ml_data = ml_imputation(
        validated,
        holdout=True
    )

    check_data(ml_data, len(reference))

    # Evaluate artificially missing income
    missing_ids = validated.loc[
        validated.income.isna(),
        "household_id"
    ]

    truth = reference.set_index(
        "household_id"
    ).income.reindex(missing_ids)

    median_predictions = median_data.set_index(
        "household_id"
    ).income.reindex(missing_ids)

    ml_predictions = ml_data.set_index(
        "household_id"
    ).income.reindex(missing_ids)

    median_mae = mean_absolute_error(
        truth,
        median_predictions
    )

    ml_mae = mean_absolute_error(
        truth,
        ml_predictions
    )

    improvement = (
        (median_mae - ml_mae) / median_mae * 100
        if median_mae > 0 else 0.0
    )

    print("\nMISSING INCOME EVALUATION")

    print(f"Estimated records: {len(missing_ids):,}")
    print(f"Median MAE: {median_mae:.2f}")
    print(f"Machine Learning MAE: {ml_mae:.2f}")
    print(f"Error reduction: {improvement:.2f}%")

    print("\nAll validation checks: PASSED")
    print("Machine learning imputation completed successfully.")
