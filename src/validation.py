
"""
Data Validation and Cleaning Module
Trustworthy AI Decision Support System
"""

import numpy as np
import pandas as pd

from src.data_generator import generate_data
from src.database import build_reference_dataset
from src.corruption import corrupt_data, audit_data


def validate_data(data):
    """Detect and resolve data quality problems."""

    x = data.copy()

    # 1. Detect missing and invalid values
    x["bad_income"] = (
        x.income.isna()
        | ~x.income.between(20, 3500)
    )

    x["bad_cost"] = (
        x.housing_cost.isna()
        | ~x.housing_cost.between(20, 3500)
    )

    x["bad_size"] = (
        x.reported_size != x.actual_size
    )

    # 2. Convert invalid values to missing values
    x.loc[x.bad_income, "income"] = np.nan
    x.loc[x.bad_cost, "housing_cost"] = np.nan

    # 3. Group duplicate households
    grouped = x.groupby("household_id", sort=True)

    cleaned = grouped.agg(
        region=("region", "first"),
        employed=("employed", "first"),
        actual_size=("actual_size", "first"),
        children=("children", "first"),
        older_adults=("older_adults", "first"),
        income=("income", "median"),
        housing_cost=("housing_cost", "median"),
        bad_income=("bad_income", "max"),
        bad_cost=("bad_cost", "max"),
        bad_size=("bad_size", "max")
    ).reset_index()

    # 4. Reconcile household sizes
    cleaned["reported_size"] = cleaned.actual_size

    # 5. Detect conflicting information
    cleaned["conflict"] = (
        (grouped.income.nunique().to_numpy() > 1)
        |
        (grouped.housing_cost.nunique().to_numpy() > 1)
    )

    # 6. Preserve quality information
    cleaned["review_flag"] = cleaned[
        [
            "bad_income",
            "bad_cost",
            "bad_size",
            "conflict"
        ]
    ].any(axis=1)

    return cleaned


def median_imputation(data):
    """Estimate missing values using group medians."""

    x = data.copy()

    for column in ["income", "housing_cost"]:

        group_median = x.groupby(
            ["region", "actual_size"]
        )[column].transform("median")

        x[column] = (
            x[column]
            .fillna(group_median)
            .fillna(x[column].median())
        )

    return x


def check_data(data, expected_households):
    """Check structural and numerical validity."""

    if len(data) != expected_households:
        raise ValueError("Household count mismatch.")

    if not data.household_id.is_unique:
        raise ValueError("Duplicate households detected.")

    if not data.income.between(20, 3500).all():
        raise ValueError("Invalid or missing income.")

    if not data.housing_cost.between(20, 3500).all():
        raise ValueError("Invalid or missing housing cost.")

    if not (
        data.reported_size == data.actual_size
    ).all():
        raise ValueError("Household size mismatch.")

    return True


if __name__ == "__main__":

    households, members = generate_data()

    reference = build_reference_dataset(
        households, members
    )

    raw = corrupt_data(reference)

    validated = validate_data(raw)

    cleaned = median_imputation(validated)

    check_data(cleaned, len(reference))

    report = pd.DataFrame(
        [
            audit_data(raw),
            audit_data(validated),
            audit_data(cleaned)
        ],
        index=[
            "Raw",
            "Validated",
            "Median Cleaned"
        ]
    )

    print("=" * 60)
    print("DATA VALIDATION AND CLEANING")
    print("=" * 60)

    print(report.T.to_string())

    print(
        f"\nHouseholds flagged for potential review: "
        f"{validated.review_flag.sum():,}"
    )

    print(
        f"Conflicting households: "
        f"{validated.conflict.sum():,}"
    )

    print("\nAll data validation checks: PASSED")
    print("Data cleaning completed successfully.")
