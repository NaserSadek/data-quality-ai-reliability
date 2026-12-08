
"""
Data Corruption and Quality Audit Module
Trustworthy AI Decision Support System
"""

import numpy as np
import pandas as pd

from src.data_generator import generate_data
from src.database import build_reference_dataset


def corrupt_data(
    base,
    missing=0.15,
    duplicates=0.05,
    biased=False,
    seed=101
):
    """Simulate realistic data quality problems."""

    if not 0 <= missing <= 1:
        raise ValueError("Invalid missing data rate.")

    if not 0 <= duplicates <= 1:
        raise ValueError("Invalid duplication rate.")

    rng = np.random.default_rng(seed)
    raw = base.copy()
    n = len(raw)

    # 1. Missingness distribution
    weights = None

    if biased:
        weights = np.exp(
            -base.income.to_numpy() / 300
        )
        weights = weights / weights.sum()

    # 2. Missing income
    indices = rng.choice(
        n,
        int(missing * n),
        replace=False,
        p=weights
    )

    raw.loc[indices, "income"] = np.nan

    # 3. Missing housing costs
    indices = rng.choice(
        n,
        int(0.5 * missing * n),
        replace=False
    )

    raw.loc[indices, "housing_cost"] = np.nan

    # 4. Invalid income values
    indices = rng.choice(
        n, int(0.02 * n), replace=False
    )

    raw.loc[indices, "income"] = -999

    # 5. Invalid housing costs
    indices = rng.choice(
        n, int(0.01 * n), replace=False
    )

    raw.loc[indices, "housing_cost"] = 99999

    # 6. Incorrect household sizes
    indices = rng.choice(
        n, int(0.02 * n), replace=False
    )

    raw.loc[indices, "reported_size"] += 3

    # 7. Duplicate households
    duplicate_rows = raw.iloc[
        rng.choice(
            n,
            int(duplicates * n),
            replace=False
        )
    ].copy()

    # 8. Conflicting information
    conflict = rng.random(len(duplicate_rows)) < 0.30

    duplicate_rows.loc[
        conflict, "income"
    ] *= 1.8

    # 9. Combine and shuffle records
    corrupted = pd.concat(
        [raw, duplicate_rows],
        ignore_index=True
    )

    return corrupted.sample(
        frac=1,
        random_state=seed
    ).reset_index(drop=True)


def audit_data(data):
    """Measure detectable data quality problems."""

    return {
        "rows": len(data),

        "duplicate_rows":
            data.duplicated("household_id").sum(),

        "missing_income":
            data.income.isna().sum(),

        "missing_cost":
            data.housing_cost.isna().sum(),

        "invalid_income": (
            data.income.notna()
            & ~data.income.between(20, 3500)
        ).sum(),

        "invalid_cost": (
            data.housing_cost.notna()
            & ~data.housing_cost.between(20, 3500)
        ).sum(),

        "size_mismatch": (
            data.reported_size != data.actual_size
        ).sum()
    }


if __name__ == "__main__":

    households, members = generate_data()

    reference = build_reference_dataset(
        households, members
    )

    raw = corrupt_data(reference)

    report = pd.DataFrame(
        [
            audit_data(reference),
            audit_data(raw)
        ],
        index=["Reference", "Corrupted"]
    )

    print("=" * 50)
    print("DATA QUALITY AUDIT")
    print("=" * 50)

    print(report.T.to_string())

    print("\nData corruption completed successfully.")
