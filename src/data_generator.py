
"""
Synthetic Data Generator
Trustworthy AI Decision Support System

Generates fictional households and individual records
for data quality and decision reliability experiments.
"""

import numpy as np
import pandas as pd


def generate_data(
    n_households: int = 100_000,
    seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:

    if n_households < 1:
        raise ValueError("Number of households must be positive.")

    rng = np.random.default_rng(seed)

    # 1. Generate household identifiers and sizes
    ids = np.arange(1, n_households + 1)
    sizes = rng.integers(1, 10, n_households)
    regions = rng.integers(0, 5, n_households)

    # 2. Generate individual household members
    member_ids = np.repeat(ids, sizes)

    members = pd.DataFrame({
        "member_id": np.arange(1, len(member_ids) + 1),
        "household_id": member_ids,
        "age_band": rng.choice(
            ["child", "adult", "older"],
            len(member_ids),
            p=[0.36, 0.54, 0.10]
        )
    })

    # 3. Generate employment and income
    employed = rng.binomial(1, 0.63, n_households)

    regional_effect = np.array(
        [0, 130, -100, 60, 200]
    )[regions]

    income = np.clip(
        180
        + 65 * sizes
        + 350 * employed
        + regional_effect
        + rng.normal(0, 180, n_households),
        20,
        3500
    ).round(2)

    # 4. Generate housing costs
    housing_cost = np.clip(
        100
        + 0.34 * income
        + 23 * sizes
        + rng.normal(0, 85, n_households),
        20,
        3500
    ).round(2)

    # 5. Create household table
    households = pd.DataFrame({
        "household_id": ids,
        "region": regions,
        "reported_size": sizes,
        "employed": employed,
        "income": income,
        "housing_cost": housing_cost
    })

    return households, members


# Run a standalone demonstration
if __name__ == "__main__":

    households, members = generate_data()

    print("=" * 50)
    print("SYNTHETIC DATA GENERATOR")
    print("=" * 50)

    print(f"Total households: {len(households):,}")
    print(f"Total individuals: {len(members):,}")

    print("\nHouseholds sample:")
    print(households.head())

    print("\nIndividuals sample:")
    print(members.head())

    print("\nData generation completed successfully.")
