
"""
Advanced Multi-source Data Corruption
Trustworthy AI Decision Support System
Version 4.0

Simulates:
1. Temporal drift
2. Correlated source errors
3. Non-random missingness (MNAR)
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_generator import generate_data
from src.database import build_reference_dataset
from src.provenance import generate_source_data
from src.conflicts import detect_conflicts


def generate_advanced_data(
    reference,
    seed=2028,
    source_seed=2027,
    drift_strength=0.40,
    shared_error_rate=0.10,
    mnar_rate=0.25
):
    """Generate more challenging multi-source observations."""

    if drift_strength < 0:
        raise ValueError("Invalid drift strength.")

    if not 0 <= shared_error_rate <= 1:
        raise ValueError("Invalid shared error rate.")

    if not 0 <= mnar_rate <= 1:
        raise ValueError("Invalid MNAR rate.")

    rng = np.random.default_rng(seed)

    # 1. Generate baseline observations
    baseline = generate_source_data(
        reference,
        seed=source_seed
    )

    original_columns = baseline.columns.tolist()

    n = len(reference)

    # 2. Generate household-level temporal effects
    effects = pd.DataFrame({

        "household_id": np.repeat(
            reference.household_id.to_numpy(), 2
        ),

        "field": np.tile(
            ["income", "housing_cost"], n
        ),

        "annual_growth": rng.normal(
            0,
            drift_strength,
            n * 2
        )
    })

    # 3. Generate shared errors across sources
    affected = (
        rng.random(n * 2)
        < shared_error_rate
    )

    bias_direction = rng.choice(
        [-1, 1],
        size=n * 2
    )

    effects["shared_bias"] = np.where(
        affected,
        bias_direction * 0.30,
        0.0
    )

    data = baseline.merge(
        effects,
        on=["household_id", "field"],
        how="left",
        validate="many_to_one"
    )

    observed = data.reported_value.notna()

    # 4. Simulate temporal drift
    age_years = data.age_days / 365

    temporal_factor = np.exp(
        -data.annual_growth * age_years
    )

    data.loc[observed, "reported_value"] *= (
        temporal_factor[observed]
    )

    # 5. Apply correlated source errors
    data.loc[observed, "reported_value"] *= (
        1 + data.loc[observed, "shared_bias"]
    )

    # 6. Simulate systematic missing income
    income_threshold = reference.income.quantile(
        0.25
    )

    low_income_ids = set(
        reference.loc[
            reference.income <= income_threshold,
            "household_id"
        ]
    )

    candidates = (

        data.household_id.isin(low_income_ids)

        & data.field.eq("income")

        & data.source.eq("registration")

        & data.reported_value.notna()
    )

    additional_missing = (
        candidates
        & (rng.random(len(data)) < mnar_rate)
    )

    data.loc[
        additional_missing,
        "reported_value"
    ] = np.nan

    # 7. Ensure valid numerical ranges
    data["reported_value"] = (
        data.reported_value
        .clip(20, 3500)
        .round(2)
    )

    data["is_missing"] = (
        data.reported_value.isna()
    )

    # 8. Create simulation audit
    audit = {

        "total_observations": len(data),

        "household_fields_with_shared_bias":
            int(affected.sum()),

        "observations_exposed_to_shared_bias":
            int(
                (
                    observed
                    & data.shared_bias.ne(0)
                ).sum()
            ),

        "baseline_missing":
            int(baseline.is_missing.sum()),

        "additional_mnar_missing":
            int(additional_missing.sum()),

        "advanced_missing":
            int(data.is_missing.sum())
    }

    # 9. Prevent simulation information leakage
    # Hidden simulation parameters are not included
    # in the observable dataset.

    advanced = data[original_columns].copy()

    return baseline, advanced, audit


def compare_corruption(baseline, advanced):
    """Compare conflict levels before and after corruption."""

    reports = {}

    for name, data in [

        ("Baseline", baseline),

        ("Advanced", advanced)

    ]:

        conflicts = detect_conflicts(data)

        reports[name] = {

            "observations":
                len(data),

            "missing_values":
                int(data.is_missing.sum()),

            "all_missing_fields":
                int(
                    conflicts.conflict_level
                    .eq("all_missing").sum()
                ),

            "single_source_fields":
                int(
                    conflicts.conflict_level
                    .eq("single_source").sum()
                ),

            "moderate_conflicts":
                int(
                    conflicts.conflict_level
                    .eq("moderate_conflict").sum()
                ),

            "high_conflicts":
                int(
                    conflicts.conflict_level
                    .eq("high_conflict").sum()
                ),

            "fields_needing_review":
                int(conflicts.needs_review.sum())
        }

    return pd.DataFrame(reports)


if __name__ == "__main__":

    households, members = generate_data()

    reference = build_reference_dataset(
        households,
        members
    )

    baseline, advanced, audit = (
        generate_advanced_data(reference)
    )

    comparison = compare_corruption(
        baseline,
        advanced
    )

    print("=" * 60)
    print("ADVANCED DATA CORRUPTION - V4")
    print("=" * 60)

    print("\nSIMULATION AUDIT")

    for key, value in audit.items():

        print(f"{key}: {value:,}")

    print("\nBASELINE VS ADVANCED CORRUPTION")

    print(comparison.to_string())

    print("\nADVANCED OBSERVATIONS SAMPLE")

    print(
        advanced.head(10)
        .to_string(index=False)
    )

    # Export aggregate results
    output = Path("results/v4")

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    comparison.to_csv(
        output / "advanced_corruption_summary.csv"
    )

    pd.DataFrame([audit]).to_csv(
        output / "advanced_corruption_audit.csv",
        index=False
    )

    print("\nResults saved to results/v4/")

    print(
        "Advanced corruption completed successfully."
    )
