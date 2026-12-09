
"""
Multi-source Data Provenance Module
Trustworthy AI Decision Support System
Version 4.0

Generates synthetic observations from multiple sources
while preserving field-level data provenance.
"""

import numpy as np
import pandas as pd

from src.data_generator import generate_data
from src.database import build_reference_dataset


# Synthetic source configurations
SOURCE_CONFIG = {

    "registration": {
        "coverage": 1.00,
        "missing_rate": 0.15,
        "noise": 0.20,
        "max_age_days": 180
    },

    "field_survey": {
        "coverage": 0.60,
        "missing_rate": 0.05,
        "noise": 0.08,
        "max_age_days": 60
    },

    "partner_database": {
        "coverage": 0.40,
        "missing_rate": 0.10,
        "noise": 0.12,
        "max_age_days": 120
    }
}


TRACKED_FIELDS = [
    "income",
    "housing_cost"
]


def generate_source_data(
    reference,
    seed=2027,
    as_of="2026-01-01"
):
    """Generate multi-source field-level observations."""

    rng = np.random.default_rng(seed)

    as_of = pd.Timestamp(as_of)

    observations = []

    n = len(reference)

    for source, config in SOURCE_CONFIG.items():

        # 1. Select households covered by this source
        sample_size = int(n * config["coverage"])

        indices = rng.choice(
            n,
            size=sample_size,
            replace=False
        )

        sample = reference.iloc[indices].copy()

        # 2. Generate observation timestamps
        age_days = rng.integers(
            0,
            config["max_age_days"] + 1,
            sample_size
        )

        recorded_at = (
            as_of
            - pd.to_timedelta(age_days, unit="D")
        )

        # 3. Generate each field independently
        for field in TRACKED_FIELDS:

            true_values = sample[field].to_numpy(
                dtype=float
            )

            # Simulate measurement errors
            noise = rng.normal(
                0,
                config["noise"],
                sample_size
            )

            reported_values = (
                true_values * (1 + noise)
            )

            reported_values = np.clip(
                reported_values,
                20,
                3500
            ).round(2)

            # Simulate missing observations
            missing = (
                rng.random(sample_size)
                < config["missing_rate"]
            )

            reported_values[missing] = np.nan

            # 4. Preserve field-level provenance
            records = pd.DataFrame({

                "household_id":
                    sample.household_id.to_numpy(),

                "field":
                    field,

                "reported_value":
                    reported_values,

                "source":
                    source,

                "recorded_at":
                    recorded_at,

                "age_days":
                    age_days,

                "is_missing":
                    missing

            })

            observations.append(records)

    # 5. Combine all source observations
    provenance = pd.concat(
        observations,
        ignore_index=True
    )

    provenance.insert(
        0,
        "observation_id",
        np.arange(1, len(provenance) + 1)
    )

    return provenance


def audit_sources(provenance):
    """Summarise data quality across sources."""

    report = provenance.groupby("source").agg(

        households=(
            "household_id",
            "nunique"
        ),

        observations=(
            "observation_id",
            "count"
        ),

        missing_values=(
            "is_missing",
            "sum"
        ),

        mean_age_days=(
            "age_days",
            "mean"
        ),

        max_age_days=(
            "age_days",
            "max"
        )
    )

    report["missing_pct"] = (
        100
        * report.missing_values
        / report.observations
    )

    return report


if __name__ == "__main__":

    households, members = generate_data()

    reference = build_reference_dataset(
        households,
        members
    )

    provenance = generate_source_data(
        reference
    )

    report = audit_sources(provenance)

    print("=" * 60)
    print("MULTI-SOURCE DATA PROVENANCE - V4")
    print("=" * 60)

    print(
        f"\nUnique households: "
        f"{provenance.household_id.nunique():,}"
    )

    print(
        f"Data sources: "
        f"{provenance.source.nunique()}"
    )

    print(
        f"Total observations: "
        f"{len(provenance):,}"
    )

    print("\nSOURCE QUALITY AUDIT")
    print(report.round(2).to_string())

    print("\nPROVENANCE SAMPLE")

    print(
        provenance.head(10).to_string(
            index=False
        )
    )

    print("\nData provenance generation completed successfully.")
