
"""
Database and SQL Integration Module
Trustworthy AI Decision Support System
"""

import sqlite3
import pandas as pd

from src.data_generator import generate_data


def validate_relationships(households, members):
    """Validate relational integrity."""

    if not households["household_id"].is_unique:
        raise ValueError("Duplicate household IDs detected.")

    if not members["member_id"].is_unique:
        raise ValueError("Duplicate member IDs detected.")

    if not members["household_id"].isin(
        households["household_id"]
    ).all():
        raise ValueError("Orphan member records detected.")

    return True


def aggregate_members(members):
    """Aggregate individual records using SQL."""

    with sqlite3.connect(":memory:") as conn:

        members.to_sql(
            "members",
            conn,
            index=False,
            if_exists="replace"
        )

        query = """
        SELECT
            household_id,
            COUNT(*) AS actual_size,

            SUM(
                CASE WHEN age_band = 'child'
                THEN 1 ELSE 0 END
            ) AS children,

            SUM(
                CASE WHEN age_band = 'older'
                THEN 1 ELSE 0 END
            ) AS older_adults

        FROM members
        GROUP BY household_id
        """

        features = pd.read_sql_query(query, conn)

    return features


def build_reference_dataset(households, members):
    """Integrate household and individual data."""

    validate_relationships(households, members)

    features = aggregate_members(members)

    reference = households.merge(
        features,
        on="household_id",
        how="inner",
        validate="one_to_one"
    )

    if len(reference) != len(households):
        raise ValueError("Households lost during integration.")

    if reference["actual_size"].sum() != len(members):
        raise ValueError("Member count mismatch.")

    if not (
        reference["reported_size"]
        == reference["actual_size"]
    ).all():
        raise ValueError("Household size mismatch.")

    return reference


if __name__ == "__main__":

    households, members = generate_data()

    reference = build_reference_dataset(
        households, members
    )

    print("=" * 50)
    print("DATABASE AND SQL INTEGRATION")
    print("=" * 50)

    print("Primary key validation: PASSED")
    print("Foreign key validation: PASSED")
    print("SQL aggregation: PASSED")
    print("Data integration: PASSED")

    print(f"\nIntegrated households: {len(reference):,}")
    print(f"Total individuals: {reference['actual_size'].sum():,}")

    print("\nIntegrated dataset sample:")
    print(reference.head().to_string(index=False))

    print("\nDatabase integration completed successfully.")
