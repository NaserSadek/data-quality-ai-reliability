
"""
Monte Carlo Decision Simulation
Trustworthy AI Decision Support System
Version 5.0

Uses paired empirical calibration residuals to
simulate uncertainty in household prioritisation.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_generator import generate_data
from src.database import build_reference_dataset
from src.advanced_corruption import generate_advanced_data
from src.reliability import learn_source_weights
from src.ranking import rank_data

from src.uncertainty import (
    split_population,
    prepare_estimates,
    attach_reference,
    FIELDS
)


N_SIMULATIONS = 500
MIN_POOL_SIZE = 30
RANDOM_SEED = 2031


def reshape_estimates(estimates):
    """Convert field-level estimates to household records."""

    values = estimates.pivot(
        index="household_id",
        columns="field",
        values="estimate"
    ).reindex(columns=FIELDS)

    counts = estimates.pivot(
        index="household_id",
        columns="field",
        values="valid_sources"
    ).reindex(columns=FIELDS)

    counts.columns = [
        f"{field}_sources"
        for field in FIELDS
    ]

    return values.join(counts).reset_index()


def build_residual_pools(
    calibration_estimates,
    calibration
):
    """Build paired residual pools from calibration truth."""

    data = attach_reference(
        calibration_estimates,
        calibration
    )

    data["residual"] = (
        data.reference_value
        - data.estimate
    )

    residuals = data.pivot(
        index="household_id",
        columns="field",
        values="residual"
    ).reindex(columns=FIELDS)

    counts = data.pivot(
        index="household_id",
        columns="field",
        values="valid_sources"
    ).reindex(columns=FIELDS)

    counts.columns = [
        "income_sources",
        "housing_cost_sources"
    ]

    paired = residuals.join(counts).dropna()

    if len(paired) < MIN_POOL_SIZE:
        raise ValueError(
            "Insufficient calibration residuals."
        )

    global_pool = paired[FIELDS].to_numpy(
        dtype=float
    )

    pools = {}

    for key, group in paired.groupby(
        [
            "income_sources",
            "housing_cost_sources"
        ]
    ):

        if len(group) >= MIN_POOL_SIZE:

            pools[key] = group[FIELDS].to_numpy(
                dtype=float
            )

    return pools, global_pool


def simulate_decisions(
    test_estimates,
    test_features,
    pools,
    global_pool,
    capacity,
    n_simulations=N_SIMULATIONS,
    seed=RANDOM_SEED
):
    """Simulate fixed-capacity decisions without test truth."""

    rng = np.random.default_rng(seed)

    estimates = reshape_estimates(
        test_estimates
    )

    data = test_features.merge(
        estimates,
        on="household_id",
        how="left",
        validate="one_to_one"
    ).sort_values(
        "household_id"
    ).reset_index(drop=True)

    n = len(data)

    if not 1 <= capacity <= n:
        raise ValueError("Invalid selection capacity.")

    if n_simulations < 1:
        raise ValueError("Invalid simulation count.")

    if data[FIELDS].isna().any().any():
        raise ValueError("Missing test estimates.")

    ids = data.household_id.to_numpy()

    size = data.reported_size.clip(
        lower=1
    ).to_numpy()

    income = data.income.to_numpy(
        dtype=float
    )

    housing = data.housing_cost.to_numpy(
        dtype=float
    )

    # Fixed components of the V3/V4 scoring rule

    base_score = (
        2 * size
        + 3 * data.children.to_numpy()
        + 1.5 * data.older_adults.to_numpy()
    )

    selection_counts = np.zeros(
        n,
        dtype=np.int64
    )

    score_sum = np.zeros(n)

    score_squared_sum = np.zeros(n)

    # Precompute household groups by source availability

    groups = []

    grouped = data.groupby(
        [
            "income_sources",
            "housing_cost_sources"
        ]
    )

    fallback_count = 0

    for key, indices in grouped.indices.items():

        pool = pools.get(
            key,
            global_pool
        )

        if key not in pools:
            fallback_count += len(indices)

        groups.append(
            (indices, pool)
        )

    print(
        f"Households using global residual pool: "
        f"{fallback_count:,}"
    )

    # Point-estimate ranking

    point_ranked = rank_data(data)

    point_selected_ids = set(
        point_ranked.head(capacity).household_id
    )

    point_score = (
        base_score
        - 0.045 * income / size
        + 0.015 * housing / size
    )

    point_selected = data.household_id.isin(
        point_selected_ids
    ).to_numpy()

    # Monte Carlo simulation

    for simulation in range(
        1, n_simulations + 1
    ):

        sampled_errors = np.zeros(
            (n, 2)
        )

        # Sample paired calibration errors

        for indices, pool in groups:

            sampled_indices = rng.integers(
                0,
                len(pool),
                size=len(indices)
            )

            sampled_errors[indices] = (
                pool[sampled_indices]
            )

        # Generate plausible values

        simulated_income = np.clip(
            income + sampled_errors[:, 0],
            20,
            3500
        )

        simulated_housing = np.clip(
            housing + sampled_errors[:, 1],
            20,
            3500
        )

        # Recalculate priority scores

        scores = (
            base_score
            - 0.045 * simulated_income / size
            + 0.015 * simulated_housing / size
        )

        # Rank using household ID to resolve ties

        order = np.lexsort(
            (ids, -scores)
        )

        selected = order[:capacity]

        selection_counts[selected] += 1

        score_sum += scores

        score_squared_sum += scores ** 2

        if (
            simulation % 50 == 0
            or simulation == n_simulations
        ):

            print(
                f"Simulation "
                f"{simulation}/{n_simulations}",
                flush=True
            )

    probability = (
        selection_counts / n_simulations
    )

    mean_score = (
        score_sum / n_simulations
    )

    variance = (
        score_squared_sum / n_simulations
        - mean_score ** 2
    )

    score_std = np.sqrt(
        np.maximum(variance, 0)
    )

    # Binary entropy: maximum uncertainty at p = 0.5

    safe_p = np.clip(
        probability,
        1e-12,
        1 - 1e-12
    )

    entropy = -(
        safe_p * np.log2(safe_p)
        + (1 - safe_p)
        * np.log2(1 - safe_p)
    )

    entropy[
        (probability == 0)
        | (probability == 1)
    ] = 0

    # Probability of reversing the point decision

    reversal_probability = np.where(
        point_selected,
        1 - probability,
        probability
    )

    results = pd.DataFrame({

        "household_id": ids,

        "income_estimate": income,

        "housing_estimate": housing,

        "point_score": point_score,

        "mean_simulated_score": mean_score,

        "score_std": score_std,

        "selection_count": selection_counts,

        "selection_probability": probability,

        "point_selected": point_selected,

        "decision_entropy": entropy,

        "reversal_probability":
            reversal_probability
    })

    expected_selections = (
        results.selection_probability.sum()
    )

    if not np.isclose(
        expected_selections,
        capacity
    ):
        raise ValueError(
            "Simulation capacity mismatch."
        )

    return results


def evaluate_simulations(
    results,
    reference,
    capacity,
    n_simulations=N_SIMULATIONS
):
    """Evaluate simulation outputs against hidden truth."""

    reference_ids = set(
        rank_data(reference)
        .head(capacity)
        .household_id
    )

    point_ids = set(
        results.loc[
            results.point_selected,
            "household_id"
        ]
    )

    probability_ids = set(
        results.sort_values(
            [
                "selection_probability",
                "household_id"
            ],
            ascending=[False, True]
        ).head(capacity).household_id
    )

    actual = results.household_id.isin(
        reference_ids
    ).astype(int)

    brier_score = (
        (
            results.selection_probability
            - actual
        ) ** 2
    ).mean()

    return {

        "test_households":
            len(results),

        "simulations":
            n_simulations,

        "capacity":
            capacity,

        "point_recovery_pct":
            100 * len(
                point_ids & reference_ids
            ) / capacity,

        "probability_recovery_pct":
            100 * len(
                probability_ids & reference_ids
            ) / capacity,

        "brier_score":
            brier_score,

        "stable_selection":
            int(
                results.selection_probability
                .ge(0.90).sum()
            ),

        "stable_exclusion":
            int(
                results.selection_probability
                .le(0.10).sum()
            ),

        "uncertain_decisions":
            int(
                (
                    results.selection_probability.gt(0.10)
                    & results.selection_probability.lt(0.90)
                ).sum()
            ),

        "high_uncertainty":
            int(
                results.selection_probability
                .between(0.40, 0.60).sum()
            )
    }


if __name__ == "__main__":

    print("=" * 65)
    print("MONTE CARLO DECISION SIMULATION - V5")
    print("=" * 65)

    # 1. Generate the synthetic population

    households, members = generate_data()

    reference = build_reference_dataset(
        households,
        members
    )

    _, observations, _ = (
        generate_advanced_data(reference)
    )

    # 2. Separate experimental datasets

    training, calibration, test = (
        split_population(reference)
    )

    train_obs = observations[
        observations.household_id.isin(
            training.household_id
        )
    ]

    calibration_obs = observations[
        observations.household_id.isin(
            calibration.household_id
        )
    ]

    test_obs = observations[
        observations.household_id.isin(
            test.household_id
        )
    ]

    # 3. Learn source weights from training

    reliability = learn_source_weights(
        train_obs,
        training
    )

    # 4. Estimate calibration and test data

    calibration_estimates = prepare_estimates(
        calibration_obs,
        calibration.drop(columns=FIELDS),
        training,
        reliability
    )

    test_features = test.drop(
        columns=FIELDS
    )

    test_estimates = prepare_estimates(
        test_obs,
        test_features,
        training,
        reliability
    )

    # 5. Build empirical uncertainty distributions

    pools, global_pool = build_residual_pools(
        calibration_estimates,
        calibration
    )

    capacity = int(len(test) * 0.10)

    print(f"\nTraining: {len(training):,}")
    print(f"Calibration: {len(calibration):,}")
    print(f"Testing: {len(test):,}")
    print(f"Selection capacity: {capacity:,}")
    print(f"Residual groups: {len(pools)}")
    print(f"Simulations: {N_SIMULATIONS}")

    # 6. Run simulations without test reference values

    results = simulate_decisions(
        test_estimates,
        test_features,
        pools,
        global_pool,
        capacity
    )

    # 7. Evaluate against test truth

    summary = evaluate_simulations(
        results,
        test,
        capacity
    )

    print("\nSIMULATION SUMMARY")

    for key, value in summary.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value:,}")

    print("\nTOP 10 UNCERTAIN HOUSEHOLDS")

    uncertain = results.sort_values(
        "decision_entropy",
        ascending=False
    )

    print(
        uncertain[
            [
                "household_id",
                "selection_probability",
                "decision_entropy",
                "reversal_probability"
            ]
        ].head(10).round(4).to_string(index=False)
    )

    # 8. Export results

    output = Path("results/v5")

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        output / "selection_probabilities.csv",
        index=False
    )

    pd.DataFrame([summary]).to_csv(
        output / "monte_carlo_summary.csv",
        index=False
    )

    print("\nResults saved to results/v5/")

    print(
        "Monte Carlo simulation "
        "completed successfully."
    )
