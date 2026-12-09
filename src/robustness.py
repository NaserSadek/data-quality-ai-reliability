
"""
Advanced Robustness Testing
Trustworthy AI Decision Support System
Version 4.0

Evaluates seven conflict resolution strategies
across multiple populations and corruption scenarios.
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

from src.decision_impact import (
    build_decision_dataset,
    METHODS,
    FIELDS
)

from src.evaluation import evaluate_ranking


# Scenario configurations
SCENARIOS = {

    "Baseline": {
        "drift_strength": 0.0,
        "shared_error_rate": 0.0,
        "mnar_rate": 0.0
    },

    "Moderate": {
        "drift_strength": 0.40,
        "shared_error_rate": 0.10,
        "mnar_rate": 0.25
    },

    "High Drift": {
        "drift_strength": 0.80,
        "shared_error_rate": 0.10,
        "mnar_rate": 0.25
    },

    "Shared Errors": {
        "drift_strength": 0.40,
        "shared_error_rate": 0.30,
        "mnar_rate": 0.25
    },

    "Severe": {
        "drift_strength": 0.80,
        "shared_error_rate": 0.30,
        "mnar_rate": 0.50
    }
}


POPULATION_SEEDS = [42, 101, 202]


def run_robustness_tests(
    n_households=100_000
):
    """Evaluate robustness across populations."""

    results = []

    total = (
        len(POPULATION_SEEDS)
        * len(SCENARIOS)
    )

    completed = 0

    for population_seed in POPULATION_SEEDS:

        # 1. Generate a new population
        households, members = generate_data(

            n_households=n_households,

            seed=population_seed
        )

        reference = build_reference_dataset(
            households,
            members
        )

        # 2. Keep the split fixed across scenarios
        calibration, test = split_households(

            reference,

            calibration_rate=0.05,

            seed=2029 + population_seed
        )

        calibration_ids = set(
            calibration.household_id
        )

        test_ids = set(
            test.household_id
        )

        assert calibration_ids.isdisjoint(
            test_ids
        )

        features = test.drop(
            columns=FIELDS
        ).copy()

        capacity = int(len(test) * 0.10)

        for scenario, config in SCENARIOS.items():

            completed += 1

            print(
                f"[{completed}/{total}] "
                f"{scenario} | "
                f"Population seed: {population_seed}",
                flush=True
            )

            # 3. Generate corrupted observations
            _, observations, audit = (
                generate_advanced_data(

                    reference,

                    seed=2028 + population_seed,

                    source_seed=2027 + population_seed,

                    **config
                )
            )

            # 4. Separate observations
            calibration_observations = observations[
                observations.household_id.isin(
                    calibration_ids
                )
            ].copy()

            test_observations = observations[
                observations.household_id.isin(
                    test_ids
                )
            ].copy()

            # 5. Learn source reliability
            reliability = learn_source_weights(

                calibration_observations,

                calibration
            )

            # 6. Resolve test observations
            resolved = resolve_learned(

                test_observations,

                reliability
            )

            # 7. Compare all strategies
            for method in METHODS:

                decision_data, missing = (
                    build_decision_dataset(

                        features,

                        resolved,

                        calibration,

                        method
                    )
                )

                metrics = evaluate_ranking(

                    decision_data,

                    test,

                    capacity
                )

                estimated = decision_data.set_index(
                    "household_id"
                )

                truth = test.set_index(
                    "household_id"
                ).reindex(
                    estimated.index
                )

                results.append({

                    "scenario": scenario,

                    "population_seed":
                        population_seed,

                    "method": method,

                    "test_households":
                        len(test),

                    "capacity": capacity,

                    **config,

                    "income_mae":
                        mean_absolute_error(
                            truth.income,
                            estimated.income
                        ),

                    "housing_mae":
                        mean_absolute_error(
                            truth.housing_cost,
                            estimated.housing_cost
                        ),

                    "income_fallback":
                        missing["income"],

                    "housing_fallback":
                        missing["housing_cost"],

                    **metrics
                })

    return pd.DataFrame(results)


def summarise_robustness(results):
    """Summarise performance across populations."""

    summary = results.groupby(
        ["scenario", "method"]
    ).agg(

        mean_recovery=(
            "recovery_pct", "mean"
        ),

        std_recovery=(
            "recovery_pct", "std"
        ),

        worst_recovery=(
            "recovery_pct", "min"
        ),

        mean_income_mae=(
            "income_mae", "mean"
        ),

        mean_housing_mae=(
            "housing_mae", "mean"
        ),

        mean_false_negatives=(
            "false_negatives", "mean"
        ),

        mean_rank_mae=(
            "rank_mae", "mean"
        )

    ).reset_index()

    return summary


def compare_learned_weights(results):
    """Compare learned and fixed weights on paired runs."""

    paired = results.pivot(

        index=[
            "scenario",
            "population_seed"
        ],

        columns="method",

        values="recovery_pct"
    )

    paired["learned_gain_pp"] = (

        paired.learned_recency

        - paired.source_recency
    )

    return paired.reset_index()


def export_results(results, summary, paired):

    output = Path("results/v4")

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(

        output / "robustness_tests.csv",

        index=False
    )

    summary.to_csv(

        output / "robustness_summary.csv",

        index=False
    )

    paired.to_csv(

        output / "paired_weight_comparison.csv",

        index=False
    )

    means = summary.pivot(

        index="scenario",

        columns="method",

        values="mean_recovery"

    ).reindex(
        list(SCENARIOS)
    )

    errors = summary.pivot(

        index="scenario",

        columns="method",

        values="std_recovery"

    ).reindex(
        means.index
    )

    methods = [
        "mean",
        "median",
        "source_recency",
        "learned_recency"
    ]

    ax = means[methods].plot.bar(

        yerr=errors[methods],

        figsize=(12, 7),

        rot=15,

        capsize=3
    )

    ax.set_title(
        "Decision Reliability Under Advanced Corruption"
    )

    ax.set_ylabel(
        "Mean Reference Recovery (%)"
    )

    ax.set_xlabel("Corruption Scenario")

    ax.set_ylim(0, 110)

    plt.tight_layout()

    plt.savefig(

        output / "robustness_comparison.png",

        dpi=200
    )

    plt.close()


if __name__ == "__main__":

    print("=" * 65)
    print("ADVANCED ROBUSTNESS TESTING - V4")
    print("=" * 65)

    results = run_robustness_tests()

    summary = summarise_robustness(
        results
    )

    paired = compare_learned_weights(
        results
    )

    print("\nMEAN DECISION RECOVERY (%)")

    recovery_table = summary.pivot(

        index="scenario",

        columns="method",

        values="mean_recovery"
    )

    print(
        recovery_table.round(3).to_string()
    )

    print("\nBEST METHOD PER SCENARIO")

    for scenario in SCENARIOS:

        data = summary[
            summary.scenario.eq(scenario)
        ]

        best = data.loc[
            data.mean_recovery.idxmax()
        ]

        print(
            f"{scenario}: "
            f"{best['method']} | "
            f"{best.mean_recovery:.3f}%"
        )

    print("\nLEARNED VS FIXED WEIGHTS")

    gain_summary = paired.groupby(
        "scenario"
    ).learned_gain_pp.agg(
        ["mean", "min", "max"]
    )

    print(
        gain_summary.round(4).to_string()
    )

    wins = int(
        (paired.learned_gain_pp > 0).sum()
    )

    ties = int(
        (paired.learned_gain_pp == 0).sum()
    )

    losses = len(paired) - wins - ties

    print(f"\nLearned weights wins: {wins}")
    print(f"Ties: {ties}")
    print(f"Losses: {losses}")

    print(
        f"\nTotal evaluations: {len(results)}"
    )

    export_results(
        results,
        summary,
        paired
    )

    print("\nResults saved to results/v4/")

    print(
        "Advanced robustness testing "
        "completed successfully."
    )
