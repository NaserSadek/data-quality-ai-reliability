
"""
Uncertainty Robustness Testing
Trustworthy AI Decision Support System
Version 5.0

Evaluates prediction intervals, Monte Carlo probabilities
and review strategies across multiple populations and
data corruption scenarios.
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from src.data_generator import generate_data
from src.database import build_reference_dataset
from src.advanced_corruption import generate_advanced_data
from src.reliability import learn_source_weights

from src.uncertainty import (
    split_population,
    prepare_estimates,
    calibrate_intervals,
    predict_intervals,
    evaluate_intervals,
    FIELDS
)

from src.monte_carlo import (
    build_residual_pools,
    simulate_decisions,
    evaluate_simulations
)

from src.decision_risk import (
    attach_decision_truth,
    evaluate_calibration,
    analyse_risk_groups,
    evaluate_review_budgets
)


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

    "Severe": {
        "drift_strength": 0.80,
        "shared_error_rate": 0.30,
        "mnar_rate": 0.50
    }
}


POPULATION_SEEDS = [42, 101, 202]

N_SIMULATIONS = 500

REVIEW_BUDGETS = [100, 500, 1000, 2000]


def run_robustness(
    n_households=100_000,
    n_simulations=N_SIMULATIONS
):
    """Evaluate uncertainty under multiple conditions."""

    run_results = []

    review_results = []

    total = (
        len(POPULATION_SEEDS)
        * len(SCENARIOS)
    )

    completed = 0

    for population_seed in POPULATION_SEEDS:

        # 1. Generate a new synthetic population

        households, members = generate_data(
            n_households=n_households,
            seed=population_seed
        )

        reference = build_reference_dataset(
            households,
            members
        )

        # 2. Create independent experimental partitions

        training, calibration, test = split_population(
            reference,
            seed=2030 + population_seed
        )

        test_features = test.drop(
            columns=FIELDS
        )

        capacity = int(len(test) * 0.10)

        for scenario, config in SCENARIOS.items():

            completed += 1

            print("\n" + "=" * 60)

            print(
                f"[{completed}/{total}] "
                f"{scenario} | Seed: {population_seed}",
                flush=True
            )

            # 3. Generate corrupted observations

            _, observations, _ = generate_advanced_data(
                reference,
                seed=2028 + population_seed,
                source_seed=2027 + population_seed,
                **config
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

            # 4. Learn source reliability

            reliability = learn_source_weights(
                train_obs,
                training
            )

            # 5. Generate independent estimates

            calibration_estimates = prepare_estimates(
                calibration_obs,
                calibration.drop(columns=FIELDS),
                training,
                reliability
            )

            test_estimates = prepare_estimates(
                test_obs,
                test_features,
                training,
                reliability
            )

            # 6. Calibrate prediction intervals

            widths = calibrate_intervals(
                calibration_estimates,
                calibration
            )

            intervals = predict_intervals(
                test_estimates,
                widths
            )

            interval_metrics, _ = evaluate_intervals(
                intervals,
                test
            )

            # 7. Build residual distributions

            pools, global_pool = build_residual_pools(
                calibration_estimates,
                calibration
            )

            # 8. Run Monte Carlo simulation

            simulation = simulate_decisions(
                test_estimates,
                test_features,
                pools,
                global_pool,
                capacity,
                n_simulations=n_simulations,
                seed=2031 + population_seed
            )

            # 9. Evaluate decision recovery

            metrics = evaluate_simulations(
                simulation,
                test,
                capacity
            )

            metrics["simulations"] = n_simulations

            # 10. Evaluate calibration and decision risk

            evaluated = attach_decision_truth(
                simulation,
                test,
                capacity
            )

            _, calibration_metrics = evaluate_calibration(
                evaluated
            )

            risk_groups = analyse_risk_groups(
                evaluated
            )

            # Count errors among apparently stable cases

            stable = risk_groups[
                risk_groups.risk_group.isin([
                    "stable_selection",
                    "stable_exclusion"
                ])
            ]

            stable_errors = int(
                stable.decision_errors.sum()
            )

            # 11. Evaluate limited review budgets

            budgets = evaluate_review_budgets(
                evaluated,
                capacity,
                budgets=REVIEW_BUDGETS
            )

            budgets.insert(
                0, "population_seed", population_seed
            )

            budgets.insert(
                0, "scenario", scenario
            )

            review_results.append(budgets)

            # 12. Store experimental measurements

            run_results.append({

                "scenario": scenario,

                "population_seed": population_seed,

                **metrics,

                "income_coverage":
                    interval_metrics.loc[
                        "income", "coverage_pct"
                    ],

                "housing_coverage":
                    interval_metrics.loc[
                        "housing_cost", "coverage_pct"
                    ],

                "income_interval_width":
                    interval_metrics.loc[
                        "income", "mean_width"
                    ],

                "housing_interval_width":
                    interval_metrics.loc[
                        "housing_cost", "mean_width"
                    ],

                "ece":
                    calibration_metrics[
                        "expected_calibration_error"
                    ],

                "brier_skill_score":
                    calibration_metrics[
                        "brier_skill_score"
                    ],

                "total_decision_errors":
                    int(evaluated.decision_error.sum()),

                "stable_decision_errors":
                    stable_errors
            })

            print(
                f"Point recovery: "
                f"{metrics['point_recovery_pct']:.3f}%"
            )

            print(
                f"Brier score: "
                f"{metrics['brier_score']:.5f}"
            )

            print(
                f"Stable decision errors: "
                f"{stable_errors:,}"
            )

    return (
        pd.DataFrame(run_results),
        pd.concat(review_results, ignore_index=True)
    )


def summarise_results(runs, reviews):
    """Summarise uncertainty and review performance."""

    run_summary = runs.groupby("scenario").agg(

        income_coverage=("income_coverage", "mean"),

        housing_coverage=("housing_coverage", "mean"),

        income_interval_width=(
            "income_interval_width", "mean"
        ),

        housing_interval_width=(
            "housing_interval_width", "mean"
        ),

        mean_recovery=(
            "point_recovery_pct", "mean"
        ),

        std_recovery=(
            "point_recovery_pct", "std"
        ),

        probability_recovery=(
            "probability_recovery_pct", "mean"
        ),

        mean_brier=("brier_score", "mean"),

        mean_ece=("ece", "mean"),

        mean_uncertain=(
            "uncertain_decisions", "mean"
        ),

        mean_stable_errors=(
            "stable_decision_errors", "mean"
        )

    ).reindex(list(SCENARIOS))

    review_summary = reviews.groupby(
        ["scenario", "budget", "method"]
    ).agg(

        mean_errors_found=("errors_found", "mean"),

        std_errors_found=("errors_found", "std"),

        mean_capture_pct=("error_capture_pct", "mean"),

        mean_precision_pct=("review_precision_pct", "mean")

    ).reset_index()

    return run_summary, review_summary


def compare_review_methods(reviews):
    """Compare review methods on identical experimental runs."""

    paired = reviews[
        reviews.budget.eq(500)
    ].pivot(

        index=["scenario", "population_seed"],

        columns="method",

        values="errors_found"
    )

    paired["gain_over_threshold"] = (

        paired.reversal_probability

        - paired.threshold_distance
    )

    paired["gain_over_entropy"] = (

        paired.reversal_probability

        - paired.entropy
    )

    return paired.reset_index()


def export_results(
    runs,
    reviews,
    run_summary,
    review_summary,
    paired
):
    """Export results and comparison figures."""

    output = Path("results/v5")

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    runs.to_csv(
        output / "uncertainty_robustness.csv",
        index=False
    )

    reviews.to_csv(
        output / "review_robustness.csv",
        index=False
    )

    run_summary.to_csv(
        output / "uncertainty_robustness_summary.csv"
    )

    review_summary.to_csv(
        output / "review_robustness_summary.csv",
        index=False
    )

    paired.to_csv(
        output / "paired_review_comparison.csv",
        index=False
    )

    # Prediction interval coverage

    ax = run_summary[
        ["income_coverage", "housing_coverage"]
    ].plot.bar(
        figsize=(10, 6),
        rot=0
    )

    ax.axhline(
        90,
        linestyle="--",
        color="black",
        label="Target coverage"
    )

    ax.set_title(
        "Prediction Interval Coverage under Corruption"
    )

    ax.set_ylabel("Coverage (%)")
    ax.set_ylim(0, 105)
    ax.legend()

    plt.tight_layout()

    plt.savefig(
        output / "coverage_robustness.png",
        dpi=200
    )

    plt.close()

    # Review performance with a fixed budget

    comparison = review_summary[
        review_summary.budget.eq(500)
    ].pivot(

        index="scenario",

        columns="method",

        values="mean_errors_found"

    ).reindex(list(SCENARIOS))

    ax = comparison.plot.bar(
        figsize=(12, 6),
        rot=0
    )

    ax.set_title(
        "Decision Errors Detected with 500 Reviews"
    )

    ax.set_ylabel("Mean errors detected")

    plt.tight_layout()

    plt.savefig(
        output / "review_robustness.png",
        dpi=200
    )

    plt.close()


if __name__ == "__main__":

    print("=" * 65)
    print("UNCERTAINTY ROBUSTNESS TESTING - V5")
    print("=" * 65)

    runs, reviews = run_robustness()

    run_summary, review_summary = summarise_results(
        runs,
        reviews
    )

    paired = compare_review_methods(
        reviews
    )

    print("\nUNCERTAINTY COVERAGE")

    print(
        run_summary[
            [
                "income_coverage",
                "housing_coverage",
                "mean_brier",
                "mean_ece"
            ]
        ].round(4).to_string()
    )

    print("\nDECISION STABILITY")

    print(
        run_summary[
            [
                "mean_recovery",
                "probability_recovery",
                "mean_uncertain",
                "mean_stable_errors"
            ]
        ].round(3).to_string()
    )

    print("\nMEAN ERRORS FOUND - 500 REVIEWS")

    comparison = review_summary[
        review_summary.budget.eq(500)
    ].pivot(

        index="scenario",

        columns="method",

        values="mean_errors_found"
    )

    print(
        comparison.round(2).to_string()
    )

    print("\nREVERSAL VS THRESHOLD DISTANCE")

    gain = paired.gain_over_threshold

    print(f"Wins: {(gain > 0).sum()}")
    print(f"Ties: {(gain == 0).sum()}")
    print(f"Losses: {(gain < 0).sum()}")

    print(
        f"Mean additional errors detected: "
        f"{gain.mean():.2f}"
    )

    print(
        f"\nCompleted experimental runs: {len(runs)}"
    )

    export_results(
        runs,
        reviews,
        run_summary,
        review_summary,
        paired
    )

    print("\nResults saved to results/v5/")

    print(
        "Uncertainty robustness testing "
        "completed successfully."
    )
