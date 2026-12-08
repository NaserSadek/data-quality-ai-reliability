
"""
Stress Testing and Experimental Evaluation
Trustworthy AI Decision Support System
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from src.data_generator import generate_data
from src.database import build_reference_dataset
from src.corruption import corrupt_data
from src.validation import (
    validate_data,
    median_imputation
)
from src.imputation import ml_imputation
from src.evaluation import evaluate_ranking


SCENARIOS = [
    ("MCAR 5%", 0.05, False),
    ("MCAR 15%", 0.15, False),
    ("MCAR 30%", 0.30, False),
    ("MNAR 15%", 0.15, True)
]

SEEDS = [101, 202, 303]


def run_experiments(
    n_households=100_000,
    capacity=10_000
):
    """Evaluate robustness under different conditions."""

    households, members = generate_data(
        n_households=n_households
    )

    reference = build_reference_dataset(
        households, members
    )

    results = []

    total = len(SCENARIOS) * len(SEEDS)
    completed = 0

    for scenario, missing_rate, biased in SCENARIOS:

        for seed in SEEDS:

            completed += 1

            print(
                f"[{completed}/{total}] "
                f"{scenario} | Seed: {seed}",
                flush=True
            )

            raw = corrupt_data(
                reference,
                missing=missing_rate,
                duplicates=0.05,
                biased=biased,
                seed=seed
            )

            validated = validate_data(raw)

            datasets = {
                "Raw": raw,
                "Median": median_imputation(validated),
                "ML": ml_imputation(validated)
            }

            for method, data in datasets.items():

                metrics = evaluate_ranking(
                    data,
                    reference,
                    capacity
                )

                results.append({
                    "scenario": scenario,
                    "missing_rate": missing_rate,
                    "biased_missingness": biased,
                    "seed": seed,
                    "method": method,
                    **metrics
                })

    return pd.DataFrame(results)


def summarise_results(results):
    """Calculate mean performance and variability."""

    summary = results.groupby(
        ["scenario", "method"]
    )["recovery_pct"].agg(
        ["mean", "std", "min", "max"]
    )

    return summary


def export_experiments(results, summary):
    """Export experimental results and visualisations."""

    output = Path("results/v3")
    output.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output / "stress_tests.csv",
        index=False
    )

    summary.to_csv(
        output / "stress_summary.csv"
    )

    scenario_order = [
        scenario[0] for scenario in SCENARIOS
    ]

    means = summary["mean"].unstack().reindex(
        scenario_order
    )[["Raw", "Median", "ML"]]

    errors = summary["std"].unstack().reindex(
        means.index
    )[means.columns]

    ax = means.plot.bar(
        yerr=errors,
        figsize=(12, 6),
        capsize=4,
        rot=0,
        color=[
            "#dc6666",
            "#6495ed",
            "#26966c"
        ]
    )

    ax.set_title(
        "Decision Reliability Under Data Corruption"
    )

    ax.set_ylabel("Reference Recovery (%)")
    ax.set_xlabel("Missing Data Scenario")
    ax.set_ylim(0, 110)

    ax.legend(title="Method")

    plt.tight_layout()

    plt.savefig(
        output / "stress_comparison.png",
        dpi=200
    )

    plt.close()


if __name__ == "__main__":

    print("=" * 60)
    print("DATA QUALITY STRESS TESTING")
    print("=" * 60)

    results = run_experiments()

    summary = summarise_results(results)

    print("\nEXPERIMENTAL SUMMARY")
    print(summary.round(3).to_string())

    print(f"\nTotal evaluations: {len(results)}")

    export_experiments(results, summary)

    print("\nResults saved to results/v3/")
    print("All experiments completed successfully.")
