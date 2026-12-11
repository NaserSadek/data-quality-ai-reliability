
"""
Decision Risk and Calibration Analysis
Trustworthy AI Decision Support System
Version 5.0

Evaluates probability calibration and identifies
potentially unreliable decisions under limited
human review budgets.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.data_generator import generate_data
from src.database import build_reference_dataset
from src.uncertainty import split_population
from src.ranking import rank_data


BUDGETS = [
    100, 250, 500, 1000,
    2000, 3424, 5000
]


def attach_decision_truth(
    predictions,
    reference,
    capacity
):
    """Attach hidden reference decisions for evaluation."""

    data = predictions.copy()

    if not data.household_id.is_unique:
        raise ValueError("Duplicate household IDs.")

    if set(data.household_id) != set(reference.household_id):
        raise ValueError("Reference population mismatch.")

    if not data.selection_probability.between(0, 1).all():
        raise ValueError("Invalid probabilities.")

    if not np.isclose(
        data.selection_probability.sum(),
        capacity
    ):
        raise ValueError("Selection capacity mismatch.")

    data["point_selected"] = (
        data.point_selected.astype(str)
        .str.lower()
        .map({"true": True, "false": False})
    )

    if data.point_selected.isna().any():
        raise ValueError("Invalid selection status.")

    if data.point_selected.sum() != capacity:
        raise ValueError("Point selection mismatch.")

    reference_ids = set(
        rank_data(reference)
        .head(capacity)
        .household_id
    )

    data["reference_selected"] = (
        data.household_id.isin(reference_ids)
    )

    data["decision_error"] = (
        data.point_selected
        != data.reference_selected
    )

    return data


def evaluate_calibration(data):
    """Measure agreement between probabilities and outcomes."""

    x = data.copy()

    x["probability_bin"] = pd.cut(
        x.selection_probability,
        bins=np.linspace(0, 1, 11),
        include_lowest=True
    )

    calibration = x.groupby(
        "probability_bin",
        observed=True
    ).agg(

        households=("household_id", "count"),

        mean_probability=(
            "selection_probability", "mean"
        ),

        observed_frequency=(
            "reference_selected", "mean"
        )

    ).reset_index()

    calibration["calibration_gap"] = (
        calibration.mean_probability
        - calibration.observed_frequency
    ).abs()

    ece = (
        calibration.households
        * calibration.calibration_gap
    ).sum() / len(x)

    actual = x.reference_selected.astype(float)

    brier = (
        (x.selection_probability - actual) ** 2
    ).mean()

    base_rate = actual.mean()

    baseline_brier = (
        (base_rate - actual) ** 2
    ).mean()

    skill = (
        1 - brier / baseline_brier
        if baseline_brier > 0
        else np.nan
    )

    metrics = {

        "brier_score": brier,

        "baseline_brier_score": baseline_brier,

        "brier_skill_score": skill,

        "expected_calibration_error": ece,

        "reference_selection_rate": base_rate
    }

    return calibration, metrics


def analyse_risk_groups(data):
    """Measure observed errors by simulation stability."""

    x = data.copy()

    p = x.selection_probability

    x["risk_group"] = np.select(

        [
            p.ge(0.90),
            p.le(0.10),
            p.between(0.40, 0.60)
        ],

        [
            "stable_selection",
            "stable_exclusion",
            "high_uncertainty"
        ],

        default="moderate_uncertainty"
    )

    summary = x.groupby("risk_group").agg(

        households=("household_id", "count"),

        decision_errors=("decision_error", "sum"),

        mean_entropy=("decision_entropy", "mean"),

        mean_reversal=(
            "reversal_probability", "mean"
        )

    ).reset_index()

    summary["error_rate_pct"] = (

        100 * summary.decision_errors
        / summary.households
    )

    total_errors = summary.decision_errors.sum()

    summary["error_share_pct"] = (

        100 * summary.decision_errors
        / max(total_errors, 1)
    )

    return summary


def evaluate_review_budgets(
    data,
    capacity,
    budgets=BUDGETS
):
    """Compare prioritisation without using truth to rank."""

    predictions = data.drop(
        columns=[
            "reference_selected",
            "decision_error"
        ]
    ).copy()

    cutoff = (
        predictions.loc[
            predictions.point_selected,
            "point_score"
        ].min()
    )

    predictions["cutoff_distance"] = (
        predictions.point_score - cutoff
    ).abs()

    errors = data.set_index(
        "household_id"
    ).decision_error

    total_errors = int(errors.sum())

    strategies = {

        "entropy": (
            "decision_entropy", False
        ),

        "reversal_probability": (
            "reversal_probability", False
        ),

        "threshold_distance": (
            "cutoff_distance", True
        )
    }

    rows = []

    for budget in budgets:

        if not 1 <= budget <= len(data):
            raise ValueError("Invalid review budget.")

        # Expected random-review performance

        expected_random_errors = (
            budget * total_errors / len(data)
        )

        rows.append({

            "method": "random_expected",

            "budget": budget,

            "errors_found": expected_random_errors,

            "error_capture_pct":
                100 * budget / len(data)
                if total_errors else 0.0,

            "review_precision_pct":
                100 * total_errors / len(data)
        })

        # Evaluate ranked review strategies

        for method, (column, ascending) in strategies.items():

            queue = predictions.sort_values(

                [column, "household_id"],

                ascending=[ascending, True]
            )

            reviewed_ids = queue.head(
                budget
            ).household_id

            found = int(
                errors.reindex(reviewed_ids).sum()
            )

            rows.append({

                "method": method,

                "budget": budget,

                "errors_found": found,

                "error_capture_pct":
                    100 * found / max(total_errors, 1),

                "review_precision_pct":
                    100 * found / budget
            })

    return pd.DataFrame(rows)


def export_results(
    calibration,
    metrics,
    risk_groups,
    budgets
):

    output = Path("results/v5")

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    calibration.to_csv(
        output / "probability_calibration.csv",
        index=False
    )

    pd.DataFrame([metrics]).to_csv(
        output / "calibration_metrics.csv",
        index=False
    )

    risk_groups.to_csv(
        output / "decision_risk_groups.csv",
        index=False
    )

    budgets.to_csv(
        output / "review_budget_comparison.csv",
        index=False
    )

    # Reliability diagram

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        [0, 1],
        [0, 1],
        "--",
        label="Perfect calibration"
    )

    ax.plot(
        calibration.mean_probability,
        calibration.observed_frequency,
        marker="o",
        label="Monte Carlo probabilities"
    )

    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed reference frequency")
    ax.set_title("Decision Probability Calibration")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        output / "calibration_diagram.png",
        dpi=200
    )

    plt.close()

    # Review effectiveness chart

    comparison = budgets.pivot(
        index="budget",
        columns="method",
        values="error_capture_pct"
    )

    ax = comparison.plot(
        figsize=(10, 6),
        marker="o"
    )

    ax.set_title(
        "Decision Error Capture under Review Budgets"
    )

    ax.set_xlabel("Number of reviewed households")
    ax.set_ylabel("Decision errors captured (%)")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        output / "review_budget_comparison.png",
        dpi=200
    )

    plt.close()


if __name__ == "__main__":

    print("=" * 65)
    print("DECISION RISK ANALYSIS - V5")
    print("=" * 65)

    # 1. Load previously generated predictions

    predictions = pd.read_csv(
        "results/v5/selection_probabilities.csv"
    )

    # 2. Reconstruct the original reference population

    households, members = generate_data()

    reference = build_reference_dataset(
        households,
        members
    )

    training, calibration_set, test = (
        split_population(reference)
    )

    capacity = int(len(test) * 0.10)

    # 3. Attach test truth for evaluation only

    data = attach_decision_truth(
        predictions,
        test,
        capacity
    )

    total_errors = int(
        data.decision_error.sum()
    )

    print(f"\nTest households: {len(data):,}")

    print(
        f"Total point decision errors: "
        f"{total_errors:,}"
    )

    # 4. Evaluate probability calibration

    calibration, metrics = (
        evaluate_calibration(data)
    )

    print("\nCALIBRATION METRICS")

    for key, value in metrics.items():

        print(f"{key}: {value:.6f}")

    # 5. Evaluate uncertainty groups

    risk_groups = analyse_risk_groups(
        data
    )

    print("\nDECISION RISK GROUPS")

    print(
        risk_groups.round(4)
        .to_string(index=False)
    )

    # 6. Compare limited review budgets

    budgets = evaluate_review_budgets(
        data,
        capacity
    )

    print("\nREVIEW BUDGET COMPARISON")

    comparison = budgets.pivot(
        index="budget",
        columns="method",
        values="error_capture_pct"
    )

    print(
        comparison.round(2).to_string()
    )

    print("\nRESULTS FOR 500 REVIEWS")

    print(
        budgets[budgets.budget.eq(500)]
        .round(3)
        .to_string(index=False)
    )

    export_results(
        calibration,
        metrics,
        risk_groups,
        budgets
    )

    print("\nResults saved to results/v5/")

    print(
        "Decision risk analysis "
        "completed successfully."
    )
