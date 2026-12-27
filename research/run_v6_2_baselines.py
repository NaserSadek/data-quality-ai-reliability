"""Run paired, exploratory static verification comparisons on V5 worlds."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.advanced_corruption import generate_advanced_data
from src.data_generator import generate_data
from src.database import build_reference_dataset
from src.reliability import learn_source_weights
from src.uncertainty import FIELDS, prepare_estimates, split_population
from src.monte_carlo import build_residual_pools, simulate_decisions
from src.verification_baselines import (
    METHODS, build_baseline_queues, run_budget_curve, summarise_baselines,
)


ROOT = Path(__file__).resolve().parents[1]
PROFILES = {
    "quick": {"population": 4000, "simulations": 200, "random_repeats": 10},
    "full": {"population": 100_000, "simulations": 500, "random_repeats": 20},
}
SEEDS = (42, 101, 202)
BUDGETS = (0, 100, 250, 500, 1000, 2000)
SCENARIO = {"drift_strength": 0.40, "shared_error_rate": 0.10, "mnar_rate": 0.25}
LABELS = {
    "no_review": "No review", "random": "Random (mean)",
    "threshold_distance": "Threshold distance", "entropy": "Entropy", "reversal": "Reversal",
}
COLORS = {
    "no_review": "#777777", "random": "#0072B2",
    "threshold_distance": "#E69F00", "entropy": "#009E73", "reversal": "#CC79A7",
}
MARKERS = {"no_review": "x", "random": "o", "threshold_distance": "s",
           "entropy": "^", "reversal": "D"}


def git(*args):
    try:
        return subprocess.check_output(
            ["git", *args], text=True, cwd=ROOT, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def world_seed_config(population_seed):
    return {
        "population_seed": population_seed,
        "split_seed": 2030 + population_seed,
        "corruption_seed": 2028 + population_seed,
        "source_seed": 2027 + population_seed,
        "simulation_seed": 2031 + population_seed,
        "random_seed": 6100 + population_seed,
    }


def run_world(profile, seeds):
    household, members = generate_data(
        n_households=profile["population"], seed=seeds["population_seed"]
    )
    reference = build_reference_dataset(household, members)
    _, observations, _ = generate_advanced_data(
        reference, seed=seeds["corruption_seed"], source_seed=seeds["source_seed"],
        **SCENARIO
    )
    train, cal, test = split_population(reference, seed=seeds["split_seed"])
    train_ids, cal_ids, test_ids = map(set, (train.household_id, cal.household_id, test.household_id))
    assert train_ids.isdisjoint(cal_ids) and train_ids.isdisjoint(test_ids)
    assert cal_ids.isdisjoint(test_ids)
    assert len(train_ids | cal_ids | test_ids) == len(reference)

    weights = learn_source_weights(observations[observations.household_id.isin(train_ids)], train)
    cal_estimates = prepare_estimates(
        observations[observations.household_id.isin(cal_ids)],
        cal.drop(columns=list(FIELDS)), train, weights
    )
    features = test.drop(columns=list(FIELDS))
    test_estimates = prepare_estimates(
        observations[observations.household_id.isin(test_ids)], features, train, weights
    )
    pools, global_pool = build_residual_pools(cal_estimates, cal)
    capacity = int(len(test) * .10)
    predictions = simulate_decisions(
        test_estimates, features, pools, global_pool, capacity,
        n_simulations=profile["simulations"], seed=seeds["simulation_seed"],
    )
    values = test_estimates.pivot(index="household_id", columns="field", values="estimate").reset_index()
    point = features.merge(values, on="household_id", validate="one_to_one")
    assert len(point) == len(test)
    # No test targets or realised outcomes passed into acquisition.
    queues = build_baseline_queues(
        point, predictions[["household_id", "selection_probability"]], capacity,
        seeds["random_seed"], profile["random_repeats"]
    )
    # Reference becomes available only to the offline controller.
    result = run_budget_curve(point, test, capacity, BUDGETS, queues)
    result.insert(0, "population_seed", seeds["population_seed"])
    result["test_households"] = len(test)
    result["scenario"] = "moderate"
    return result


def save_figure(fig, directory, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(directory / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def make_figures(summary, directory, profile_name):
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for method in METHODS:
        data = summary[summary.method.eq(method)].sort_values("budget")
        ax.plot(data.budget, data.mean_gain_pp,
                label=LABELS[method], color=COLORS[method],
                marker=MARKERS[method], linewidth=1.9, markersize=5,
                linestyle="--" if method in ("no_review", "reversal") else "-")
    ax.axhline(0, lw=.8, color="#777777", zorder=0)
    ax.set(xlabel="Verification budget (households)",
           ylabel="Mean recovery gain (percentage points)",
           title=f"Realised decision recovery after paid verification ({profile_name})")
    ax.set_xticks(BUDGETS)
    ax.grid(axis="y", alpha=.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="best", fontsize=9)
    entropy = summary[summary.method.eq("entropy")].sort_values("budget").mean_gain_pp
    reversal = summary[summary.method.eq("reversal")].sort_values("budget").mean_gain_pp
    if np.allclose(entropy, reversal, rtol=0, atol=1e-10):
        ax.text(.98, .93, "Entropy and reversal overlap", transform=ax.transAxes,
                ha="right", va="top", fontsize=9, color="#333333")
    save_figure(fig, directory, "V6_F02_baseline_budget_curves")

    # Use exactly the same predeclared checkpoint for all four paid methods.
    data = summary[(summary.budget == 500) & (summary.method != "no_review")].set_index("method")
    methods = [m for m in METHODS if m != "no_review"]
    y = np.arange(len(methods))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained", sharey=True)
    both = data.loc[methods, ["mean_initial_errors_flagged", "mean_net_slots_recovered"]].to_numpy()
    low, high = min(0, both.min()), max(0, both.max())
    span = max(high - low, 1)
    for ax, col, title in (
        (axes[0], "mean_initial_errors_flagged", "Initial membership mismatches flagged"),
        (axes[1], "mean_net_slots_recovered", "Net additional correct slots"),
    ):
        vals = [data.loc[m, col] for m in methods]
        bars = ax.barh(y, vals, color=[COLORS[m] for m in methods], height=.62)
        ax.axvline(0, color="#777777", lw=.8)
        ax.bar_label(bars, labels=[f"{v:.1f}" for v in vals], padding=4, fontsize=9)
        ax.set_xlim(low - .08 * span, high + .22 * span)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Mean count across populations")
        ax.grid(axis="x", alpha=.18)
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[0].set_yticks(y, [LABELS[m] for m in methods])
    axes[0].invert_yaxis()
    fig.suptitle(f"Flagging errors and recovering allocations are different outcomes (budget 500, {profile_name})")
    save_figure(fig, directory, "V6_F03_flags_vs_recovered_slots")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--quick", action="store_true")
    which.add_argument("--full", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    if output.exists():
        raise FileExistsError(f"Output already exists. Choose a new directory: {output}")
    name = "quick" if args.quick else "full"
    profile = PROFILES[name]
    seed_configs = [world_seed_config(seed) for seed in SEEDS]
    source_paths = sorted(
        list((ROOT / "src").glob("*.py")) + list((ROOT / "tests").glob("*.py"))
        + [Path(__file__), ROOT / "requirements.txt", ROOT / "research/V6_2_BASELINES.md"]
    )
    source_hashes = {str(p.relative_to(ROOT)): sha(p) for p in source_paths}
    git_commit = git("rev-parse", "HEAD")
    git_status = git("status", "--porcelain")
    start = time.monotonic()
    results = []
    for seeds in seed_configs:
        print(f"World {seeds['population_seed']} ({name})", flush=True)
        world = run_world(profile, seeds)
        results.append(world)
        print(f"World complete: {len(world)} evaluations", flush=True)
    raw = pd.concat(results, ignore_index=True)
    expected_rows = len(SEEDS) * len(BUDGETS) * (4 + profile["random_repeats"])
    if len(raw) != expected_rows:
        raise RuntimeError("Unexpected evaluation count.")
    worlds, summary, paired = summarise_baselines(raw)
    output.mkdir(parents=True, exist_ok=False)
    raw.to_csv(output / "baseline_runs.csv", index=False)
    worlds.to_csv(output / "population_means.csv", index=False)
    summary.to_csv(output / "baseline_summary.csv", index=False)
    paired.to_csv(output / "paired_differences.csv", index=False)
    # Re-read the stored aggregate table for figures, ensuring data lineage.
    make_figures(pd.read_csv(output / "baseline_summary.csv"), output, name)
    manifest = {
        "stage": "V6.2", "kind": "exploratory static baseline comparison",
        "profile": name, "config": profile, "scenario": SCENARIO,
        "seeds": seed_configs, "budgets": list(BUDGETS),
        "training_fraction": .05, "calibration_fraction": .10,
        "capacity_fraction": .10, "oracle": "perfect two-field, unit cost",
        "terminal_rule": "P (original point reranking)",
        "command": [sys.executable, "-m", "research.run_v6_2_baselines", f"--{name}",
                    "--output", str(output)],
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - start,
        "git_commit": git_commit, "git_status_before_run": git_status,
        "python": platform.python_version(), "platform": platform.platform(),
        "dependencies": {x: version(x) for x in ("numpy", "pandas", "matplotlib", "scikit-learn")},
        "source_sha256": source_hashes,
        "outputs_sha256": {p.name: sha(p) for p in sorted(output.iterdir())},
        "raw_rows": len(raw), "worlds": len(SEEDS),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\nV6.2 BASELINE COMPARISON (exploratory)")
    print(f"Worlds: {len(SEEDS)} | Evaluations: {len(raw)} | Random repeats per world: {profile['random_repeats']}")
    print("\nMean recovery gain (percentage points):")
    print(summary.pivot(index="budget", columns="method", values="mean_gain_pp")
          .reindex(columns=METHODS).round(4).to_string())
    print("\nAt budget 500:")
    cols = ["method", "mean_initial_errors_flagged", "mean_net_slots_recovered",
            "mean_final_recovery_pct", "mean_gain_pp"]
    print(summary[summary.budget.eq(500)][cols].round(4).to_string(index=False))
    print(f"\nCompleted successfully. Evidence: {output}")


if __name__ == "__main__":
    main()
