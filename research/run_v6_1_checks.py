"""Deterministic exploratory integration checks; not an effectiveness study.

Run from the repository root:
    python -m research.run_v6_1_checks --output results/v6_1/pilot_001
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.advanced_corruption import generate_advanced_data
from src.data_generator import generate_data
from src.database import build_reference_dataset
from src.reliability import learn_source_weights
from src.uncertainty import FIELDS, prepare_estimates, split_population
from src.verification import (
    PerfectVerificationOracle, VerificationSession, evaluate_verification,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = {
    "population": 4000,
    "population_seed": 42,
    "split_seed": 2030,
    "corruption_seed": 2028,
    "source_seed": 2027,
    "drift_strength": 0.40,
    "shared_error_rate": 0.10,
    "mnar_rate": 0.25,
    "capacity_fraction": 0.10,
    "intermediate_budget": 100,
    "cost": 1,
    "oracle": "perfect, two fields",
    "queue": "ascending household ID; plumbing check only",
}


def git(*args):
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def toy_example():
    # Both rankings initially select A. Perfectly correcting A first
    # causes B to displace it until B is also corrected.
    observed = pd.DataFrame({
        "household_id": [1, 2], "reported_size": [1, 1],
        "children": [0, 0], "older_adults": [0, 0],
        "income": [100.0, 120.0], "housing_cost": [100.0, 100.0],
    })
    truth = observed.copy()
    truth["income"] = [140.0, 160.0]
    s = VerificationSession(observed, PerfectVerificationOracle(truth), 1, 2)
    rows = []
    for label, query in (("No verification", []), ("Verify A", [1]), ("Verify B", [2])):
        s.verify(query)
        m = evaluate_verification(s, truth)
        rows.append({
            "step": label, "spent": s.spent,
            "selected": "A" if s.selection() == (1,) else "B",
            "reference_recovery_pct": m["final_recovery_pct"],
        })
    data = pd.DataFrame(rows)
    assert data.reference_recovery_pct.tolist() == [100, 0, 100]
    return data


def plot_toy(data, output):
    fig, ax = plt.subplots(figsize=(7, 3.8), constrained_layout=True)
    x = data.spent.to_numpy()
    y = data.reference_recovery_pct.to_numpy()
    ax.plot(x, y, color="#006D77", lw=2.5, marker="o", markersize=7)
    for xi, yi, label in zip(x, y, data.selected):
        ax.annotate(
            f"Select {label}", (xi, yi),
            xytext=(0, 9 if yi else -18), textcoords="offset points",
            ha="center", fontsize=10,
        )
    ax.set_xticks(x, data.step)
    ax.set_yticks([0, 50, 100])
    ax.set_ylim(-16, 116)
    ax.set_xlim(-0.25, 2.25)
    ax.set_ylabel("Reference top-k recovery (%)")
    ax.set_xlabel("Cumulative verification actions (unit cost)")
    ax.set_title("Perfect partial verification can reduce recovery", fontsize=13)
    ax.grid(axis="y", alpha=.24)
    ax.spines[["top", "right"]].set_visible(False)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(output / f"V6_F01_nonmonotonicity.{ext}", dpi=300)
    plt.close(fig)


def integration_check():
    c = CONFIG
    hh, members = generate_data(n_households=c["population"], seed=c["population_seed"])
    reference = build_reference_dataset(hh, members)
    _, obs, _ = generate_advanced_data(
        reference, seed=c["corruption_seed"], source_seed=c["source_seed"],
        drift_strength=c["drift_strength"], shared_error_rate=c["shared_error_rate"],
        mnar_rate=c["mnar_rate"],
    )
    train, calibration, test = split_population(reference, seed=c["split_seed"])
    train_ids = set(train.household_id)
    test_ids = set(test.household_id)
    cal_ids = set(calibration.household_id)
    assert train_ids.isdisjoint(test_ids) and train_ids.isdisjoint(cal_ids)
    assert test_ids.isdisjoint(cal_ids)
    weights = learn_source_weights(obs[obs.household_id.isin(train_ids)], train)
    features = test.drop(columns=list(FIELDS))
    long = prepare_estimates(obs[obs.household_id.isin(test_ids)], features, train, weights)
    wide = long.pivot(index="household_id", columns="field", values="estimate").reset_index()
    estimates = features.merge(wide, on="household_id", validate="one_to_one")
    assert len(estimates) == len(test)
    k = int(len(test) * c["capacity_fraction"])
    oracle = PerfectVerificationOracle(test)
    rows = []
    for budget in (0, c["intermediate_budget"], len(test)):
        session = VerificationSession(estimates, oracle, k, budget)
        # A deliberately unoptimised fixed order, chosen from public state.
        ids = session.snapshot().household_id.sort_values().head(budget).tolist()
        session.verify(ids)
        m = evaluate_verification(session, test)
        assert m["spent"] == budget and m["verified_households"] == budget
        assert len(session.selection()) == k
        assert m["initial_wrong_slots"] - m["final_wrong_slots"] == m["net_slots_recovered"]
        if budget == 0:
            assert m["net_slots_recovered"] == 0
        if budget == len(test):
            assert m["final_correct"] == k
        rows.append(m)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    # Refuse to overwrite an existing experiment.
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    # Capture the source state before writing results.
    git_commit = git("rev-parse", "HEAD")
    git_status = git("status", "--porcelain")
    source_paths = sorted(
        list((ROOT / "src").glob("*.py"))
        + list((ROOT / "tests").glob("*.py"))
        + [Path(__file__), ROOT / "requirements.txt"]
    )
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in source_paths}
    integration = integration_check()
    toy = toy_example()
    output.mkdir(parents=True, exist_ok=False)
    integration.to_csv(output / "integration_checks.csv", index=False)
    toy.to_csv(output / "toy_nonmonotonicity.csv", index=False)
    plot_toy(toy, output)
    manifest = {
        "stage": "V6.1",
        "kind": "exploratory integration check; no comparative performance claim",
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "config": CONFIG,
        "command": [sys.executable, "-m", "research.run_v6_1_checks", "--output", str(output)],
        "git_commit": git_commit,
        "git_status_before_run": git_status,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": {name: version(name) for name in
                         ("numpy", "pandas", "matplotlib", "scikit-learn")},
        "source_sha256": hashes,
        "outputs_sha256": {p.name: sha(p) for p in sorted(output.iterdir())},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\nV6.1 INTEGRATION CHECKS")
    print(integration[["budget", "spent", "verified_households", "capacity",
                       "initial_recovery_pct", "final_recovery_pct",
                       "net_slots_recovered"]].round(4).to_string(index=False))
    print("\nTOY COUNTEREXAMPLE")
    print(toy.to_string(index=False))
    print(f"\nAll integration assertions passed. Evidence: {output}")


if __name__ == "__main__":
    main()
