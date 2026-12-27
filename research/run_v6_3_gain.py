"""Compare static expected gain with published V6.2 controls."""
import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
from research.run_v6_2_baselines import (
    PROFILES, SEEDS, SCENARIO, BUDGETS, ROOT, git, sha, world_seed_config,
    generate_data, build_reference_dataset, generate_advanced_data, split_population,
    learn_source_weights, prepare_estimates, FIELDS, build_residual_pools,
    build_baseline_queues, run_budget_curve, plt, save_figure
)
from src.verification import PerfectVerificationOracle, VerificationSession, evaluate_verification
from src.expected_gain import expected_gain, gain_order


def run_world(profile, seeds, controls):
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
    scores = expected_gain(features, test_estimates, pools, global_pool,
                           capacity, profile["simulations"], seeds["simulation_seed"])
    order = gain_order(scores)
    wide = test_estimates.pivot(index="household_id", columns="field", values="estimate")
    point = features.merge(wide, on="household_id", validate="one_to_one")
    queues = build_baseline_queues(point, scores, capacity, seeds["random_seed"], 1)
    check = run_budget_curve(point, test, capacity, BUDGETS,
                             [q for q in queues if q.method != "random"])
    keys = ["method", "budget"]
    archived = controls.set_index(keys).sort_index()
    fresh = check.set_index(keys).sort_index()
    for metric in ["final_recovery_pct", "initial_errors_flagged", "net_slots_recovered"]:
        np.testing.assert_allclose(fresh[metric], archived.loc[fresh.index, metric], atol=1e-8, rtol=0)
    session = VerificationSession(point, PerfectVerificationOracle(test), capacity, max(BUDGETS))
    rows = []
    gains = scores.set_index("household_id").loc[list(order), "gain_slots"].to_numpy()
    for b in BUDGETS:
        session.verify(order[session.spent:b])
        if session.spent != b:
            raise RuntimeError("Incorrect expenditure")
        row = evaluate_verification(session, test)
        row.update(population_seed=seeds["population_seed"], budget=b,
                   zero_gain_queries=int((gains[:b] == 0).sum()),
                   negative_gain_queries=int((gains[:b] < 0).sum()))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--quick", action="store_true")
    group.add_argument("--full", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    name = "quick" if args.quick else "full"
    out = args.output
    if out.exists():
        raise FileExistsError("Choose a fresh output directory.")
    path = args.baseline or ROOT / "results/v6_2" / (name+"_001") / "population_means.csv"
    old = pd.read_csv(path)
    keys = ["population_seed", "budget"]
    methods = ["no_review", "random", "threshold_distance", "entropy", "reversal"]
    index = pd.MultiIndex.from_product([SEEDS, BUDGETS, methods])
    if len(old) != len(index) or len(index.difference(old.set_index(keys+["method"]).index)):
        raise ValueError("Incomplete V6.2 comparison table.")
    random = old[old.method == "random"]
    if not random.replicates.eq(PROFILES[name]["random_repeats"]).all():
        raise ValueError("Wrong random profile.")
    status = git("status", "--porcelain")
    runs = []
    for seed in SEEDS:
        print("Computing population", seed, flush=True)
        runs.append(run_world(PROFILES[name], world_seed_config(seed), old[old.population_seed == seed]))
    raw = pd.concat(runs, ignore_index=True)
    paired = old.merge(raw[keys+["recovery_gain_pp"]], on=keys, validate="many_to_one",
                       suffixes=("_control", "_gain"))
    paired["difference_pp"] = paired.recovery_gain_pp_gain - paired.recovery_gain_pp_control
    summary = old.pivot_table(index="budget", columns="method", values="recovery_gain_pp")
    summary["expected_gain"] = raw.groupby("budget").recovery_gain_pp.mean()
    out.mkdir(parents=True)
    raw.to_csv(out/"gain_runs.csv", index=False)
    paired.to_csv(out/"paired.csv", index=False)
    summary.to_csv(out/"summary.csv")
    data = pd.read_csv(out/"paired.csv")
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for seed, part in data[data.method == "threshold_distance"].groupby("population_seed"):
        ax.plot(part.budget, part.difference_pp, marker="o", label=str(seed))
    ax.axhline(0, color="black", lw=.8)
    ax.legend(title="Population seed")
    ax.set(xlabel="Households verified", ylabel="Recovery difference (percentage points)",
           title="Static expected gain minus threshold distance ("+name+")")
    save_figure(fig, out, "V6_F04_paired")
    sources = [*ROOT.glob("src/*.py"), *ROOT.glob("research/run_v6_*.py"),
               ROOT/"research/V6_3_PROTOCOL.md", ROOT/"tests/test_expected_gain.py"]
    info = dict(profile=PROFILES[name], scenario=SCENARIO, budgets=BUDGETS,
                seeds=[world_seed_config(s) for s in SEEDS], baseline_sha256=sha(path),
                python=platform.python_version(), commit=git("rev-parse","HEAD"), status=status,
                packages={p:version(p) for p in ["numpy","pandas","matplotlib","scikit-learn"]},
                sources={str(p.relative_to(ROOT)):sha(p) for p in sources},
                outputs={p.name:sha(p) for p in out.iterdir()})
    (out/"manifest.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    print(summary.round(4).to_string())
    print("V6.3 completed successfully", out)


if __name__ == "__main__":
    main()
