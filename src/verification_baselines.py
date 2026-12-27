"""V6.2 static verification baselines with an offline paired evaluator.

Policy functions consume only point estimates and estimated membership
probabilities. No oracle, reference ranking or realised error enters a queue.
All policies use Rule P, unit costs and the same original point scores.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd

from src.ranking import rank_data
from src.verification import (
    ID, RANK_COLUMNS, PerfectVerificationOracle, VerificationSession,
    evaluate_verification,
)


METHODS = ("no_review", "random", "threshold_distance", "entropy", "reversal")


@dataclass(frozen=True)
class ReviewQueue:
    method: str
    replicate: int
    ids: tuple


def _int(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"Invalid {name}.")
    return int(value)


def _valid_ids(data):
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique or ID not in data:
        raise ValueError("Expected a table with unique columns and household IDs.")
    ids = data[ID]
    if (data.empty or not pd.api.types.is_integer_dtype(ids.dtype)
            or ids.isna().any() or not ids.is_unique or (ids < 0).any()):
        raise ValueError("Invalid household IDs.")
    return ids


def build_baseline_queues(estimates, probabilities, capacity, random_seed, random_repeats):
    """Construct static orders from a whitelisted, truth-free policy view.

    Ties in deterministic policies use ascending household ID. Random queues
    are independently seeded permutations (sampling without replacement).
    """
    ids = _valid_ids(estimates)
    _valid_ids(probabilities)
    k = _int(capacity, "capacity", 1)
    if k > len(ids):
        raise ValueError("Capacity exceeds population.")
    seed = _int(random_seed, "random_seed")
    repeats = _int(random_repeats, "random_repeats", 1)
    if not set(RANK_COLUMNS).issubset(estimates.columns):
        raise ValueError("Missing ranking columns.")
    if "selection_probability" not in probabilities:
        raise ValueError("Missing membership probabilities.")
    if set(ids) != set(probabilities[ID]):
        raise ValueError("Probability population mismatch.")

    # Extra columns, including any evaluation labels, are never read.
    point = estimates.loc[:, list(RANK_COLUMNS)].copy()
    for col in RANK_COLUMNS[1:]:
        if (not pd.api.types.is_numeric_dtype(point[col])
                or pd.api.types.is_bool_dtype(point[col])
                or pd.api.types.is_complex_dtype(point[col])
                or not np.isfinite(point[col].to_numpy(dtype=float, na_value=np.nan)).all()):
            raise ValueError(f"Invalid ranking field: {col}")
    ranked = rank_data(point)
    score = ranked["score"].to_numpy(dtype=float)
    if not np.isfinite(score).all():
        raise ValueError("Non-finite point score.")
    # Align by ID, never row position.
    aligned = ranked[[ID, "score"]].merge(
        probabilities[[ID, "selection_probability"]], on=ID,
        validate="one_to_one", sort=False
    )
    raw = aligned["selection_probability"]
    if (not pd.api.types.is_numeric_dtype(raw)
            or pd.api.types.is_bool_dtype(raw)
            or pd.api.types.is_complex_dtype(raw)):
        raise ValueError("Invalid membership probabilities.")
    p = raw.to_numpy(dtype=float, na_value=np.nan)
    if (not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
            or not np.isclose(p.sum(), k, rtol=0, atol=1e-6)):
        raise ValueError("Probabilities must be finite, in [0,1], and sum to k.")
    aligned["distance"] = np.abs(score - score[k - 1])
    # H(p) = H(1-p). Compute symmetrically so complementary probabilities
    # have deterministic tie handling even under floating-point arithmetic.
    low = np.round(np.minimum(p, 1 - p), 15)
    h = np.zeros(len(p))
    interior = low > 0
    q = low[interior]
    h[interior] = -(q * np.log2(q) + (1 - q) * np.log2(1 - q))
    aligned["entropy"] = h
    selected = aligned[ID].isin(ranked.head(k)[ID]).to_numpy()
    aligned["reversal"] = np.round(np.where(selected, 1 - p, p), 15)

    orders = [ReviewQueue("no_review", 0, ())]
    sorted_ids = np.sort(ids.to_numpy())
    for rep in range(repeats):
        rng = np.random.default_rng(np.random.SeedSequence([seed, rep]))
        orders.append(ReviewQueue("random", rep, tuple(map(int, rng.permutation(sorted_ids)))))
    for name, column, ascending in (
        ("threshold_distance", "distance", True),
        ("entropy", "entropy", False),
        ("reversal", "reversal", False),
    ):
        queue = aligned.sort_values([column, ID], ascending=[ascending, True])
        orders.append(ReviewQueue(name, 0, tuple(map(int, queue[ID]))))
    return tuple(orders)


def run_budget_curve(estimates, reference, capacity, budgets, queues):
    """Controller: evaluate nested queue prefixes at common budget ceilings.

    For a static queue the cumulative session equals a fresh run on each
    prefix. No-review spends zero at every ceiling. All other policies spend
    exactly the checkpoint budget, with two reference fields per query.
    The oracle/evaluator is deliberately outside build_baseline_queues().
    """
    checkpoints = tuple(_int(b, "budget") for b in budgets)
    if (not checkpoints or checkpoints[0] != 0
            or checkpoints != tuple(sorted(set(checkpoints)))
            or checkpoints[-1] > len(estimates)):
        raise ValueError("Budgets must be unique, increasing, start at 0 and fit population.")
    population = set(_valid_ids(estimates))
    if population != set(_valid_ids(reference)):
        raise ValueError("Reference population mismatch.")
    oracle = PerfectVerificationOracle(reference)
    initial = set(rank_data(estimates).head(capacity)[ID])
    target = set(rank_data(reference).head(capacity)[ID])
    initial_errors = initial.symmetric_difference(target)
    rows = []
    seen = set()
    for queue in queues:
        key = (queue.method, queue.replicate)
        if queue.method not in METHODS or key in seen:
            raise ValueError("Unknown or duplicate queue.")
        seen.add(key)
        if queue.method == "no_review":
            if queue.ids:
                raise ValueError("No-review must not query records.")
        elif (len(queue.ids) != len(population)
              or set(queue.ids) != population):
            raise ValueError("Queue must be a permutation of the population.")
        session = VerificationSession(estimates, oracle, capacity, checkpoints[-1])
        previous = 0
        for b in checkpoints:
            if queue.method != "no_review":
                session.verify(queue.ids[previous:b])
            previous = b
            evaluated = evaluate_verification(session, reference)
            # This is the effective checkpoint ceiling, not the maximum
            # allocated to the nested session. Record both for auditability.
            evaluated["session_budget"] = evaluated["budget"]
            evaluated["budget"] = b
            evaluated["method"] = queue.method
            evaluated["replicate"] = queue.replicate
            evaluated["budget_fraction_pct"] = 100 * b / len(estimates)
            evaluated["initial_errors_flagged"] = len(
                session.verified_ids.intersection(initial_errors)
            )
            expected = 0 if queue.method == "no_review" else b
            if evaluated["spent"] != expected or evaluated["verified_households"] != expected:
                raise RuntimeError("Budget invariant violated.")
            if evaluated["initial_correct"] != len(initial & target):
                raise RuntimeError("Point reference overlap changed across policies.")
            rows.append(evaluated)
    return pd.DataFrame(rows)


def summarise_baselines(raw):
    """Average random repeats *within world* before averaging across worlds.

    World-level variability (not individual rows or repeats) is reported.
    With three exploratory populations, no inferential intervals or p-values
    are claimed. Paired differences against random and threshold within world.
    """
    keys = ["population_seed", "method", "budget"]
    metrics = ["final_recovery_pct", "recovery_gain_pp", "net_slots_recovered",
               "initial_errors_flagged", "final_wrong_slots", "spent"]
    group = raw.groupby(keys, sort=True)
    worlds = group[metrics].mean().reset_index()
    worlds["replicates"] = group.size().to_numpy()
    worlds["within_world_gain_sd_pp"] = group["recovery_gain_pp"].std(ddof=0).to_numpy()
    summary = worlds.groupby(["method", "budget"], sort=True).agg(
        worlds=("population_seed", "nunique"),
        mean_final_recovery_pct=("final_recovery_pct", "mean"),
        mean_gain_pp=("recovery_gain_pp", "mean"),
        sd_gain_across_worlds_pp=("recovery_gain_pp", "std"),
        min_gain_pp=("recovery_gain_pp", "min"),
        max_gain_pp=("recovery_gain_pp", "max"),
        mean_net_slots_recovered=("net_slots_recovered", "mean"),
        mean_initial_errors_flagged=("initial_errors_flagged", "mean"),
        mean_final_wrong_slots=("final_wrong_slots", "mean"),
        mean_spent=("spent", "mean"),
        mean_within_world_gain_sd_pp=("within_world_gain_sd_pp", "mean"),
    ).reset_index()
    rows = []
    pivot = worlds.pivot(index=["population_seed", "budget"], columns="method",
                         values="recovery_gain_pp")
    for (seed, budget), row in pivot.iterrows():
        for method in METHODS:
            for comparator in ("random", "threshold_distance"):
                if method != comparator:
                    rows.append({
                        "population_seed": seed, "budget": budget, "method": method,
                        "comparator": comparator,
                        "paired_gain_difference_pp": row[method] - row[comparator],
                    })
    return worlds, summary, pd.DataFrame(rows)
