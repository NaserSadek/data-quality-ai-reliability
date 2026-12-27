"""V6.1: budgeted verification and fixed-capacity evaluation.

The experiment controller owns the oracle and evaluator. Acquisition policies
receive only snapshot(), not a session, oracle, or reference DataFrame.
This is an experimental API boundary, not a security sandbox.
"""
from numbers import Integral

import numpy as np
import pandas as pd

from src.ranking import rank_data


ID = "household_id"
FIELDS = ("income", "housing_cost")
FIXED_FIELDS = ("reported_size", "children", "older_adults")
RANK_COLUMNS = (ID, *FIXED_FIELDS, *FIELDS)


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")
    return int(value)


def _checked_table(data, columns):
    """Whitelist columns and validate IDs and finite ranking inputs."""
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique:
        raise ValueError("Expected a DataFrame with unique columns.")
    if not set(columns).issubset(data.columns) or data.empty:
        raise ValueError("Missing required columns or empty population.")
    out = data.loc[:, list(columns)].copy(deep=True)
    ids = out[ID]
    if (not pd.api.types.is_integer_dtype(ids.dtype)
            or ids.isna().any() or not ids.is_unique or (ids < 0).any()):
        raise ValueError("Household IDs must be unique, non-null, non-negative integers.")
    for col in columns:
        if col == ID:
            continue
        if (not pd.api.types.is_numeric_dtype(out[col])
                or pd.api.types.is_bool_dtype(out[col])
                or pd.api.types.is_complex_dtype(out[col])):
            raise ValueError(f"{col} must contain real numeric values.")
        values = out[col].to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(values).all():
            raise ValueError(f"{col} must be finite.")
        if col in FIELDS:
            # Allow fractional corrections even when estimates are integers.
            out[col] = values
    return out.sort_values(ID).reset_index(drop=True)


def _ids(values):
    if isinstance(values, (str, bytes)):
        raise ValueError("Supply an iterable of integer household IDs.")
    try:
        ids = [_integer(x, ID, minimum=0) for x in values]
    except TypeError as exc:
        raise ValueError("Supply an iterable of integer household IDs.") from exc
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate household IDs in request.")
    return ids


def _rank(data, capacity):
    ranked = rank_data(data)
    if not np.isfinite(ranked["score"].to_numpy(dtype=float)).all():
        raise ValueError("Ranking produced non-finite scores.")
    return tuple(int(x) for x in ranked.head(capacity)[ID])


class PerfectVerificationOracle:
    """Reference field lookup; controlled by the experiment, never the policy."""

    def __init__(self, reference):
        self._truth = _checked_table(reference, (ID, *FIELDS)).set_index(ID)

    def matches_population(self, ids):
        return set(ids) == set(self._truth.index)

    def reveal(self, requested_ids):
        """Return copies of just the two verified fields for requested IDs."""
        ids = _ids(requested_ids)
        if not set(ids).issubset(self._truth.index):
            raise ValueError("Unknown household ID.")
        return self._truth.loc[ids, list(FIELDS)].reset_index().copy(deep=True)


class VerificationSession:
    """Independent verification run with positive integer costs, default one.

    A successful query replaces both target fields, spends its cost once,
    and retains all other ranking features. Rejected batches change nothing.
    """

    def __init__(self, estimates, oracle, capacity, budget, costs=None):
        initial = _checked_table(estimates, RANK_COLUMNS)
        self._capacity = _integer(capacity, "capacity", minimum=1)
        if self._capacity > len(initial):
            raise ValueError("Capacity exceeds population size.")
        self._budget = _integer(budget, "budget")
        self._current = initial.set_index(ID).copy(deep=True)
        self._oracle = oracle
        ids = list(initial[ID])
        if not oracle.matches_population(ids):
            raise ValueError("Oracle and estimate populations differ.")
        if costs is None:
            self._costs = dict.fromkeys(ids, 1)
        else:
            cost_ids = _ids(costs.keys())
            if set(cost_ids) != set(ids):
                raise ValueError("Costs must cover exactly the population.")
            self._costs = {
                i: _integer(costs[i], "cost", minimum=1) for i in cost_ids
            }
        self._verified = set()
        self._spent = 0
        self._history = []
        self._initial_selection = _rank(initial, self._capacity)

    @property
    def capacity(self):
        return self._capacity

    @property
    def budget(self):
        return self._budget

    @property
    def spent(self):
        return self._spent

    @property
    def remaining(self):
        return self._budget - self._spent

    @property
    def verified_ids(self):
        return frozenset(self._verified)

    def snapshot(self):
        """Policy-visible state; never includes unqueried reference values."""
        data = self._current.reset_index().copy(deep=True)
        data["verified"] = data[ID].isin(self._verified)
        data["verification_cost"] = data[ID].map(self._costs)
        return data

    def selection(self):
        """Rule P: original deterministic ranking after paid corrections."""
        return _rank(self._current.reset_index(), self._capacity)

    def initial_selection(self):
        return self._initial_selection

    def history(self):
        """Ordered paid IDs and costs; no reference outcomes."""
        return pd.DataFrame(self._history, columns=[ID, "cost"])

    def verify(self, requested_ids):
        """Atomically pay for a batch, then reveal and replace its two fields."""
        ids = _ids(requested_ids)
        if not ids:
            return
        if not set(ids).issubset(self._costs):
            raise ValueError("Unknown household ID.")
        if self._verified.intersection(ids):
            raise ValueError("Household already verified.")
        total = sum(self._costs[i] for i in ids)
        if total > self.remaining:
            raise ValueError("Verification budget exceeded.")

        # Only after preflight checks is the oracle invoked.
        revealed = _checked_table(
            self._oracle.reveal(ids), (ID, *FIELDS)
        ).set_index(ID)
        if set(revealed.index) != set(ids):
            raise ValueError("Oracle returned unexpected households.")
        # Align values by ID and field, not incoming row order.
        values = revealed.loc[ids, list(FIELDS)].to_numpy()
        self._current.loc[ids, list(FIELDS)] = values
        self._verified.update(ids)
        self._spent += total
        self._history.extend((i, self._costs[i]) for i in ids)


def evaluate_verification(session, reference):
    """Offline evaluator only. Never provide these metrics to acquisition."""
    truth = _checked_table(reference, RANK_COLUMNS)
    state = session.snapshot()
    if set(truth[ID]) != set(state[ID]):
        raise ValueError("Reference population mismatch.")
    k = session.capacity
    target = set(_rank(truth, k))
    before = set(session.initial_selection())
    after = set(session.selection())
    start_correct = len(before & target)
    end_correct = len(after & target)
    return {
        "capacity": k,
        "budget": session.budget,
        "spent": session.spent,
        "verified_households": len(session.verified_ids),
        "initial_correct": start_correct,
        "final_correct": end_correct,
        "initial_recovery_pct": 100 * start_correct / k,
        "final_recovery_pct": 100 * end_correct / k,
        "recovery_gain_pp": 100 * (end_correct - start_correct) / k,
        "initial_wrong_slots": k - start_correct,
        "final_wrong_slots": k - end_correct,
        "net_slots_recovered": end_correct - start_correct,
        "selection_swaps": len(before - after),
        "initial_loss": (k - start_correct) / k,
        "final_loss": (k - end_correct) / k,
    }
