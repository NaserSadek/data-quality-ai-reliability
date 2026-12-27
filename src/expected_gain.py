"""Static one-query acquisition under a perfect two-field oracle."""
from numbers import Integral
import numpy as np
import pandas as pd
from src.monte_carlo import reshape_estimates
from src.ranking import rank_data
from src.verification import ID, FIXED_FIELDS, FIELDS


def swap_delta(ids, point, world, k, order=None):
    """Signed correct-slot gain for each possible single verification.

    Vectors are aligned by row. order, when supplied internally, is the
    cached point ranking. Each replacement uses its own world's target.
    """
    if order is None:
        order = np.lexsort((ids, -point))
    target = np.zeros(len(ids), dtype=np.int8)
    target[np.lexsort((ids, -world))[:k]] = 1
    if k == len(ids):
        return target, np.zeros_like(target)
    inside = np.zeros(len(ids), dtype=bool)
    inside[order[:k]] = True
    # An incumbent competes with rank k+1, an outsider with rank k.
    rival = np.where(inside, order[k], order[k-1])
    wins = (world > point[rival]) | ((world == point[rival]) & (ids < ids[rival]))
    change = np.where(inside, target[rival]-target, target-target[rival])
    return target, np.where(inside != wins, change, 0)


def expected_gain(features, estimates, pools, global_pool, k, draws, seed):
    """Stream the V5 paired-residual worlds without accessing test truth."""
    if set(FIELDS).intersection(features):
        raise ValueError("Remove test targets from features.")
    frame = features[[ID, *FIXED_FIELDS]].merge(
        reshape_estimates(estimates), on=ID, how="left", validate="one_to_one"
    ).sort_values(ID).reset_index(drop=True)
    n = len(frame)
    for x in (k, draws):
        if isinstance(x, bool) or not isinstance(x, Integral) or x < 1:
            raise ValueError("Positive integer capacity and draws required.")
    if k > n or not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Invalid capacity or incomplete observations.")
    ids = frame[ID].to_numpy()
    size = frame.reported_size.clip(lower=1).to_numpy()
    base = 2*size + 3*frame.children.to_numpy() + 1.5*frame.older_adults.to_numpy()
    values = frame[list(FIELDS)].to_numpy(dtype=float)
    point = rank_data(frame).sort_values(ID).score.to_numpy()
    order = np.lexsort((ids, -point))
    groups = []
    for key, index in frame.groupby(["income_sources", "housing_cost_sources"]).indices.items():
        pool = np.asarray(pools.get(key, global_pool), dtype=float)
        if pool.ndim != 2 or pool.shape[1] != 2 or not len(pool) or not np.isfinite(pool).all():
            raise ValueError("Invalid paired residual pool.")
        groups.append((index, pool))
    rng = np.random.default_rng(seed)
    counts = np.zeros((3, n), dtype=np.int64)
    errors = np.empty((n, 2))
    for _ in range(draws):
        for index, pool in groups:
            errors[index] = pool[rng.integers(0, len(pool), size=len(index))]
        income, housing = np.clip(values + errors, 20, 3500).T
        world = base - .045*income/size + .015*housing/size
        target, delta = swap_delta(ids, point, world, k, order)
        counts[0] += target
        counts[1] += delta > 0
        counts[2] += delta < 0
    return pd.DataFrame({ID: ids, "selection_probability": counts[0]/draws,
                         "benefit_probability": counts[1]/draws,
                         "harm_probability": counts[2]/draws,
                         "gain_slots": (counts[1]-counts[2])/draws})


def gain_order(scores):
    return tuple(scores.sort_values(["gain_slots", ID], ascending=[False, True])[ID])
