"""Tests for static queues, fair budget controls and world aggregation."""
import unittest

import numpy as np
import pandas as pd

from src.verification import PerfectVerificationOracle, VerificationSession, evaluate_verification
from src.verification_baselines import (
    METHODS, ReviewQueue, build_baseline_queues, run_budget_curve, summarise_baselines,
)


def fixture():
    point = pd.DataFrame({
        "household_id": [4, 1, 3, 2],
        "reported_size": [1] * 4, "children": [0] * 4, "older_adults": [0] * 4,
        "income": [160, 100, 140, 120], "housing_cost": [100] * 4,
    })
    truth = point.copy()
    truth["income"] = [160, 140, 100, 120]
    probabilities = pd.DataFrame({
        "household_id": [2, 4, 1, 3],
        "selection_probability": [.4, .1, .8, .7],
    })
    return point, truth, probabilities


class TestVerificationBaselines(unittest.TestCase):

    def setUp(self):
        self.point, self.truth, self.p = fixture()

    def queues(self, repeats=3):
        return build_baseline_queues(self.point, self.p, 2, 123, repeats)

    def test_methods_and_replicates(self):
        q = self.queues()
        self.assertEqual(set(x.method for x in q), set(METHODS))
        self.assertEqual(len(q), 7)
        self.assertEqual([x.replicate for x in q if x.method == "random"], [0, 1, 2])

    def test_known_order(self):
        q = {x.method: x.ids for x in self.queues()}
        self.assertEqual(q["threshold_distance"], (2, 1, 3, 4))
        self.assertEqual(q["entropy"], (2, 3, 1, 4))
        self.assertEqual(q["reversal"], (3, 2, 1, 4))
        self.assertEqual(q["no_review"], ())

    def test_ties_by_id(self):
        self.point["income"] = 100
        self.p["selection_probability"] = .5
        for queue in self.queues():
            if queue.method not in ("random", "no_review"):
                self.assertEqual(queue.ids, (1, 2, 3, 4))

    def test_random_reproducible_and_no_duplicates(self):
        self.assertEqual(self.queues(), self.queues())
        for q in self.queues(10):
            if q.method == "random":
                self.assertEqual(sorted(q.ids), [1, 2, 3, 4])

    def test_row_order_invariance(self):
        q = self.queues()
        other = build_baseline_queues(
            self.point.sample(frac=1, random_state=1),
            self.p.sample(frac=1, random_state=2), 2, 123, 3
        )
        self.assertEqual(q, other)

    def test_evaluation_labels_ignored(self):
        original = self.queues()
        self.point["reference_value"] = -9999
        self.p["reference_selected"] = [True, False, False, True]
        self.p["decision_error"] = True
        self.assertEqual(self.queues(), original)

    def test_invalid_probability_inputs(self):
        malformed = [
            self.p.iloc[:3], pd.concat([self.p, self.p.iloc[:1]]),
            self.p.assign(selection_probability=[.5, .5, .5, .6]),
            self.p.assign(selection_probability=[-.1, .5, .8, .8]),
            self.p.assign(selection_probability=np.nan),
            self.p.assign(selection_probability=[1, 1, 0, np.inf]),
        ]
        for bad in malformed:
            with self.subTest(), self.assertRaises(ValueError):
                build_baseline_queues(self.point, bad, 2, 123, 3)

    def test_budget_invariants_and_zero_budget(self):
        result = run_budget_curve(self.point, self.truth, 2, [0, 1, 2, 4], self.queues())
        self.assertEqual(len(result), 7 * 4)
        actual = result[result.method != "no_review"]
        np.testing.assert_array_equal(actual.spent, actual.budget)
        np.testing.assert_array_equal(actual.spent, actual.verified_households)
        self.assertTrue((result[result.budget == 0].recovery_gain_pp == 0).all())
        self.assertTrue((result[result.method == "no_review"].spent == 0).all())
        self.assertTrue((result[result.method == "no_review"].recovery_gain_pp == 0).all())

    def test_full_verification_matches_truth(self):
        result = run_budget_curve(self.point, self.truth, 2, [0, 4], self.queues())
        full = result[(result.budget == 4) & (result.method != "no_review")]
        self.assertTrue((full.final_recovery_pct == 100).all())
        self.assertTrue((full.final_wrong_slots == 0).all())

    def test_nested_prefix_equals_independent_session(self):
        queues = self.queues()
        curve = run_budget_curve(self.point, self.truth, 2, [0, 1, 2, 4], queues)
        for q in queues:
            for b in (1, 2, 4):
                session = VerificationSession(self.point, PerfectVerificationOracle(self.truth), 2, b)
                session.verify(q.ids[:b])
                expected = evaluate_verification(session, self.truth)
                row = curve[(curve.method == q.method) & (curve.replicate == q.replicate)
                            & (curve.budget == b)].iloc[0]
                self.assertEqual(row.final_correct, expected["final_correct"])
                self.assertEqual(row.spent, expected["spent"])

    def test_invalid_budgets_and_queues(self):
        for bad in ([1, 2], [0, 2, 1], [0, 1, 1], [0, 5], [0, -1], [0, True]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run_budget_curve(self.point, self.truth, 2, bad, self.queues())
        with self.assertRaises(ValueError):
            run_budget_curve(self.point, self.truth, 2, [0, 1],
                             [ReviewQueue("random", 0, (1, 1, 2, 3))])

    def test_flags_not_equivalent_to_recovery(self):
        # Same initial problem, but fixing erroneous B first makes no gain
        # if another incorrectly estimated competitor displaces it.
        p = pd.DataFrame({
            "household_id": [1, 2, 3], "reported_size": [1]*3,
            "children": [0]*3, "older_adults": [0]*3,
            "income": [140., 100., 120.], "housing_cost": [100.]*3,
        })
        t = p.copy()
        t["income"] = [100., 160., 170.]
        result = run_budget_curve(p, t, 1, [0, 1], [ReviewQueue("random", 0, (2, 1, 3))])
        row = result.iloc[-1]
        self.assertEqual(row.initial_errors_flagged, 1)
        self.assertEqual(row.net_slots_recovered, 0)

    def test_world_weighting_and_pairing(self):
        q = self.queues()
        raw1 = run_budget_curve(self.point, self.truth, 2, [0, 1], q)
        raw1["population_seed"] = 10
        raw2 = run_budget_curve(self.point, self.truth, 2, [0, 1], q)
        raw2["population_seed"] = 20
        raw = pd.concat([raw1, raw2], ignore_index=True)
        # Manipulate a fixture only to verify averaging, not a scientific result.
        mask = (raw.method == "random") & (raw.budget == 1)
        raw.loc[mask & (raw.population_seed == 10), "recovery_gain_pp"] = 10
        raw.loc[mask & (raw.population_seed == 20), "recovery_gain_pp"] = 30
        # Unequal replicate count across worlds must not reweight populations.
        raw = raw.drop(raw[mask & (raw.population_seed == 20)].index[:2])
        worlds, summary, paired = summarise_baselines(raw)
        row = summary[(summary.method == "random") & (summary.budget == 1)].iloc[0]
        self.assertEqual(row.worlds, 2)
        self.assertEqual(row.mean_gain_pp, 20)
        self.assertEqual(len(worlds), 2 * 5 * 2)
        pair = paired[(paired.population_seed == 20) & (paired.budget == 1)
                      & (paired.method == "no_review") & (paired.comparator == "random")].iloc[0]
        self.assertEqual(pair.paired_gain_difference_pp, -30)


if __name__ == "__main__":
    unittest.main(verbosity=2)
