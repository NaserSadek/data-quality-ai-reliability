"""V6.1 verification invariants and a counterexample to monotonicity."""
import unittest

import numpy as np
import pandas as pd

from src.ranking import rank_data
from src.verification import (
    PerfectVerificationOracle, VerificationSession, evaluate_verification,
    FIELDS, ID, RANK_COLUMNS,
)


def fixture():
    estimated = pd.DataFrame({
        ID: [2, 1, 3],
        "reported_size": [1, 1, 1],
        "children": [0, 0, 0],
        "older_adults": [0, 0, 0],
        "income": [120, 100, 300],
        "housing_cost": [100, 100, 100],
    })
    truth = estimated.copy()
    truth["income"] = [160.0, 140.0, 310.5]
    truth["housing_cost"] = [100.0, 100.0, 105.25]
    return estimated, truth


class RecordingOracle(PerfectVerificationOracle):
    def __init__(self, reference):
        super().__init__(reference)
        self.calls = []

    def reveal(self, requested_ids):
        self.calls.append(tuple(requested_ids))
        # Emphasise that the controller aligns field values by household ID.
        return super().reveal(requested_ids).iloc[::-1]


class TestVerification(unittest.TestCase):
    def setUp(self):
        self.est, self.truth = fixture()
        self.oracle = RecordingOracle(self.truth)

    def session(self, budget=3, capacity=1, costs=None):
        return VerificationSession(self.est, self.oracle, capacity, budget, costs)

    def test_zero_budget(self):
        session = self.session(budget=0)
        session.verify([])
        self.assertEqual(session.selection(), (1,))
        self.assertEqual(session.spent, 0)
        self.assertEqual(self.oracle.calls, [])
        m = evaluate_verification(session, self.truth)
        self.assertEqual(m["recovery_gain_pp"], 0)

    def test_full_verification(self):
        session = self.session(capacity=2)
        session.verify([3, 1, 2])
        actual = session.snapshot().set_index(ID)
        expected = self.truth.set_index(ID)
        pd.testing.assert_frame_equal(
            actual[list(FIELDS)].sort_index(),
            expected[list(FIELDS)].sort_index(),
        )
        self.assertEqual(session.remaining, 0)
        self.assertEqual(session.spent, 3)
        self.assertEqual(evaluate_verification(session, self.truth)["final_recovery_pct"], 100)

    def test_perfect_partial_correction_can_harm(self):
        session = self.session()
        session.verify([1])
        self.assertEqual(session.selection(), (2,))
        result = evaluate_verification(session, self.truth)
        self.assertEqual(result["initial_correct"], 1)
        self.assertEqual(result["final_correct"], 0)
        self.assertEqual(result["recovery_gain_pp"], -100)
        session.verify([2])
        self.assertEqual(session.selection(), (1,))
        self.assertEqual(evaluate_verification(session, self.truth)["final_recovery_pct"], 100)

    def test_use_original_ranking_and_capacity(self):
        session = self.session(capacity=2)
        session.verify([1])
        expected = tuple(rank_data(session.snapshot()).head(2)[ID])
        self.assertEqual(session.selection(), expected)
        self.assertEqual(len(set(session.selection())), 2)

    def test_deterministic_ties(self):
        self.est["income"] = 100
        self.est["housing_cost"] = 100
        self.assertEqual(self.session(capacity=2).selection(), (1, 2))

    def test_budget_rejection_is_atomic(self):
        session = self.session(budget=1)
        before = session.snapshot()
        with self.assertRaises(ValueError):
            session.verify([1, 2])
        pd.testing.assert_frame_equal(session.snapshot(), before)
        self.assertEqual(session.spent, 0)
        self.assertEqual(self.oracle.calls, [])

    def test_repeated_query_is_atomic(self):
        session = self.session()
        session.verify([1])
        before = session.snapshot()
        with self.assertRaises(ValueError):
            session.verify([2, 1])
        pd.testing.assert_frame_equal(session.snapshot(), before)
        self.assertEqual(session.spent, 1)
        self.assertEqual(self.oracle.calls, [(1,)])

    def test_unknown_and_duplicate_ids_rejected(self):
        session = self.session()
        for ids in ([1, 999], [1, 1], [True], [1.0], ["1"], [-1]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                session.verify(ids)
        self.assertEqual(self.oracle.calls, [])
        self.assertEqual(session.spent, 0)

    def test_positive_integer_costs_and_actual_spending(self):
        session = self.session(budget=3, costs={1: 2, 2: 1, 3: 4})
        session.verify([1])
        self.assertEqual(session.remaining, 1)
        with self.assertRaises(ValueError):
            session.verify([3])
        session.verify([2])
        self.assertEqual(session.spent, 3)
        self.assertEqual(session.history().to_dict("records"), [
            {ID: 1, "cost": 2}, {ID: 2, "cost": 1},
        ])

    def test_invalid_configurations(self):
        for kwargs in (
            {"capacity": 0}, {"capacity": 4}, {"capacity": True},
            {"budget": -1}, {"budget": 1.5}, {"budget": False},
            {"costs": {1: 0, 2: 1, 3: 1}},
            {"costs": {1: 1, 2: 1}},
            {"costs": {1: 1, 2: 1, 3: 1, 4: 1}},
            {"costs": {1: 1.5, 2: 1, 3: 1}},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.session(**kwargs)

    def test_population_and_invalid_values(self):
        for malformed in (
            pd.concat([self.est, self.est.iloc[:1]]),
            self.est.assign(household_id=[1.0, 2.0, 3.0]),
            self.est.assign(household_id=[1, -2, 3]),
            self.est.assign(income=np.nan),
            self.est.assign(housing_cost=np.inf),
            self.est.drop(columns=["income"]),
            self.est.iloc[:2],
        ):
            with self.subTest(), self.assertRaises(ValueError):
                VerificationSession(malformed, self.oracle, 1, 1)
        with self.assertRaises(ValueError):
            evaluate_verification(self.session(), self.truth.iloc[:2])

    def test_only_queried_rows_and_fields_change(self):
        session = self.session()
        before = session.snapshot().set_index(ID)
        session.verify([3])
        after = session.snapshot().set_index(ID)
        pd.testing.assert_frame_equal(
            after.loc[[1, 2]], before.loc[[1, 2]]
        )
        pd.testing.assert_frame_equal(
            after.drop(columns=[*FIELDS, "verified"]),
            before.drop(columns=[*FIELDS, "verified"]),
        )
        self.assertEqual(after.loc[3, "income"], 310.5)
        self.assertEqual(after.loc[3, "housing_cost"], 105.25)
        self.assertEqual(self.oracle.calls, [(3,)])

    def test_policy_view_whitelist(self):
        self.est["reference_selected"] = True
        self.est["reference_value"] = -999
        self.est["decision_error"] = False
        session = self.session()
        self.assertEqual(
            list(session.snapshot().columns),
            [*RANK_COLUMNS, "verified", "verification_cost"],
        )
        self.assertEqual(session.snapshot()["verified"].sum(), 0)

    def test_copies_and_independent_sessions(self):
        a = self.session()
        b = self.session()
        est_before, truth_before = self.est.copy(), self.truth.copy()
        view = a.snapshot()
        view.loc[:, "income"] = 9999
        revealed = self.oracle.reveal([1])
        revealed.loc[:, "income"] = -999
        a.verify([1])
        self.assertEqual(a.snapshot().set_index(ID).loc[1, "income"], 140)
        self.assertEqual(b.snapshot().set_index(ID).loc[1, "income"], 100)
        pd.testing.assert_frame_equal(self.est, est_before)
        pd.testing.assert_frame_equal(self.truth, truth_before)

    def test_unqueried_truth_cannot_change_policy_view(self):
        another_truth = self.truth.copy()
        another_truth.loc[another_truth[ID].eq(2), "income"] = 3500
        a = self.session()
        b = VerificationSession(
            self.est, PerfectVerificationOracle(another_truth), 1, 3
        )
        pd.testing.assert_frame_equal(a.snapshot(), b.snapshot())
        a.verify([1])
        b.verify([1])
        pd.testing.assert_frame_equal(a.snapshot(), b.snapshot())
        self.assertEqual(a.selection(), b.selection())

    def test_good_correction_and_loss_identity(self):
        self.est.loc[self.est[ID].eq(1), "income"] = 200
        session = self.session()
        self.assertEqual(session.selection(), (2,))
        session.verify([1, 2])
        m = evaluate_verification(session, self.truth)
        self.assertEqual(m["net_slots_recovered"], 1)
        self.assertEqual(m["recovery_gain_pp"], 100)
        self.assertEqual(m["initial_loss"], 1)
        self.assertEqual(m["final_loss"], 0)

    def test_full_does_not_repair_unverified_features(self):
        self.est.loc[self.est[ID].eq(2), "children"] = 4
        session = self.session()
        session.verify([1, 2, 3])
        self.assertEqual(evaluate_verification(session, self.truth)["final_recovery_pct"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
