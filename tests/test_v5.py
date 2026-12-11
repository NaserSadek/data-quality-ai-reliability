
"""
Automated Tests for Version 5
Uncertainty Quantification and Decision Reliability
"""

import unittest

import numpy as np
import pandas as pd

from src.data_generator import generate_data
from src.database import build_reference_dataset
from src.advanced_corruption import generate_advanced_data
from src.reliability import learn_source_weights
from src.ranking import rank_data

from src.uncertainty import (
    split_population,
    prepare_estimates,
    conformal_quantile,
    calibrate_intervals,
    predict_intervals,
    evaluate_intervals,
    FIELDS
)

from src.monte_carlo import (
    build_residual_pools,
    simulate_decisions,
    evaluate_simulations
)

from src.decision_risk import (
    attach_decision_truth,
    evaluate_calibration,
    analyse_risk_groups,
    evaluate_review_budgets
)


class TestVersion5(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.n = 4000
        cls.n_simulations = 40

        households, members = generate_data(
            n_households=cls.n,
            seed=42
        )

        cls.reference = build_reference_dataset(
            households,
            members
        )

        _, observations, _ = generate_advanced_data(
            cls.reference
        )

        cls.training, cls.calibration, cls.test = (
            split_population(cls.reference)
        )

        cls.capacity = int(len(cls.test) * 0.10)

        train_obs = observations[
            observations.household_id.isin(
                cls.training.household_id
            )
        ]

        calibration_obs = observations[
            observations.household_id.isin(
                cls.calibration.household_id
            )
        ]

        test_obs = observations[
            observations.household_id.isin(
                cls.test.household_id
            )
        ]

        cls.reliability = learn_source_weights(
            train_obs,
            cls.training
        )

        cls.calibration_estimates = prepare_estimates(
            calibration_obs,
            cls.calibration.drop(columns=FIELDS),
            cls.training,
            cls.reliability
        )

        cls.features = cls.test.drop(
            columns=FIELDS
        )

        cls.test_estimates = prepare_estimates(
            test_obs,
            cls.features,
            cls.training,
            cls.reliability
        )

        cls.widths = calibrate_intervals(
            cls.calibration_estimates,
            cls.calibration
        )

        cls.intervals = predict_intervals(
            cls.test_estimates,
            cls.widths
        )

        cls.pools, cls.global_pool = (
            build_residual_pools(
                cls.calibration_estimates,
                cls.calibration
            )
        )

        cls.simulation = simulate_decisions(
            cls.test_estimates,
            cls.features,
            cls.pools,
            cls.global_pool,
            cls.capacity,
            n_simulations=cls.n_simulations,
            seed=2031
        )

        cls.evaluated = attach_decision_truth(
            cls.simulation,
            cls.test,
            cls.capacity
        )

    def test_01_population_split(self):

        train_ids = set(self.training.household_id)
        cal_ids = set(self.calibration.household_id)
        test_ids = set(self.test.household_id)

        self.assertTrue(train_ids.isdisjoint(cal_ids))
        self.assertTrue(train_ids.isdisjoint(test_ids))
        self.assertTrue(cal_ids.isdisjoint(test_ids))

        self.assertEqual(len(train_ids), 200)
        self.assertEqual(len(cal_ids), 400)
        self.assertEqual(len(test_ids), 3400)

        self.assertEqual(
            len(train_ids | cal_ids | test_ids),
            self.n
        )

    def test_02_no_target_leakage(self):

        for field in FIELDS:

            self.assertNotIn(
                field,
                self.features.columns
            )

        self.assertNotIn(
            "reference_value",
            self.test_estimates.columns
        )

        self.assertNotIn(
            "reference_value",
            self.intervals.columns
        )

        self.assertEqual(
            len(self.test_estimates),
            len(self.test) * 2
        )

    def test_03_conformal_quantile(self):

        errors = np.arange(1, 101)

        q = conformal_quantile(
            errors,
            alpha=0.10
        )

        self.assertEqual(q, 91.0)

        # Small calibration groups use a
        # conservative infinite-width fallback.

        small_group = np.array([1, 2, 3])

        self.assertTrue(
            np.isinf(
                conformal_quantile(small_group)
            )
        )

    def test_04_interval_validity(self):

        data = self.intervals

        self.assertTrue(
            data.lower_bound.ge(20).all()
        )

        self.assertTrue(
            data.upper_bound.le(3500).all()
        )

        self.assertTrue(
            (
                data.lower_bound <= data.estimate
            ).all()
        )

        self.assertTrue(
            (
                data.upper_bound >= data.estimate
            ).all()
        )

        self.assertTrue(
            data.interval_width.ge(0).all()
        )

    def test_05_interval_evaluation(self):

        overall, summary = evaluate_intervals(
            self.intervals,
            self.test
        )

        self.assertTrue(
            overall.coverage_pct.between(
                0, 100
            ).all()
        )

        self.assertEqual(
            summary.test_count.sum(),
            len(self.test) * 2
        )

    def test_06_residual_pools(self):

        self.assertEqual(
            self.global_pool.shape,
            (len(self.calibration), 2)
        )

        self.assertTrue(
            np.isfinite(self.global_pool).all()
        )

        for pool in self.pools.values():

            self.assertGreaterEqual(
                len(pool),
                30
            )

            self.assertEqual(
                pool.shape[1],
                2
            )

    def test_07_simulation_capacity(self):

        data = self.simulation

        self.assertEqual(
            data.selection_count.sum(),
            self.capacity * self.n_simulations
        )

        self.assertAlmostEqual(
            data.selection_probability.sum(),
            self.capacity
        )

        self.assertEqual(
            data.point_selected.sum(),
            self.capacity
        )

        self.assertTrue(
            data.selection_probability.between(
                0, 1
            ).all()
        )

        np.testing.assert_allclose(
            data.selection_probability,
            data.selection_count / self.n_simulations
        )

    def test_08_simulation_reproducibility(self):

        repeated = simulate_decisions(
            self.test_estimates,
            self.features,
            self.pools,
            self.global_pool,
            self.capacity,
            n_simulations=self.n_simulations,
            seed=2031
        )

        pd.testing.assert_frame_equal(
            self.simulation,
            repeated
        )

    def test_09_decision_uncertainty(self):

        data = self.simulation

        self.assertTrue(
            data.decision_entropy.between(
                0, 1
            ).all()
        )

        self.assertTrue(
            data.reversal_probability.between(
                0, 1
            ).all()
        )

        expected_reversal = np.where(
            data.point_selected,
            1 - data.selection_probability,
            data.selection_probability
        )

        np.testing.assert_allclose(
            data.reversal_probability,
            expected_reversal
        )

        deterministic = (
            data.selection_probability.eq(0)
            | data.selection_probability.eq(1)
        )

        self.assertTrue(
            data.loc[
                deterministic,
                "decision_entropy"
            ].eq(0).all()
        )

    def test_10_probability_calibration(self):

        calibration, metrics = evaluate_calibration(
            self.evaluated
        )

        self.assertEqual(
            calibration.households.sum(),
            len(self.test)
        )

        self.assertTrue(
            0 <= metrics["brier_score"] <= 1
        )

        self.assertTrue(
            0 <= metrics["expected_calibration_error"] <= 1
        )

        self.assertAlmostEqual(
            metrics["reference_selection_rate"],
            self.capacity / len(self.test)
        )

        summary = evaluate_simulations(
            self.simulation,
            self.test,
            self.capacity,
            n_simulations=self.n_simulations
        )

        self.assertEqual(
            summary["simulations"],
            self.n_simulations
        )

        self.assertAlmostEqual(
            summary["brier_score"],
            metrics["brier_score"]
        )

    def test_11_risk_group_consistency(self):

        groups = analyse_risk_groups(
            self.evaluated
        )

        self.assertEqual(
            groups.households.sum(),
            len(self.test)
        )

        self.assertEqual(
            groups.decision_errors.sum(),
            self.evaluated.decision_error.sum()
        )

        self.assertTrue(
            groups.error_rate_pct.between(
                0, 100
            ).all()
        )

    def test_12_review_budget_evaluation(self):

        reviews = evaluate_review_budgets(
            self.evaluated,
            self.capacity,
            budgets=[50, 100, 200]
        )

        self.assertEqual(
            len(reviews),
            12
        )

        self.assertTrue(
            (
                reviews.errors_found
                <= reviews.budget
            ).all()
        )

        self.assertTrue(
            reviews.error_capture_pct.between(
                0, 100
            ).all()
        )

        self.assertTrue(
            reviews.review_precision_pct.between(
                0, 100
            ).all()
        )

        total_errors = (
            self.evaluated.decision_error.sum()
        )

        random = reviews[
            reviews.method.eq("random_expected")
        ]

        np.testing.assert_allclose(
            random.errors_found,
            random.budget
            * total_errors
            / len(self.test)
        )

        # Larger review budgets must not
        # decrease the number of detected errors.

        for _, group in reviews.groupby("method"):

            ordered = group.sort_values("budget")

            self.assertTrue(
                ordered.errors_found
                .is_monotonic_increasing
            )


if __name__ == "__main__":

    unittest.main(verbosity=2)
