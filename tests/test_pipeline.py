
"""
Automated Pipeline Tests
Trustworthy AI Decision Support System
"""

import unittest
import pandas as pd

from src.data_generator import generate_data

from src.database import (
    validate_relationships,
    build_reference_dataset
)

from src.corruption import (
    corrupt_data,
    audit_data
)

from src.validation import (
    validate_data,
    median_imputation,
    check_data
)

from src.imputation import ml_imputation

from src.ranking import (
    rank_data,
    select_households
)

from src.evaluation import evaluate_ranking

from src.review import (
    build_review_queue,
    evaluate_review,
    regional_audit
)


class TestPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.n = 2000
        cls.capacity = 200

        cls.households, cls.members = generate_data(
            n_households=cls.n,
            seed=42
        )

        cls.reference = build_reference_dataset(
            cls.households,
            cls.members
        )

        cls.raw = corrupt_data(cls.reference)

        cls.validated = validate_data(cls.raw)

        cls.median = median_imputation(
            cls.validated
        )

        cls.ml = ml_imputation(
            cls.validated
        )

    def test_01_data_generation(self):

        self.assertEqual(
            len(self.households),
            self.n
        )

        self.assertTrue(
            self.households.household_id.is_unique
        )

        self.assertEqual(
            self.households.reported_size.sum(),
            len(self.members)
        )

    def test_02_reproducibility(self):

        households, members = generate_data(
            n_households=self.n,
            seed=42
        )

        pd.testing.assert_frame_equal(
            households,
            self.households
        )

        pd.testing.assert_frame_equal(
            members,
            self.members
        )

    def test_03_database_integrity(self):

        self.assertTrue(
            validate_relationships(
                self.households,
                self.members
            )
        )

        self.assertEqual(
            len(self.reference),
            self.n
        )

    def test_04_invalid_foreign_key(self):

        invalid = self.members.copy()

        invalid.loc[0, "household_id"] = -1

        with self.assertRaises(ValueError):

            validate_relationships(
                self.households,
                invalid
            )

    def test_05_data_corruption(self):

        report = audit_data(self.raw)

        self.assertEqual(
            report["duplicate_rows"],
            int(self.n * 0.05)
        )

        self.assertGreater(
            report["missing_income"],
            0
        )

        self.assertGreater(
            report["invalid_income"],
            0
        )

    def test_06_validation(self):

        self.assertEqual(
            len(self.validated),
            self.n
        )

        self.assertTrue(
            self.validated.household_id.is_unique
        )

        self.assertTrue(
            (
                self.validated.reported_size
                == self.validated.actual_size
            ).all()
        )

    def test_07_median_imputation(self):

        self.assertTrue(
            check_data(self.median, self.n)
        )

    def test_08_machine_learning(self):

        self.assertTrue(
            check_data(self.ml, self.n)
        )

        observed = self.validated.income.notna()

        pd.testing.assert_series_equal(
            self.ml.loc[observed, "income"],
            self.validated.loc[observed, "income"]
        )

    def test_09_ranking(self):

        ranked = rank_data(self.ml)

        self.assertTrue(
            ranked.score.is_monotonic_decreasing
        )

        self.assertEqual(
            ranked["rank"].iloc[0],
            1
        )

        self.assertEqual(
            ranked["rank"].iloc[-1],
            self.n
        )

    def test_10_selection_capacity(self):

        selected = select_households(
            self.ml,
            self.capacity
        )

        self.assertEqual(
            len(selected),
            self.capacity
        )

        self.assertTrue(
            selected.household_id.is_unique
        )

    def test_11_reference_evaluation(self):

        metrics = evaluate_ranking(
            self.reference,
            self.reference,
            self.capacity
        )

        self.assertEqual(
            metrics["recovery_pct"],
            100.0
        )

        self.assertEqual(
            metrics["wrong_slots"],
            0
        )

        self.assertEqual(
            metrics["rank_mae"],
            0
        )

    def test_12_evaluation_metrics(self):

        metrics = evaluate_ranking(
            self.ml,
            self.reference,
            self.capacity
        )

        self.assertGreaterEqual(
            metrics["recovery_pct"],
            0
        )

        self.assertLessEqual(
            metrics["recovery_pct"],
            100
        )

        self.assertEqual(
            metrics["correct_selections"]
            + metrics["wrong_slots"],
            self.capacity
        )

    def test_13_human_review(self):

        ranked, queue = build_review_queue(
            self.ml,
            self.capacity
        )

        self.assertTrue(
            queue.needs_review.all()
        )

        self.assertEqual(
            len(queue),
            ranked.needs_review.sum()
        )

        report = evaluate_review(
            ranked,
            self.reference,
            self.capacity
        )

        self.assertEqual(
            report["flagged_decision_errors"]
            + report["unflagged_decision_errors"],
            report["total_decision_errors"]
        )

    def test_14_regional_audit(self):

        ranked, queue = build_review_queue(
            self.ml,
            self.capacity
        )

        regional = regional_audit(
            ranked,
            self.reference,
            self.capacity
        )

        self.assertEqual(
            regional.reference_households.sum(),
            self.capacity
        )

        self.assertTrue(
            regional.recovery_pct.between(
                0, 100
            ).all()
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
