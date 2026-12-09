
"""
Automated Tests for Version 4
Multi-source Data Quality and Provenance
"""

import unittest

import numpy as np
import pandas as pd

from src.data_generator import generate_data
from src.database import build_reference_dataset
from src.provenance import generate_source_data
from src.conflicts import detect_conflicts

from src.advanced_corruption import (
    generate_advanced_data
)

from src.resolution import resolve_conflicts

from src.reliability import (
    split_households,
    learn_source_weights,
    resolve_learned
)

from src.decision_impact import (
    build_decision_dataset,
    METHODS,
    FIELDS
)

from src.evaluation import evaluate_ranking


class TestVersion4(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.n = 2000

        households, members = generate_data(
            n_households=cls.n,
            seed=42
        )

        cls.reference = build_reference_dataset(
            households,
            members
        )

        cls.baseline, cls.advanced, cls.audit = (
            generate_advanced_data(cls.reference)
        )

        cls.calibration, cls.test = (
            split_households(cls.reference)
        )

        cls.calibration_obs = cls.advanced[
            cls.advanced.household_id.isin(
                cls.calibration.household_id
            )
        ]

        cls.test_obs = cls.advanced[
            cls.advanced.household_id.isin(
                cls.test.household_id
            )
        ]

        cls.reliability = learn_source_weights(
            cls.calibration_obs,
            cls.calibration
        )

        cls.resolved = resolve_learned(
            cls.test_obs,
            cls.reliability
        )

        cls.features = cls.test.drop(
            columns=FIELDS
        )

    def test_01_source_generation(self):

        self.assertEqual(
            len(self.baseline),
            self.n * 4
        )

        self.assertEqual(
            self.baseline.source.nunique(),
            3
        )

        self.assertEqual(
            self.baseline.household_id.nunique(),
            self.n
        )

    def test_02_provenance_integrity(self):

        data = self.baseline

        self.assertTrue(
            data.observation_id.is_unique
        )

        self.assertTrue(
            data.household_id.isin(
                self.reference.household_id
            ).all()
        )

        self.assertTrue(
            data.age_days.ge(0).all()
        )

        expected_age = (
            pd.Timestamp("2026-01-01")
            - data.recorded_at
        ).dt.days

        np.testing.assert_array_equal(
            data.age_days,
            expected_age
        )

        np.testing.assert_array_equal(
            data.is_missing,
            data.reported_value.isna()
        )

    def test_03_conflict_detection(self):

        examples = [
            [np.nan],
            [100],
            [100, 110],
            [100, 130],
            [100, 300]
        ]

        sources = [
            "registration",
            "field_survey",
            "partner_database"
        ]

        rows = []

        for household_id, values in enumerate(
            examples, start=1
        ):

            for i, value in enumerate(values):

                rows.append({
                    "observation_id": len(rows) + 1,
                    "household_id": household_id,
                    "field": "income",
                    "source": sources[i],
                    "reported_value": value
                })

        conflicts = detect_conflicts(
            pd.DataFrame(rows)
        ).set_index("household_id")

        expected = [
            "all_missing",
            "single_source",
            "low_disagreement",
            "moderate_conflict",
            "high_conflict"
        ]

        self.assertEqual(
            conflicts.conflict_level.tolist(),
            expected
        )

    def test_04_zero_advanced_corruption(self):

        baseline, advanced, audit = (
            generate_advanced_data(
                self.reference,
                drift_strength=0,
                shared_error_rate=0,
                mnar_rate=0
            )
        )

        pd.testing.assert_frame_equal(
            baseline,
            advanced
        )

    def test_05_advanced_corruption_integrity(self):

        self.assertEqual(
            len(self.baseline),
            len(self.advanced)
        )

        self.assertEqual(
            self.baseline.columns.tolist(),
            self.advanced.columns.tolist()
        )

        self.assertGreaterEqual(
            self.advanced.is_missing.sum(),
            self.baseline.is_missing.sum()
        )

        valid = self.advanced.reported_value.dropna()

        self.assertTrue(
            valid.between(20, 3500).all()
        )

        self.assertNotIn(
            "shared_bias",
            self.advanced.columns
        )

        self.assertNotIn(
            "annual_growth",
            self.advanced.columns
        )

    def test_06_conflict_resolution(self):

        resolved = resolve_conflicts(
            self.advanced
        )

        self.assertEqual(
            len(resolved),
            self.n * 2
        )

        self.assertFalse(
            resolved.duplicated(
                ["household_id", "field"]
            ).any()
        )

        all_missing = resolved.valid_sources.eq(0)

        single_source = resolved.valid_sources.eq(1)

        for method in METHODS[:5]:

            self.assertTrue(
                resolved.loc[
                    all_missing, method
                ].isna().all()
            )

            np.testing.assert_allclose(
                resolved.loc[single_source, method],
                resolved.loc[single_source, "latest"]
            )

    def test_07_calibration_split(self):

        calibration_ids = set(
            self.calibration.household_id
        )

        test_ids = set(
            self.test.household_id
        )

        self.assertTrue(
            calibration_ids.isdisjoint(test_ids)
        )

        self.assertEqual(
            len(calibration_ids) + len(test_ids),
            self.n
        )

        self.assertEqual(
            len(calibration_ids),
            100
        )

    def test_08_learned_weights(self):

        reliability = self.reliability

        self.assertEqual(
            len(reliability),
            6
        )

        self.assertTrue(
            reliability.learned_weight.gt(0).all()
        )

        weight_sums = reliability.groupby(
            "field"
        ).learned_weight.sum()

        np.testing.assert_allclose(
            weight_sums.to_numpy(),
            np.ones(len(weight_sums))
        )

    def test_09_decision_dataset(self):

        for method in METHODS:

            with self.subTest(method=method):

                data, missing = build_decision_dataset(
                    self.features,
                    self.resolved,
                    self.calibration,
                    method
                )

                self.assertEqual(
                    len(data),
                    len(self.test)
                )

                self.assertTrue(
                    data.household_id.is_unique
                )

                self.assertFalse(
                    data[FIELDS].isna().any().any()
                )

                for field in FIELDS:

                    self.assertNotIn(
                        field,
                        self.features.columns
                    )

                    self.assertTrue(
                        data[field]
                        .between(20, 3500)
                        .all()
                    )

                    self.assertEqual(
                        data[f"{field}_imputed"].sum(),
                        missing[field]
                    )

    def test_10_decision_evaluation(self):

        data, missing = build_decision_dataset(
            self.features,
            self.resolved,
            self.calibration,
            "learned_recency"
        )

        capacity = int(len(self.test) * 0.10)

        metrics = evaluate_ranking(
            data,
            self.test,
            capacity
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
            metrics["duplicate_slots"],
            0
        )

        self.assertEqual(
            metrics["correct_selections"]
            + metrics["false_negatives"],
            capacity
        )

        self.assertEqual(
            metrics["false_positives"],
            metrics["false_negatives"]
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
