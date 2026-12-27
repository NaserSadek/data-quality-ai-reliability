import unittest
import numpy as np
import pandas as pd
from src.expected_gain import swap_delta, expected_gain, gain_order
from src.monte_carlo import simulate_decisions


class TestGain(unittest.TestCase):
    def test_against_exhaustive_reranking(self):
        rng = np.random.default_rng(63)
        for n in range(1, 14):
            ids = rng.permutation(n)
            for _ in range(10):
                p, w = rng.integers(-3, 4, size=(2, n))
                for k in range(1, n+1):
                    def top(x):
                        return set(sorted(range(n), key=lambda i: (-x[i], ids[i]))[:k])
                    target = top(w)
                    truth, delta = swap_delta(ids, p, w, k)
                    self.assertEqual(set(np.flatnonzero(truth)), target)
                    before = len(top(p) & target)
                    for i in range(n):
                        corrected = p.copy()
                        corrected[i] = w[i]
                        self.assertEqual(delta[i], len(top(corrected) & target)-before)

    def test_negative_gain(self):
        _, d = swap_delta(np.array([1,2]), np.array([10,9]), np.array([8,7]), 1)
        self.assertEqual(d.tolist(), [-1,0])

    def setUp(self):
        self.x = pd.DataFrame(dict(household_id=[1,2,3], reported_size=1, children=0, older_adults=0))
        self.e = pd.DataFrame(dict(household_id=[1,2,3]*2, field=["income"]*3+["housing_cost"]*3,
                                   estimate=[100,120,130,100,100,100], valid_sources=1))
        self.pool = np.array([[40.,0.], [-20.,30.], [0.,0.]])

    def run_gain(self):
        return expected_gain(self.x,self.e,{},self.pool,1,100,29)

    def test_matches_v5_draws(self):
        p = simulate_decisions(self.e,self.x,{},self.pool,1,100,29)
        np.testing.assert_array_equal(self.run_gain().selection_probability,p.selection_probability)

    def test_signed_gain(self):
        s = self.run_gain()
        np.testing.assert_allclose(s.gain_slots,s.benefit_probability-s.harm_probability)
        self.assertTrue((s.benefit_probability+s.harm_probability <= 1).all())

    def test_no_target_inputs(self):
        self.x["income"] = 5
        with self.assertRaises(ValueError):
            self.run_gain()

    def test_id_ties(self):
        self.assertEqual(gain_order(pd.DataFrame(dict(household_id=[3,2,1],gain_slots=[0,1,0]))),(2,1,3))

    def test_row_order(self):
        s = self.run_gain()
        self.x = self.x.iloc[::-1]
        self.e = self.e.iloc[::-1]
        pd.testing.assert_frame_equal(s,self.run_gain())

    def test_invalid_pool(self):
        self.pool = np.empty((0,2))
        with self.assertRaises(ValueError):
            self.run_gain()
