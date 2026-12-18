import unittest

import numpy as np

from fidelity_resolution_lab.core import (adaptive_lambda_mse, advantage_mse,
                                          chunk_mse, crossover_rho,
                                          gradient_crossover_rho,
                                          gradient_error_components,
                                          gradient_mse, optimal_lambda,
                                          outcome_mse, overfit_critic,
                                          rho_from_sigma_e, sigma_e_from_rho)


class TestFidelity(unittest.TestCase):
    def test_sigma_e_roundtrip(self):
        for rho in (0.2, 0.5, 0.9):
            self.assertAlmostEqual(
                rho_from_sigma_e(sigma_e_from_rho(rho, 3.0), 3.0), rho)

    def test_perfect_critic_no_error(self):
        self.assertAlmostEqual(sigma_e_from_rho(1.0, 3.0), 0.0)

    def test_lambda0_iid_formula(self):
        # interior step: MSE = Var(e_{t+1} - e_t) = 2 sigma_e^2
        se = sigma_e_from_rho(0.8, 3.0)
        self.assertAlmostEqual(
            advantage_mse(0.0, 0.8, sigma_v=3.0, t=10), 2 * se**2, places=9)

    def test_lambda1_keeps_baseline_error(self):
        # GAE(1) at t: leak = remaining contributions + eps, plus e_t^2
        se = sigma_e_from_rho(0.8, 3.0)
        expect = (64 - 1 - 10) + 4.0 + se**2
        self.assertAlmostEqual(
            advantage_mse(1.0, 0.8, sigma_v=3.0, t=10), expect, places=9)

    def test_outcome_and_chunk_formulas(self):
        self.assertEqual(outcome_mse(), 67.0)
        self.assertEqual(chunk_mse(8), 7.0)

    def test_constant_error_cancels(self):
        iid = advantage_mse(0.0, 0.8, structure="iid")
        const = advantage_mse(0.0, 0.8, structure="constant")
        self.assertLess(const, 0.05 * iid)

    def test_temporal_persistence_helps_differencing(self):
        mses = [advantage_mse(0.0, 0.8, structure="ar1", phi=p)
                for p in (0.0, 0.5, 0.9, 0.99)]
        self.assertEqual(mses, sorted(mses, reverse=True))

    def test_optimal_lambda_coarsens_as_fidelity_drops(self):
        lams = [optimal_lambda(r)[0] for r in (0.99, 0.9, 0.7, 0.5, 0.3)]
        self.assertEqual(lams, sorted(lams))

    def test_below_crossover_fine_loses_to_outcome(self):
        cross = crossover_rho(0.0)
        self.assertLess(advantage_mse(0.0, cross + 0.05), outcome_mse())
        self.assertGreater(advantage_mse(0.0, cross - 0.05), outcome_mse())

    def test_mc_matches_analytic(self):
        rng = np.random.default_rng(3)
        reps, h, lam, rho = 40000, 64, 0.5, 0.8
        c = rng.normal(0, 1, (reps, h))
        eps = rng.normal(0, 2, reps)
        e = rng.normal(0, sigma_e_from_rho(rho, 3.0), (reps, h))
        delta = c.copy()
        delta[:, :-1] += e[:, 1:] - e[:, :-1]
        delta[:, -1] += eps - e[:, -1]
        ahat = np.empty_like(delta)
        acc = np.zeros(reps)
        for t in range(h - 1, -1, -1):
            acc = delta[:, t] + lam * acc
            ahat[:, t] = acc
        mc = float(np.mean((ahat - c) ** 2))
        self.assertAlmostEqual(mc, advantage_mse(lam, rho, sigma_v=3.0),
                               delta=0.04 * mc)


class TestBatchGradient(unittest.TestCase):
    def test_persistent_raises_crossover(self):
        rnd = gradient_crossover_rho(0.0, "random", reps=300)
        per = gradient_crossover_rho(0.0, "persistent", reps=300)
        self.assertGreater(per, rnd + 0.1)

    def test_no_score_sharing_no_persistence_penalty(self):
        rnd = gradient_crossover_rho(0.0, "random", score_share=0.0,
                                     reps=300)
        per = gradient_crossover_rho(0.0, "persistent", score_share=0.0,
                                     reps=300)
        self.assertAlmostEqual(rnd, per, delta=0.08)

    def test_bigger_batch_hurts_persistent_relative(self):
        small = gradient_crossover_rho(0.0, "persistent", n_batch=8,
                                       reps=300)
        big = gradient_crossover_rho(0.0, "persistent", n_batch=512,
                                     reps=300)
        self.assertGreater(big, small)

    def test_outcome_gradient_has_no_critic_term(self):
        _, b = gradient_error_components(0.0, "outcome", reps=50)
        self.assertTrue(np.all(b == 0))

    def test_gradient_mse_decreases_with_fidelity(self):
        mses = [gradient_mse(0.0, r, "random", reps=300)
                for r in (0.3, 0.6, 0.9)]
        self.assertEqual(mses, sorted(mses, reverse=True))


class TestExtensions(unittest.TestCase):
    def test_adaptive_lambda_beats_uniform(self):
        profile = np.linspace(0.95, 0.4, 64)  # critic degrades along traj
        adapt, uniform, lam_t = adaptive_lambda_mse(profile)
        self.assertLess(adapt, uniform)
        self.assertGreater(lam_t[56], lam_t[0])  # last step: lambda moot

    def test_overfit_critic_fresh_much_worse(self):
        r = overfit_critic(0.8)
        self.assertGreater(r["fresh_lam0_mse"], 5 * r["in_sample_lam0_mse"])
        self.assertGreater(r["fresh_apparent_sigma_e"],
                           2 * r["in_sample_apparent_sigma_e"])


if __name__ == "__main__":
    unittest.main()
