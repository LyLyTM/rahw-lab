import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rahw_lab.core import *  # noqa: E402

rng = random.Random(42)


def rand_candidates(k=4, m=12):
    return [{x for x in range(m) if rng.random() < 0.4} for _ in range(k)]


class TestCouplings(unittest.TestCase):
    def test_marginals_all_couplings(self):
        for _ in range(30):
            cands = rand_candidates()
            w = [rng.random() for _ in cands]
            w = [x / sum(w) for x in w]
            p = votes(cands, w, 12)
            for dist in (coupling_ct(p), coupling_selector(cands, w),
                         coupling_independent(p), coupling_wrapped(p),
                         coupling_wrapped_random_order(p, rng, 16),
                         coupling_mixture(coupling_ct(p),
                                          coupling_wrapped(p), 0.3)):
                self.assertAlmostEqual(sum(dist.values()), 1.0, places=9)
                for got, want in zip(marginals(dist, 12), p):
                    self.assertAlmostEqual(got, want, places=7)

    def test_expected_size_invariant(self):
        # Theorem 7(ii): E size = sum_k w_k |C_k| for every coupling
        for _ in range(30):
            cands = rand_candidates()
            widths = [rng.random() + 0.1 for _ in range(12)]
            w = uniform_weights(len(cands))
            p = votes(cands, w, 12)
            want = sum(wk * sum(widths[m] for m in c)
                       for wk, c in zip(w, cands))
            for dist in (coupling_ct(p), coupling_selector(cands, w),
                         coupling_wrapped(p)):
                self.assertAlmostEqual(exp_size(dist, widths), want, places=8)
            met = independent_metrics(p, widths)
            self.assertAlmostEqual(met["e_size"], want, places=8)

    def test_ct_empty_is_upper_bound(self):
        # Proposition 8: pi_empty(CT) = 1 - max p, wrapped = max(0, 1-sum p)
        for _ in range(50):
            p = [rng.random() for _ in range(9)]
            self.assertAlmostEqual(p_empty(coupling_ct(p)), 1 - max(p),
                                   places=9)
            self.assertAlmostEqual(p_empty(coupling_wrapped(p)),
                                   max(0.0, 1 - sum(p)), places=9)
            self.assertLessEqual(p_empty(coupling_independent(p)),
                                 p_empty(coupling_ct(p)) + 1e-12)

    def test_ct_nested_masks(self):
        p = [rng.random() for _ in range(10)]
        masks = sorted(coupling_ct(p), key=lambda m: bin(m).count("1"))
        for a, b in zip(masks, masks[1:]):
            self.assertEqual(a & b, a)  # chain under inclusion

    def test_anchored_never_empty_and_extra_size(self):
        # Proposition 11(ii): extra = (1 - vmax) * lambda(T)
        for _ in range(30):
            p = [rng.random() * 0.9 for _ in range(10)]
            widths = [1.0] * 10
            dist = coupling_anchored_ct(p)
            self.assertEqual(p_empty(dist), 0.0)
            vmax = max(p)
            t_size = sum(1 for x in p if x >= vmax - 1e-12)
            extra = exp_size(dist, widths) - exp_size(coupling_ct(p), widths)
            self.assertAlmostEqual(extra, (1 - vmax) * t_size, places=8)

    def test_independent_metrics_match_distribution(self):
        for _ in range(30):
            p = [rng.random() for _ in range(9)]
            widths = [rng.random() + 0.1 for _ in range(9)]
            scores = [abs(m - 4) for m in range(9)]
            dist = coupling_independent(p)
            met = independent_metrics(p, widths, scores)
            self.assertAlmostEqual(met["sd_size"], sd_size(dist, widths),
                                   places=9)
            self.assertAlmostEqual(met["p_empty"], p_empty(dist), places=9)
            self.assertAlmostEqual(
                met["e_nbd"],
                expected(dist, lambda m: boundary_changes(m, 9)), places=9)
            self.assertAlmostEqual(
                met["e_extent"],
                expected(dist, lambda m: extent(m, scores)), places=9)


class TestSubmodularOptimality(unittest.TestCase):
    def test_ct_matches_lp_for_submodular(self):
        losses = [lambda m: boundary_changes(m, 8),
                  lambda m: extent(m, [abs(i - 3.5) for i in range(8)]),
                  lambda m: math.sqrt(bin(m).count("1")),
                  lambda m: components(m, 8)]
        for psi in losses:
            self.assertTrue(is_submodular(psi, 8))
            for _ in range(10):
                p = [rng.random() for _ in range(8)]
                opt, dist = coupling_lp_optimum(p, psi)
                self.assertAlmostEqual(opt, expected(coupling_ct(p), psi),
                                       places=7)
                self.assertAlmostEqual(opt, lovasz(p, psi), places=7)
                for got, want in zip(marginals(dist, 8), p):
                    self.assertAlmostEqual(got, want, places=6)

    def test_ct_not_optimal_for_parity(self):
        psi = lambda m: bin(m).count("1") % 2  # noqa: E731
        self.assertFalse(is_submodular(psi, 8))
        for _ in range(10):
            p = [rng.random() for _ in range(8)]
            opt, _ = coupling_lp_optimum(p, psi)
            self.assertAlmostEqual(opt, 0.0, places=7)
            self.assertGreater(expected(coupling_ct(p), psi), 0.1)

    def test_prop10_price_of_nonemptiness(self):
        for _ in range(30):
            p = [rng.random() for _ in range(10)]
            m_star = max(range(10), key=lambda m: p[m])
            ct = coupling_ct(p)
            star_ct = expected(ct, lambda m: star_tv(m, m_star, 10))
            for dist in (coupling_wrapped(p), coupling_independent(p),
                         coupling_mixture(ct, coupling_wrapped(p), 0.4)):
                excess = expected(dist, lambda m: star_tv(m, m_star, 10)) \
                    - star_ct
                reduction = p_empty(ct) - p_empty(dist)
                self.assertGreaterEqual(excess + 1e-9, 2 * reduction)


class TestWeights(unittest.TestCase):
    def test_gibbs_limits(self):
        ell = [1.0, 2.0, 3.0]
        w_small = gibbs_weights(ell, 1e-9)
        for x in w_small:
            self.assertAlmostEqual(x, 1 / 3, places=6)
        w_big = gibbs_weights(ell, 1e6)
        self.assertAlmostEqual(w_big[0], 1.0, places=9)

    def test_oracle_inequality(self):
        # Proposition 3: excess <= log(K)/xi + 2 delta
        ell = [1.0, 1.2, 1.5, 2.0, 3.0]
        for xi in (0.5, 2.0, 13.0):
            for _ in range(200):
                delta = 0.05
                lhat = [e + rng.uniform(-delta, delta) for e in ell]
                w = gibbs_weights(lhat, xi)
                excess = sum(wi * e for wi, e in zip(w, ell)) - min(ell)
                self.assertLessEqual(
                    excess, math.log(len(ell)) / xi + 2 * delta + 1e-12)

    def test_stability_bound(self):
        # Proposition 5: ||w - w'||_1 <= xi ||lhat - lhat'||_inf
        ell = [1.0, 1.2, 1.5, 2.0, 3.0]
        for xi in (0.5, 2.0, 13.0, 50.0):
            for _ in range(200):
                lhat = [e + rng.gauss(0, 0.05) for e in ell]
                pert = [x + rng.uniform(-0.01, 0.01) for x in lhat]
                w, w2 = gibbs_weights(lhat, xi), gibbs_weights(pert, xi)
                l1 = sum(abs(a - b) for a, b in zip(w, w2))
                self.assertLessEqual(
                    l1, xi * max(abs(a - b) for a, b in zip(lhat, pert))
                    + 1e-12)

    def test_correctly_ordered_estimates_not_worse_than_prior(self):
        # Supplementary Prop. S1 quoted in the paper
        ell = [1.0, 1.5, 2.5, 4.0]
        lhat = [0.1, 5.0, 9.0, 100.0]  # biased but correctly ordered
        for xi in (0.01, 0.5, 5.0):
            w = gibbs_weights(lhat, xi)
            self.assertLessEqual(sum(wi * e for wi, e in zip(w, ell)),
                                 sum(ell) / len(ell) + 1e-12)


class TestCoverage(unittest.TestCase):
    def test_majority_worst_case_vs_ct(self):
        # K=4, alpha=0.1: vote(theta) = 1/2 w.p. 0.2, else 1
        # majority coverage 0.8 = 1-2a, CT coverage 0.9 = 1-a (exact)
        cov_maj = 0.8
        cov_ct = 0.5 * 0.2 + 1.0 * 0.8
        self.assertAlmostEqual(cov_maj, 1 - 2 * 0.1)
        self.assertAlmostEqual(cov_ct, 1 - 0.1)

    def test_dishonest_weights_break_coverage(self):
        # exact enumeration, K=5: miss -> tiny set; naive min coverage 0.9^5
        K, MM = 5, 15
        cov_naive = cov_honest = 0.0
        for state in range(1 << K):
            prob, cands, sizes = 1.0, [], []
            for k in range(K):
                if (state >> k) & 1:
                    prob *= 0.9
                    cands.append(set(range(10)))
                    sizes.append(10.0)
                else:
                    prob *= 0.1
                    cands.append({10 + k})
                    sizes.append(1.0)
            p = votes(cands, argmin_weights(sizes), MM)
            cov_naive += prob * coverage_of_dist(coupling_ct(p), 0)
            p = votes(cands, uniform_weights(K), MM)
            cov_honest += prob * coverage_of_dist(coupling_ct(p), 0)
        self.assertAlmostEqual(cov_naive, 0.9 ** K, places=9)
        self.assertAlmostEqual(cov_honest, 0.9, places=9)

    def test_gr_randomized_marginals_below_vote(self):
        cands = rand_candidates(k=5, m=12)
        dist = coupling_gr_randomized(cands, 12)
        p = votes(cands, uniform_weights(5), 12)
        for got, want in zip(marginals(dist, 12), p):
            self.assertLessEqual(got, want + 1e-12)


class TestRefinement(unittest.TestCase):
    def test_ct_invariant_under_splitting(self):
        p0 = [0.9, 0.7, 0.5, 0.3, 0.1]
        base = coupling_ct(p0)
        for s in (2, 4):
            p = [x for x in p0 for _ in range(s)]
            dist = coupling_ct(p)
            self.assertAlmostEqual(p_empty(dist), p_empty(base), places=12)
            self.assertAlmostEqual(
                exp_size(dist, [1.0 / s] * len(p)),
                exp_size(base, [1.0] * len(p0)), places=12)
            self.assertAlmostEqual(
                expected(dist, lambda m: boundary_changes(m, len(p))),
                expected(base, lambda m: boundary_changes(m, len(p0))),
                places=12)


if __name__ == "__main__":
    unittest.main()
