"""Benchmarks for rahw-lab: 15 tables, exact coupling distributions
(no Monte Carlo except Tables 7 and 15, seeded).  Run:
    python3 benchmarks/bench_rahw.py
"""

import math
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rahw_lab.core import *  # noqa: E402

rng = random.Random(20261219)


def head(n, title):
    print(f"\n== Table {n}: {title} ==")


def fmt(x, nd=3):
    return f"{x:.{nd}f}"


# ---------------------------------------------------------------- Table 1
head(1, "same marginals, different couplings (multi-component candidates)")
M = 24
widths = [1.0] * M
scores = [abs(m + 0.5 - 12) for m in range(M)]
# each candidate: central interval + two side pieces, shifted per candidate
cands = []
for k, half in enumerate((3, 4, 5, 6, 7)):
    c = set(range(12 - half + k, 12 + half + k)) | {2 + k, 20 - k}
    cands.append(c)
sizes1 = [float(len(c)) for c in cands]
for label, w in [("uniform", uniform_weights(5)),
                 ("gibbs k=5", gibbs_weights(sizes1, 5.0 / statistics.median(sizes1)))]:
    p = votes(cands, w, M)
    print(f"weights={label} vmax={max(p):.3f} sum p={sum(p):.3f}")
    dists = {
        "CT": coupling_ct(p),
        "selector": coupling_selector(cands, w),
        "wrapped": coupling_wrapped(p),
        "wrapped-rand-order": coupling_wrapped_random_order(p, rng, 128),
        "mix CT/wrapped .5": coupling_mixture(coupling_ct(p),
                                              coupling_wrapped(p), 0.5),
        "anchored CT+": coupling_anchored_ct(p),
    }
    print(f"{'coupling':22s} {'E size':>7s} {'SD':>6s} {'P empty':>8s} "
          f"{'E N_bd':>7s} {'E N_cc':>7s} {'E extent':>9s}")
    for name, d in dists.items():
        print(f"{name:22s} {exp_size(d, widths):7.3f} {sd_size(d, widths):6.3f} "
              f"{p_empty(d):8.3f} "
              f"{expected(d, lambda m: boundary_changes(m, M)):7.3f} "
              f"{expected(d, lambda m: components(m, M)):7.3f} "
              f"{expected(d, lambda m: extent(m, scores)):9.3f}")
    met = independent_metrics(p, widths, scores)
    print(f"{'independent (exact)':22s} {met['e_size']:7.3f} {met['sd_size']:6.3f} "
          f"{met['p_empty']:8.3f} {met['e_nbd']:7.3f} {met['e_ncc']:7.3f} "
          f"{met['e_extent']:9.3f}")

# heterogeneous sizes: Gibbs actually moves weight
sizes = [float(len(c)) for c in cands]
cands_h = [set(range(9, 15)), set(range(7, 16)), set(range(5, 18)),
           set(range(3, 20)), set(range(1, 23))]
sizes_h = [float(len(c)) for c in cands_h]
for kappa in (0.0, 5.0, 20.0, 80.0):
    xi = kappa / statistics.median(sizes_h)
    w = gibbs_weights(sizes_h, xi)
    p = votes(cands_h, w, M)
    print(f"nested candidates kappa={kappa:5.1f} w0={w[0]:.3f} "
          f"E size={sum(wi * s for wi, s in zip(w, sizes_h)):.3f} "
          f"vmax={max(p):.3f} P empty CT={p_empty(coupling_ct(p)):.3f}")

# ---------------------------------------------------------------- Table 2
head(2, "LP oracle over Q(p): CT vs optimum for submodular losses")
losses = {
    "boundary TV": lambda mask: boundary_changes(mask, 8),
    "extent": lambda mask: extent(mask, [abs(m - 3.5) for m in range(8)]),
    "sqrt(card)": lambda mask: math.sqrt(bin(mask).count("1")),
    "log1p(card)": lambda mask: math.log1p(bin(mask).count("1")),
    "hit {2,5}": lambda mask: 1.0 if mask & 0b00100100 else 0.0,
    "components": lambda mask: components(mask, 8),
}
for name, psi in losses.items():
    gaps_ct, gaps_ind, gaps_wrap, gaps_sel = [], [], [], []
    for _ in range(30):
        p = [rng.random() for _ in range(8)]
        # selector needs candidates realising p: use atom-singleton trick
        # via independent candidate sets is impossible in general; skip sel
        opt, _ = coupling_lp_optimum(p, psi)
        gaps_ct.append(expected(coupling_ct(p), psi) - opt)
        gaps_ind.append(expected(coupling_independent(p), psi) - opt)
        gaps_wrap.append(expected(coupling_wrapped(p), psi) - opt)
    print(f"{name:14s} submodular={is_submodular(psi, 8)!s:5s} "
          f"max gap CT={max(gaps_ct):.2e}  mean gap ind={statistics.mean(gaps_ind):.3f} "
          f"wrapped={statistics.mean(gaps_wrap):.3f}")

# ---------------------------------------------------------------- Table 3
head(3, "LP oracle: non-submodular losses, where CT is NOT optimal")
losses_ns = {
    "parity(card)": lambda mask: bin(mask).count("1") % 2,
    "card == 4": lambda mask: 1.0 if bin(mask).count("1") == 4 else 0.0,
    "(card-4)^2": lambda mask: (bin(mask).count("1") - 4) ** 2,
    "card >= 6": lambda mask: 1.0 if bin(mask).count("1") >= 6 else 0.0,
    "card <= 1": lambda mask: 1.0 if bin(mask).count("1") <= 1 else 0.0,
}
for name, psi in losses_ns.items():
    rows = []
    for _ in range(30):
        p = [rng.random() for _ in range(8)]
        opt, _ = coupling_lp_optimum(p, psi)
        rows.append((opt, expected(coupling_ct(p), psi),
                     expected(coupling_independent(p), psi),
                     expected(coupling_wrapped(p), psi)))
    print(f"{name:14s} submodular={is_submodular(psi, 8)!s:5s} "
          f"mean LP={statistics.mean(r[0] for r in rows):.3f} "
          f"CT={statistics.mean(r[1] for r in rows):.3f} "
          f"ind={statistics.mean(r[2] for r in rows):.3f} "
          f"wrapped={statistics.mean(r[3] for r in rows):.3f} "
          f"CT worse than LP in {sum(1 for r in rows if r[1] > r[0] + 1e-9)}/30")

# ---------------------------------------------------------------- Table 4
head(4, "empty-set bounds (Prop. 8): disjoint candidates, equal weights")
for K in (2, 3, 4, 6, 10):
    # K disjoint blocks of 3 atoms each
    MM = 3 * K
    cands_d = [set(range(3 * k, 3 * k + 3)) for k in range(K)]
    w = uniform_weights(K)
    p = votes(cands_d, w, MM)
    print(f"K={K:2d} vmax={max(p):.3f} sum p={sum(p):.3f} "
          f"Pempty CT={p_empty(coupling_ct(p)):.3f} (=1-1/K) "
          f"wrapped={p_empty(coupling_wrapped(p)):.3f} "
          f"ind={math.prod(1 - x for x in p):.4f} "
          f"selector={p_empty(coupling_selector(cands_d, w)):.3f} "
          f"E size all={exp_size(coupling_ct(p), [1.0] * MM):.3f}")
print("-- sparse votes: sum p < 1, even the best coupling can be empty")
for scale in (0.2, 0.5, 0.9, 1.0, 1.5, 3.0):
    p = [scale / 6.0] * 6
    print(f"sum p={scale:.1f} q_min={max(0.0, 1 - scale):.3f} "
          f"wrapped={p_empty(coupling_wrapped(p)):.3f} "
          f"CT={p_empty(coupling_ct(p)):.3f} "
          f"ind={p_empty(coupling_independent(p)):.3f}")

# ---------------------------------------------------------------- Table 5
head(5, "price of nonemptiness (Prop. 10): mixture CT -> wrapped")
cands5 = interval_candidates([8, 11, 14, 17, 20], [6.0] * 5, 28)
M = 28
p = votes(cands5, uniform_weights(5), M)
m_star = max(range(M), key=lambda m: p[m])
ct, wr = coupling_ct(p), coupling_wrapped(p)
star_ct = expected(ct, lambda m: star_tv(m, m_star, M))
print(f"vmax={max(p):.3f} at atom {m_star}; CT Pempty={p_empty(ct):.3f} "
      f"star-TV={star_ct:.3f}")
for t in (1.0, 0.75, 0.5, 0.25, 0.0):
    d = coupling_mixture(ct, wr, t)
    excess = expected(d, lambda m: star_tv(m, m_star, M)) - star_ct
    reduction = p_empty(ct) - p_empty(d)
    ratio = excess / (2 * reduction) if reduction > 1e-9 else float("nan")
    print(f"t(CT)={t:.2f} Pempty={p_empty(d):.3f} excess star-TV={excess:.3f} "
          f"2*reduction={2 * reduction:.3f} ratio={ratio:.3f} "
          f"E N_bd={expected(d, lambda m: boundary_changes(m, M)):.3f}")
ind_star = sum(p[m] + p[m_star] - 2 * p[m] * p[m_star]
               for m in range(M) if m != m_star)
ind_empty = math.prod(1 - x for x in p)
for name, d, star_val, empty_val in [
        ("independent", None, ind_star, ind_empty),
        ("selector", coupling_selector(cands5, uniform_weights(5)), None, None)]:
    if d is not None:
        star_val = expected(d, lambda m: star_tv(m, m_star, M))
        empty_val = p_empty(d)
    excess = star_val - star_ct
    reduction = p_empty(ct) - empty_val
    print(f"{name:12s} Pempty={empty_val:.3f} excess star-TV={excess:.3f} "
          f"2*reduction={2 * reduction:.3f} "
          f"ratio={excess / (2 * reduction) if reduction > 1e-9 else float('nan'):.3f}")

# ---------------------------------------------------------------- Table 6
head(6, "anchored CT+ (Prop. 11): price of never-empty")
for K in (2, 3, 5, 10):
    for block in (1, 3, 6):
        MM = block * K
        cands_d = [set(range(block * k, block * k + block)) for k in range(K)]
        w = uniform_weights(K)
        p = votes(cands_d, w, MM)
        wid = [1.0] * MM
        e_ct = exp_size(coupling_ct(p), wid)
        e_plus = exp_size(coupling_anchored_ct(p), wid)
        print(f"K={K:2d} block={block} vmax={max(p):.3f} |T|={block * K:2d} "
              f"E size CT={e_ct:.3f} CT+={e_plus:.3f} "
              f"extra={e_plus - e_ct:.3f} (formula {(1 - max(p)) * block * K:.3f}) "
              f"ratio={e_plus / e_ct:.3f} bound 1/vmax={1 / max(p):.3f}")
print("-- partial core: one candidate misses the shared atom, |T| small")
for miss_w in (0.05, 0.1, 0.3, 0.5):
    # atoms 0,1 shared by candidates 1-2 (weight 1-miss_w); candidate 3
    # (weight miss_w) sits elsewhere; T = {0,1}, lambda(T)=2
    cands_c = [{0, 1, 2, 3}, {0, 1, 4, 5}, {6, 7, 8, 9}]
    w = [(1 - miss_w) / 2, (1 - miss_w) / 2, miss_w]
    p = votes(cands_c, w, 10)
    e_ct = exp_size(coupling_ct(p), [1.0] * 10)
    e_plus = exp_size(coupling_anchored_ct(p), [1.0] * 10)
    print(f"miss_w={miss_w:.2f} vmax={max(p):.3f} Pempty CT={p_empty(coupling_ct(p)):.3f} "
          f"E size CT={e_ct:.3f} CT+={e_plus:.3f} extra={e_plus - e_ct:.3f} "
          f"ratio={e_plus / e_ct:.3f} bound 1/vmax={1 / max(p):.3f}")

# ---------------------------------------------------------------- Table 7
head(7, "Gibbs vs argmin under noisy size estimates, near ties (Sim 1A-like)")
K = 10
for delta in (0.03, 0.10):
    ell = [1.0 + delta * min(abs(k - 0), K - abs(k - 0)) for k in range(K)]
    for B in (10, 25, 100):
        for kappa in (2.0, 20.0, 80.0, float("inf")):
            exc = []
            for _ in range(4000):
                kstar = rng.randrange(K)
                ell_r = ell[kstar:] + ell[:kstar]
                lhat = [max(e + rng.gauss(0, 0.15 / math.sqrt(B)), 1e-6)
                        for e in ell_r]
                if kappa == float("inf"):
                    w = argmin_weights(lhat)
                else:
                    w = gibbs_weights(lhat, kappa / statistics.median(lhat))
                exc.append(sum(wi * e for wi, e in zip(w, ell_r)) - min(ell_r))
            exc.sort()
            label = "argmin" if kappa == float("inf") else f"kappa={kappa:g}"
            print(f"Delta={delta:.2f} B={B:3d} {label:8s} mean excess="
                  f"{statistics.mean(exc):.4f} SD={statistics.pstdev(exc):.4f} "
                  f"q95={exc[int(0.95 * len(exc))]:.4f}")

# ---------------------------------------------------------------- Table 8
head(8, "oracle inequality slack (Prop. 3) and stability (Prop. 5)")
ell = [1.0, 1.2, 1.5, 2.0, 3.0]
for kappa in (2.0, 20.0, 80.0):
    xi = kappa / statistics.median(ell)
    for delta in (0.0, 0.02, 0.05, 0.2):
        worst_excess, worst_slack = 0.0, 1e9
        for _ in range(2000):
            lhat = [e + rng.uniform(-delta, delta) for e in ell]
            w = gibbs_weights(lhat, xi)
            excess = sum(wi * e for wi, e in zip(w, ell)) - min(ell)
            bound = math.log(len(ell)) / xi + 2 * delta
            worst_excess = max(worst_excess, excess)
            worst_slack = min(worst_slack, bound - excess)
        print(f"kappa={kappa:5.1f} delta={delta:.2f} bound="
              f"{math.log(len(ell)) / xi + 2 * delta:.3f} "
              f"worst excess={worst_excess:.3f} min slack={worst_slack:.3f}")
for kappa in (2.0, 20.0, 80.0, 400.0):
    xi = kappa / statistics.median(ell)
    ratios = []
    for _ in range(2000):
        lhat = [e + rng.gauss(0, 0.05) for e in ell]
        pert = [x + rng.uniform(-0.01, 0.01) for x in lhat]
        w, w2 = gibbs_weights(lhat, xi), gibbs_weights(pert, xi)
        l1 = sum(abs(a - b) for a, b in zip(w, w2))
        ratios.append(l1 / (xi * max(abs(a - b) for a, b in zip(lhat, pert))))
    print(f"stability kappa={kappa:6.1f} max ||w-w'||_1/(xi||dlhat||_inf)="
          f"{max(ratios):.3f} mean={statistics.mean(ratios):.3f}")
# argmin jump at a near tie
lhat = [1.0, 1.0 + 1e-9, 2.0]
print("argmin L1 jump from 2e-9 perturbation at a tie:",
      sum(abs(a - b) for a, b in zip(argmin_weights(lhat),
                                      argmin_weights([1.0 + 2e-9, 1.0, 2.0]))))

# ---------------------------------------------------------------- Table 9
head(9, "honest vs dishonest weights: exact enumeration, miss = tiny set")
for K in (2, 3, 5, 8):
    MM = 10 + K
    wid = [1.0] * MM
    rules = ["uniform CT", "honest gibbs", "dishonest gibbs k=2",
              "dishonest gibbs k=20", "naive min", "honest argmin"]
    cov = {r: 0.0 for r in rules}
    size = {r: 0.0 for r in rules}
    for state in range(1 << K):
        prob = 1.0
        cands_s, realized_sizes = [], []
        for k in range(K):
            covers = (state >> k) & 1
            prob *= 0.9 if covers else 0.1
            if covers:
                cands_s.append(set(range(10)))       # theta atom 0, size 10
                realized_sizes.append(10.0)
            else:
                cands_s.append({10 + k})              # tiny, misses theta
                realized_sizes.append(1.0)
        expected_sizes = [0.9 * 10 + 0.1 * 1] * K    # honest pilot info
        weight_rules = {
            "uniform CT": uniform_weights(K),
            "honest gibbs": gibbs_weights(expected_sizes, 20 / 9.1),
            "dishonest gibbs k=2": gibbs_weights(realized_sizes, 2 / 9.1),
            "dishonest gibbs k=20": gibbs_weights(realized_sizes, 20 / 9.1),
            "naive min": argmin_weights(realized_sizes),
            "honest argmin": argmin_weights(expected_sizes),
        }
        for r in rules:
            p = votes(cands_s, weight_rules[r], MM)
            d = coupling_ct(p)
            cov[r] += prob * coverage_of_dist(d, 0)
            size[r] += prob * exp_size(d, wid)
    print(f"K={K}: " + "  ".join(f"{r} cov={cov[r]:.3f} size={size[r]:.2f}"
                                 for r in rules))

# --------------------------------------------------------------- Table 10
head(10, "majority vote worst case (1-2a) vs CT (1-a); level correction cost")
nd = statistics.NormalDist()
for alpha in (0.05, 0.1, 0.2):
    # K=4 symmetric: w.p. 2a exactly two candidates miss theta (vote 1/2),
    # else all cover.  Each marginal coverage = 1-a exactly.
    cov_maj = 1 - 2 * alpha
    cov_gr = 1 - 2 * alpha        # vote 1/2 never beats threshold > 1/2
    cov_ct = 1 - alpha
    # interval halfwidth ~ z_{1-a/2}: correcting level a -> a/2 inflates size
    inflate = nd.inv_cdf(1 - alpha / 4) / nd.inv_cdf(1 - alpha / 2)
    print(f"alpha={alpha:.2f} majority cov={cov_maj:.3f} GR-randomized cov="
          f"{cov_gr:.3f} CT cov={cov_ct:.3f}  level-correction size x{inflate:.3f} "
          f"(majority at a/2 recovers cov={1 - alpha:.3f})")

# --------------------------------------------------------------- Table 11
head(11, "conditional coverage given realized threshold U (Prop. 2)")
for label, vote_dist in [
    ("worst case v in {1/2,1}", [(0.5, 0.2), (1.0, 0.8)]),
    ("v in {0,1} (selector-like)", [(0.0, 0.1), (1.0, 0.9)]),
    ("spread v", [(0.25, 0.1), (0.5, 0.1), (0.75, 0.2), (1.0, 0.6)]),
]:
    alpha = 1 - sum(v * pr for v, pr in vote_dist)
    # gamma(u) = P(v > u); integrate over u exactly via breakpoints
    cuts = sorted(set([0.0] + [v for v, _ in vote_dist] + [1.0]))
    e_gamma = p_below = 0.0
    worst_gap = 1e9
    for a, b in zip(cuts, cuts[1:]):
        if b <= a:
            continue
        mid = (a + b) / 2
        gamma = sum(pr for v, pr in vote_dist if v > mid)
        e_gamma += gamma * (b - a)
        if gamma < 0.9:
            p_below += b - a
        bound = 1 - alpha / (1 - mid) if mid < 1 else -9
        worst_gap = min(worst_gap, gamma - bound)
    print(f"{label:32s} alpha={alpha:.3f} E gamma(U)={e_gamma:.3f} "
          f"P(gamma(U)<0.90)={p_below:.3f} min slack gamma-bound="
          f"{worst_gap:.3f} (>=0 means bound valid)")
    for u in (0.0, 0.25, 0.5, 0.75, 0.9):
        gamma = sum(pr for v, pr in vote_dist if v > u)
        print(f"    u={u:.2f} gamma={gamma:.3f} bound={1 - alpha / (1 - u):.3f}")

# --------------------------------------------------------------- Table 12
head(12, "refinement: splitting atoms leaves CT unchanged, wrecks independent")
p0 = [0.9, 0.7, 0.5, 0.3, 0.1, 0.5, 0.7, 0.9]
for s in (1, 2, 4, 8):
    p = [x for x in p0 for _ in range(s)]
    MM = len(p)
    wid = [1.0 / s] * MM
    for name, d in [("CT", coupling_ct(p)), ("wrapped", coupling_wrapped(p))]:
        print(f"split x{s} {name:12s} E size={exp_size(d, wid):.3f} "
              f"SD={sd_size(d, wid):.3f} Pempty={p_empty(d):.4f} "
              f"E N_bd={expected(d, lambda m: boundary_changes(m, MM)):.2f} "
              f"E N_cc={expected(d, lambda m: components(m, MM)):.2f}")
    met = independent_metrics(p, wid)
    print(f"split x{s} {'independent':12s} E size={met['e_size']:.3f} "
          f"SD={met['sd_size']:.3f} Pempty={met['p_empty']:.4f} "
          f"E N_bd={met['e_nbd']:.2f} E N_cc={met['e_ncc']:.2f}")

# --------------------------------------------------------------- Table 13
head(13, "overlap geometry: interval candidates, centre spread sweep")
M = 40
wid = [1.0] * M
scores = [abs(m + 0.5 - 20) for m in range(M)]
for spread in (0.0, 2.0, 4.0, 6.0, 8.0, 12.0):
    centres = [20 + spread * (k - 2) / 2 for k in range(5)]
    cands_i = interval_candidates(centres, [6.0] * 5, M)
    w = uniform_weights(5)
    p = votes(cands_i, w, M)
    row = {}
    for name, d in [("CT", coupling_ct(p)),
                    ("sel", coupling_selector(cands_i, w))]:
        row[name] = (expected(d, lambda m: extent(m, scores)),
                     sd_size(d, wid), p_empty(d))
    met = independent_metrics(p, wid, scores)
    row["ind"] = (met["e_extent"], met["sd_size"], met["p_empty"])
    print(f"spread={spread:5.1f} vmax={max(p):.2f} E size="
          f"{exp_size(coupling_ct(p), wid):.2f} | extent CT={row['CT'][0]:.2f} "
          f"ind={row['ind'][0]:.2f} sel={row['sel'][0]:.2f} | SD size CT="
          f"{row['CT'][1]:.2f} ind={row['ind'][1]:.2f} sel={row['sel'][1]:.2f} | "
          f"Pempty CT={row['CT'][2]:.3f} ind={row['ind'][2]:.4f}")

# --------------------------------------------------------------- Table 14
head(14, "concentration kappa sweep: size vs emptiness vs extent")
M = 30
wid = [1.0] * M
scores = [abs(m + 0.5 - 15) for m in range(M)]
cands_q = interval_candidates([15, 14, 16, 13, 17], [4, 6, 8, 10, 13], M)
sizes_q = [float(len(c)) for c in cands_q]
for kappa in (0.0, 2.0, 5.0, 20.0, 80.0, 400.0):
    xi = kappa / statistics.median(sizes_q)
    w = gibbs_weights(sizes_q, xi)
    p = votes(cands_q, w, M)
    d = coupling_ct(p)
    print(f"kappa={kappa:6.1f} w={['%.2f' % x for x in w]} E size="
          f"{exp_size(d, wid):.2f} SD={sd_size(d, wid):.2f} vmax={max(p):.3f} "
          f"Pempty={p_empty(d):.3f} E extent="
          f"{expected(d, lambda m: extent(m, scores)):.2f} "
          f"E N_bd={expected(d, lambda m: boundary_changes(m, M)):.2f}")
w = argmin_weights(sizes_q)
p = votes(cands_q, w, M)
print(f"argmin        E size={exp_size(coupling_ct(p), wid):.2f} "
      f"Pempty={p_empty(coupling_ct(p)):.3f} (output = best candidate itself)")

# --------------------------------------------------------------- Table 15
head(15, "end-to-end: 5 interval procedures, honest Gibbs vs baselines (MC)")
# theta ~ N(0,1); procedure k reports centre theta + bias_k + scale_k * Z,
# interval halfwidth = scale_k * z_{0.95} calibrated to exactly 90% each
# (bias shifts coverage down a little for biased procedures -- kept honest
# by calibrating halfwidth numerically per procedure below).
procs = [(0.0, 0.6), (0.0, 0.9), (0.3, 0.8), (-0.4, 1.2), (0.0, 1.8)]
# calibrate: P(|bias + scale Z| <= h) = 0.90  -> solve h by bisection
def calibrate(bias, scale, level):
    lo, hi = 0.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        cov = nd.cdf((mid - bias) / scale) - nd.cdf((-mid - bias) / scale)
        if cov < level:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2

half90 = [calibrate(b, s, 0.90) for b, s in procs]
half95 = [calibrate(b, s, 0.95) for b, s in procs]   # alpha/2 = 0.05 level
exp_len = [2 * h for h in half90]
print("expected lengths:", [round(x, 2) for x in exp_len])
atoms = [(-6 + 0.1 * i, -6 + 0.1 * (i + 1)) for i in range(120)]
reps = 6000
methods = ["gibbs CT", "gibbs selector", "uniform CT", "anchored CT+",
           "majority (a/2)", "GR randomized (a/2)", "naive min length",
           "honest argmin"]
cov = {m: 0 for m in methods}
length = {m: 0.0 for m in methods}
for _ in range(reps):
    theta = rng.gauss(0, 1)
    centres = [theta + b + s * rng.gauss(0, 1) for b, s in procs]
    # honest pilot: noisy expected-length estimates, independent of centres
    lhat = [e * math.exp(rng.gauss(0, 0.08)) for e in exp_len]
    w_gibbs = gibbs_weights(lhat, 20.0 / statistics.median(lhat))
    w_unif = uniform_weights(5)
    # vote functions on atoms for 90% and 95% candidates
    def vote_at(x, halves, w):
        return sum(wk for c, h, wk in zip(centres, halves, w)
                   if abs(x - c) <= h)
    u = rng.random()
    j = rng.choices(range(5), weights=w_gibbs)[0]
    for name in methods:
        if name == "gibbs CT":
            covered = vote_at(theta, half90, w_gibbs) > u
            ln = sum(0.1 for a, b in atoms
                     if vote_at((a + b) / 2, half90, w_gibbs) > u)
        elif name == "uniform CT":
            covered = vote_at(theta, half90, w_unif) > u
            ln = sum(0.1 for a, b in atoms
                     if vote_at((a + b) / 2, half90, w_unif) > u)
        elif name == "anchored CT+":
            vmax = max(vote_at((a + b) / 2, half90, w_gibbs) for a, b in atoms)
            covered = vote_at(theta, half90, w_gibbs) > u or \
                vote_at(theta, half90, w_gibbs) >= vmax - 1e-12
            ln = sum(0.1 for a, b in atoms
                     if vote_at((a + b) / 2, half90, w_gibbs) > u or
                     vote_at((a + b) / 2, half90, w_gibbs) >= vmax - 1e-12)
        elif name == "gibbs selector":
            covered = abs(theta - centres[j]) <= half90[j]
            ln = 2 * half90[j]
        elif name == "majority (a/2)":
            covered = vote_at(theta, half95, w_unif) > 0.5
            ln = sum(0.1 for a, b in atoms
                     if vote_at((a + b) / 2, half95, w_unif) > 0.5)
        elif name == "GR randomized (a/2)":
            thr = 0.5 + rng.random() / 2
            covered = vote_at(theta, half95, w_unif) > thr
            ln = sum(0.1 for a, b in atoms
                     if vote_at((a + b) / 2, half95, w_unif) > thr)
        elif name == "naive min length":
            # realized lengths are constant here, so naive min = shortest
            # procedure; length itself carries no signal in this design
            jj = min(range(5), key=lambda k: half90[k])
            covered = abs(theta - centres[jj]) <= half90[jj]
            ln = 2 * half90[jj]
        else:  # honest argmin on pilot estimates
            jj = min(range(5), key=lambda k: lhat[k])
            covered = abs(theta - centres[jj]) <= half90[jj]
            ln = 2 * half90[jj]
        cov[name] += covered
        length[name] += ln
for name in methods:
    print(f"{name:22s} coverage={cov[name] / reps:.3f} "
          f"mean length={length[name] / reps:.3f}")
print("\n(done)")
