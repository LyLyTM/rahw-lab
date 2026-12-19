"""Toy model of RAhW (arXiv:2612.23955): randomized allocation and honest
weighting for aggregating candidate confidence sets.

The universe is a line of M atoms with widths lambda_m.  K candidate sets are
subsets of atoms; with weights w the vote of atom m is
p_m = sum_k w_k 1[m in C_k].  A p-feasible coupling is a distribution over
atom masks B in {0,1}^M with P(B_m = 1) = p_m for every m.  Every coupling
below is represented *exactly* as a dict {mask: probability} (floats, but
built from breakpoints / products so identities hold to ~1e-12), which makes
expected size, empty-set probability, boundary roughness, extent and any
other loss Psi(B) computable without Monte Carlo.  An LP oracle over the
coupling polytope Q(p) (own two-phase simplex, no dependencies) gives the
true optimum of E[Psi(B)] over *all* p-feasible couplings for small M.
"""

from __future__ import annotations

import math
import random
from itertools import combinations


# --------------------------------------------------------------------------
# votes and weights
# --------------------------------------------------------------------------

def votes(candidates, weights, m_atoms):
    """p_m = sum_k w_k 1[m in C_k].  candidates: list of sets of atom ids."""
    p = [0.0] * m_atoms
    for cand, w in zip(candidates, weights):
        for m in cand:
            p[m] += w
    return p


def gibbs_weights(estimates, xi, prior=None):
    """Honest Gibbs weights, Eq. (9): w_k ~ pi_k exp(-xi * lhat_k)."""
    k = len(estimates)
    if prior is None:
        prior = [1.0 / k] * k
    lo = min(estimates)
    raw = [prior[i] * math.exp(-xi * (estimates[i] - lo)) for i in range(k)]
    s = sum(raw)
    return [r / s for r in raw]


def argmin_weights(estimates):
    k = len(estimates)
    best = min(range(k), key=lambda i: estimates[i])
    return [1.0 if i == best else 0.0 for i in range(k)]


def uniform_weights(k):
    return [1.0 / k] * k


# --------------------------------------------------------------------------
# exact coupling distributions: dict mask -> probability
# --------------------------------------------------------------------------

def _add(dist, mask, prob):
    if prob > 0:
        dist[mask] = dist.get(mask, 0.0) + prob


def coupling_ct(p):
    """Common threshold: B_m = 1[U < p_m], U ~ Unif(0,1).  Nested masks."""
    dist = {}
    cuts = sorted(set([0.0] + [x for x in p if 0.0 < x < 1.0] + [1.0]))
    for a, b in zip(cuts, cuts[1:]):
        if b <= a:
            continue
        mid = (a + b) / 2.0
        mask = 0
        for m, pm in enumerate(p):
            if pm > mid:
                mask |= 1 << m
        _add(dist, mask, b - a)
    return dist


def coupling_selector(candidates, weights):
    """Draw J ~ Categorical(w), output C_J itself."""
    dist = {}
    for cand, w in zip(candidates, weights):
        mask = 0
        for m in cand:
            mask |= 1 << m
        _add(dist, mask, w)
    return dist


def coupling_independent(p):
    dist = {0: 1.0}
    for m, pm in enumerate(p):
        nxt = {}
        for mask, prob in dist.items():
            _add(nxt, mask, prob * (1.0 - pm))
            _add(nxt, mask | (1 << m), prob * pm)
        dist = nxt
    return dist


def coupling_wrapped(p, order=None):
    """Ordered wrapped-interval coupling (Prop. 8 lower bound): intervals
    [c_{m-1}, c_m) laid end to end, atom m included iff U + j in its
    interval for some integer j >= 0.  Minimizes P(empty)."""
    m_atoms = len(p)
    if order is None:
        order = list(range(m_atoms))
    starts = {}
    c = 0.0
    for m in order:
        starts[m] = c
        c += p[m]
    cuts = {0.0, 1.0}
    for m in order:
        for x in (starts[m], starts[m] + p[m]):
            frac = x - math.floor(x)
            if 0.0 < frac < 1.0:
                cuts.add(frac)
    cuts = sorted(cuts)
    dist = {}
    for a, b in zip(cuts, cuts[1:]):
        if b <= a:
            continue
        mid = (a + b) / 2.0
        mask = 0
        for m in order:
            lo, hi = starts[m], starts[m] + p[m]
            # exists integer j >= 0 with lo <= mid + j < hi
            j = math.ceil(lo - mid - 1e-12)
            if j < 0:
                j = 0
            if lo - 1e-12 <= mid + j < hi - 1e-12:
                mask |= 1 << m
        _add(dist, mask, b - a)
    return dist


def coupling_wrapped_random_order(p, rng, n_orders=64):
    """Average of wrapped-interval couplings over random atom orders
    (still p-feasible, still attains the empty-set lower bound, but the
    included atoms are spread out instead of forming one run)."""
    dist = {}
    m_atoms = len(p)
    for _ in range(n_orders):
        order = list(range(m_atoms))
        rng.shuffle(order)
        for mask, prob in coupling_wrapped(p, order).items():
            _add(dist, mask, prob / n_orders)
    return dist


def coupling_mixture(dist_a, dist_b, t):
    """With prob. t use A, else B (t=1 -> A)."""
    dist = {}
    for mask, prob in dist_a.items():
        _add(dist, mask, t * prob)
    for mask, prob in dist_b.items():
        _add(dist, mask, (1.0 - t) * prob)
    return dist


def coupling_anchored_ct(p):
    """CT+ (Prop. 11): CT union T, T = highest-vote atoms.  NOT p-feasible:
    anchored atoms have marginal 1.  Never empty if some p_m > 0."""
    if not p or max(p) <= 0:
        return {0: 1.0}
    vmax = max(p)
    tmask = 0
    for m, pm in enumerate(p):
        if pm >= vmax - 1e-12:
            tmask |= 1 << m
    dist = {}
    for mask, prob in coupling_ct(p).items():
        _add(dist, mask | tmask, prob)
    return dist


def coupling_majority(candidates, weights, m_atoms, threshold=0.5):
    """Deterministic weighted majority vote {y: v(y) > threshold}."""
    p = votes(candidates, weights, m_atoms)
    mask = 0
    for m, pm in enumerate(p):
        if pm > threshold:
            mask |= 1 << m
    return {mask: 1.0}


def coupling_gr_randomized(candidates, m_atoms):
    """Gasparin-Ramdas randomized merger: equal weights, threshold
    1/2 + U/2 (coverage guarantee only 1 - 2 alpha)."""
    k = len(candidates)
    p = votes(candidates, uniform_weights(k), m_atoms)
    dist = {}
    cuts = sorted(set([0.5] + [x for x in p if 0.5 < x < 1.0] + [1.0]))
    for a, b in zip(cuts, cuts[1:]):
        if b <= a:
            continue
        mid = (a + b) / 2.0
        mask = 0
        for m, pm in enumerate(p):
            if pm > mid:
                mask |= 1 << m
        _add(dist, mask, 2.0 * (b - a))  # threshold density 2 on [1/2, 1]
    return dist


# --------------------------------------------------------------------------
# exact metrics of a coupling distribution
# --------------------------------------------------------------------------

def marginals(dist, m_atoms):
    p = [0.0] * m_atoms
    for mask, prob in dist.items():
        for m in range(m_atoms):
            if mask >> m & 1:
                p[m] += prob
    return p


def mask_size(mask, widths):
    return sum(widths[m] for m in range(len(widths)) if mask >> m & 1)


def expected(dist, fn):
    return sum(prob * fn(mask) for mask, prob in dist.items())


def exp_size(dist, widths):
    return expected(dist, lambda mask: mask_size(mask, widths))


def sd_size(dist, widths):
    mu = exp_size(dist, widths)
    var = expected(dist, lambda mask: (mask_size(mask, widths) - mu) ** 2)
    return math.sqrt(max(var, 0.0))


def p_empty(dist):
    return dist.get(0, 0.0)


def boundary_changes(mask, m_atoms):
    return sum(1 for m in range(m_atoms - 1)
               if (mask >> m & 1) != (mask >> (m + 1) & 1))


def components(mask, m_atoms):
    return sum(1 for m in range(m_atoms)
               if (mask >> m & 1) and (m == 0 or not (mask >> (m - 1) & 1)))


def extent(mask, scores):
    vals = [scores[m] for m in range(len(scores)) if mask >> m & 1]
    return max(vals) if vals else 0.0


def star_tv(mask, m_star, m_atoms):
    """TV on the star graph centred at m_star (Prop. 10)."""
    centre = mask >> m_star & 1
    return sum(1 for m in range(m_atoms)
               if m != m_star and (mask >> m & 1) != centre)


def independent_metrics(p, widths, scores=None):
    """Exact metrics of the independent coupling without enumerating
    2^M masks (needed once M > ~20)."""
    m_atoms = len(p)
    e_size = sum(widths[m] * p[m] for m in range(m_atoms))
    var = sum(widths[m] ** 2 * p[m] * (1 - p[m]) for m in range(m_atoms))
    p_empty_ind = 1.0
    for pm in p:
        p_empty_ind *= 1 - pm
    e_nbd = sum(p[m] * (1 - p[m + 1]) + (1 - p[m]) * p[m + 1]
                for m in range(m_atoms - 1))
    e_ncc = p[0] + sum(p[m] * (1 - p[m - 1]) for m in range(1, m_atoms)) \
        if m_atoms else 0.0
    out = {"e_size": e_size, "sd_size": math.sqrt(var),
           "p_empty": p_empty_ind, "e_nbd": e_nbd, "e_ncc": e_ncc}
    if scores is not None:
        # direct: E = sum over distinct score levels of gap * P(extent > t)
        levels = sorted(set(scores))
        e_ext = 0.0
        prev = 0.0
        for t in levels:
            prob_above = 1 - math.prod(
                1 - p[m] for m in range(m_atoms) if scores[m] > prev)
            e_ext += (t - prev) * prob_above
            prev = t
        out["e_extent"] = e_ext
    return out


def lovasz(p, psi):
    """Lovasz extension f_Psi(p), Eq. (25): the CT expectation."""
    order = sorted(range(len(p)), key=lambda m: -p[m])
    total = 0.0
    mask = 0
    for j, m in enumerate(order):
        mask |= 1 << m
        nxt = p[order[j + 1]] if j + 1 < len(order) else 0.0
        total += (p[m] - nxt) * psi(mask)
    return total


def is_submodular(psi, m_atoms):
    for a in range(1 << m_atoms):
        for b in range(1 << m_atoms):
            if psi(a) + psi(b) < psi(a | b) + psi(a & b) - 1e-9:
                return False
    return True


# --------------------------------------------------------------------------
# LP oracle over the coupling polytope Q(p): min E[Psi(B)] s.t. marginals p
# Two-phase simplex (Bland-ish smallest-index pivoting), floats.
# --------------------------------------------------------------------------

def _simplex_min(c, a_eq, b_eq):
    """min c^T x s.t. a_eq x = b_eq, x >= 0.  Returns (value, x)."""
    n = len(c)
    m = len(a_eq)
    # tableau with artificial variables for phase 1
    # columns: x (n) | artificials (m) | rhs
    width = n + m + 1
    tab = []
    for i in range(m):
        row = [0.0] * width
        for j in range(n):
            row[j] = a_eq[i][j]
        row[n + i] = 1.0
        row[-1] = b_eq[i]
        if row[-1] < 0:
            row = [-v for v in row]
            row[n + i] = 1.0
        tab.append(row)
    basis = [n + i for i in range(m)]

    def pivot(tab, basis, obj):
        # obj: reduced-cost row, minimize; obj[-1] = -current value
        for _ in range(100000):
            enter = -1
            for j in range(len(obj) - 1):
                if obj[j] < -1e-10:
                    enter = j
                    break
            if enter < 0:
                return True
            leave, best_ratio = -1, None
            for i, row in enumerate(tab):
                if row[enter] > 1e-10:
                    ratio = row[-1] / row[enter]
                    if best_ratio is None or ratio < best_ratio - 1e-12:
                        leave, best_ratio = i, ratio
            if leave < 0:
                return False  # unbounded
            piv = tab[leave][enter]
            tab[leave] = [v / piv for v in tab[leave]]
            for i, row in enumerate(tab):
                if i != leave and abs(row[enter]) > 1e-12:
                    factor = row[enter]
                    tab[i] = [v - factor * w for v, w in zip(row, tab[leave])]
            if abs(obj[enter]) > 1e-12:
                factor = obj[enter]
                for j in range(len(obj)):
                    obj[j] -= factor * tab[leave][j]
            basis[leave] = enter
        return False

    # phase 1: minimize sum of artificials
    obj = [0.0] * width
    for i in range(m):
        obj[n + i] = 1.0
    for i, row in enumerate(tab):
        for j in range(width):
            obj[j] -= row[j]
    if not pivot(tab, basis, obj) or obj[-1] > 1e-7:
        raise ValueError("LP infeasible")
    # drive artificials out of the basis / drop redundant rows
    keep = []
    for i, row in enumerate(tab):
        if basis[i] >= n:
            swap = -1
            for j in range(n):
                if abs(row[j]) > 1e-9:
                    swap = j
                    break
            if swap < 0:
                continue  # redundant constraint
            piv = row[swap]
            tab[i] = [v / piv for v in row]
            for i2, row2 in enumerate(tab):
                if i2 != i and abs(row2[swap]) > 1e-12:
                    factor = row2[swap]
                    tab[i2] = [v - factor * w for v, w in zip(row2, tab[i])]
            basis[i] = swap
        keep.append(i)
    tab = [tab[i] for i in keep]
    basis = [basis[i] for i in keep]
    # phase 2: original objective, artificial columns removed
    tab = [row[:n] + [row[-1]] for row in tab]
    obj = list(c) + [0.0]
    for i, row in enumerate(tab):
        coef = c[basis[i]]
        if coef != 0.0:
            for j in range(n + 1):
                obj[j] -= coef * row[j]
    if not pivot(tab, basis, obj):
        raise ValueError("LP unbounded")
    x = [0.0] * n
    for i, row in enumerate(tab):
        x[basis[i]] = row[-1]
    return -obj[-1], x


def coupling_lp_optimum(p, psi):
    """Exact min of E[Psi(B)] over all p-feasible couplings (M <= ~9)."""
    m_atoms = len(p)
    masks = list(range(1 << m_atoms))
    c = [psi(mask) for mask in masks]
    a_eq = [[1.0] * len(masks)]
    b_eq = [1.0]
    for m in range(m_atoms):
        a_eq.append([1.0 if mask >> m & 1 else 0.0 for mask in masks])
        b_eq.append(p[m])
    value, x = _simplex_min(c, a_eq, b_eq)
    dist = {masks[i]: x[i] for i in range(len(masks)) if x[i] > 1e-9}
    return value, dist


# --------------------------------------------------------------------------
# candidate-set scenarios with exact coverage accounting
# --------------------------------------------------------------------------

def interval_candidates(centres, halfwidths, m_atoms):
    """Candidate k = atoms whose centre lies in [c_k - h_k, c_k + h_k]."""
    out = []
    for c, h in zip(centres, halfwidths):
        out.append({m for m in range(m_atoms) if abs(m + 0.5 - c) <= h})
    return out


def coverage_of_dist(dist, theta_atom):
    return sum(prob for mask, prob in dist.items() if mask >> theta_atom & 1)
