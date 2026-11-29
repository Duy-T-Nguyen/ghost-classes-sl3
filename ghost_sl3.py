#!/usr/bin/env python3
"""Exact rational homology H_q(SL_3(Z); Sym^m(Q^3)) and torus classes for m = 0..m_max.

Computes H_q(SL_3(Z); N_m) for q = 0..3 and tests the homology classes of two
commuting unipotent tori U = {I + a E12 + b E13} (coefficient e1^m) and
U' = {I + a E13 + b E23} (all U'-fixed polynomials in Q[e1, e2]_m), with
N_m = Sym^m(Q^3) represented in the monomial basis.

Method:
1. Cell complex: Enumerates the 6 minimal vectors S0 (up to sign) of the A_3
   quadratic form Q_A3 defining the perfect cone P0, and builds the dual complex W
   of interior simplices of size 6 - q in the perfect-form complex K.
2. Equivariant chains: Finds SL_3(Z)-orbit representatives of interior simplices of
   size 3..6 and their finite stabilizers Gamma_sigma. Realizes C_q as the direct
   sum of stabiliser-twisted coinvariants (N_m tensor chi_sigma)_{Gamma_sigma} over Q
   via exact averaging projectors, with boundary D induced from d on W.
3. Torus pushforward: For generators (g1, g2), builds a finite BFS patch of W and
   solves d_1 c_k = g_k x0 - x0 and d_2 s = c_1 + g_1 c_2 - g_2 c_1 - c_2 exactly over Q.
   Pushes s tensor v to C_2, verifies D_2 z = 0, and tests [z] != 0 in ker(D_2)/im(D_3)
   using exact python-flint (fmpz_mat / fmpq_mat) linear algebra.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import resource
import time
from typing import Dict, List, Optional, Sequence, Tuple

import flint

Vec3 = Tuple[int, int, int]
Mat3 = Tuple[Vec3, Vec3, Vec3]
Simplex = Tuple[Vec3, ...]

Q_A3: Mat3 = ((2, -1, 0), (-1, 2, -1), (0, -1, 2))
I3: Mat3 = ((1, 0, 0), (0, 1, 0), (0, 0, 1))

# U = { I + a E12 + b E13 }, generators A = u(1,0), B = u(0,1)
GEN_A: Mat3 = ((1, 1, 0), (0, 1, 0), (0, 0, 1))
GEN_B: Mat3 = ((1, 0, 1), (0, 1, 0), (0, 0, 1))

# U' = { I + a E13 + b E23 }, generators A' = I + E13, B' = I + E23
GEN_AP: Mat3 = ((1, 0, 1), (0, 1, 0), (0, 0, 1))
GEN_BP: Mat3 = ((1, 0, 0), (0, 1, 1), (0, 0, 1))


# ---------------------------------------------------------------------------
# Basic 3x3 integer geometry and exact vector helpers
# ---------------------------------------------------------------------------


def norm_vec(v: Sequence[int]) -> Vec3:
    """Normalize a nonzero vector in Z^3 up to sign: first nonzero entry > 0."""
    for c in v:
        if c != 0:
            if c < 0:
                return (-int(v[0]), -int(v[1]), -int(v[2]))
            return (int(v[0]), int(v[1]), int(v[2]))
    raise ValueError("Cannot normalize the zero vector up to sign.")


def apply_mat(g: Mat3, v: Sequence[int]) -> Vec3:
    """Compute the left action g * v on a column vector v in Z^3."""
    return (
        g[0][0] * v[0] + g[0][1] * v[1] + g[0][2] * v[2],
        g[1][0] * v[0] + g[1][1] * v[1] + g[1][2] * v[2],
        g[2][0] * v[0] + g[2][1] * v[1] + g[2][2] * v[2],
    )


def det3(m: Mat3) -> int:
    """Return the exact determinant of a 3x3 integer matrix."""
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def adj3(m: Mat3) -> Mat3:
    """Return the classical adjugate matrix adj(m) satisfying m * adj(m) = det(m) I."""
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    return (
        (e * i - f * h, c * h - b * i, b * f - c * e),
        (f * g - d * i, a * i - c * g, c * d - a * f),
        (d * h - e * g, b * g - a * h, a * e - b * d),
    )


def inv3(m: Mat3) -> Mat3:
    """Return the exact inverse of a unimodular matrix m in GL_3(Z)."""
    d = det3(m)
    if d not in (1, -1):
        raise ValueError(f"Matrix is not unimodular (det={d}): {m}")
    a = adj3(m)
    return (
        (a[0][0] * d, a[0][1] * d, a[0][2] * d),
        (a[1][0] * d, a[1][1] * d, a[1][2] * d),
        (a[2][0] * d, a[2][1] * d, a[2][2] * d),
    )


def matmul3(a: Mat3, b: Mat3) -> Mat3:
    """Return the exact matrix product a * b in M_3(Z)."""
    return (
        (
            a[0][0] * b[0][0] + a[0][1] * b[1][0] + a[0][2] * b[2][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1] + a[0][2] * b[2][1],
            a[0][0] * b[0][2] + a[0][1] * b[1][2] + a[0][2] * b[2][2],
        ),
        (
            a[1][0] * b[0][0] + a[1][1] * b[1][0] + a[1][2] * b[2][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1] + a[1][2] * b[2][1],
            a[1][0] * b[0][2] + a[1][1] * b[1][2] + a[1][2] * b[2][2],
        ),
        (
            a[2][0] * b[0][0] + a[2][1] * b[1][0] + a[2][2] * b[2][0],
            a[2][0] * b[0][1] + a[2][1] * b[1][1] + a[2][2] * b[2][1],
            a[2][0] * b[0][2] + a[2][1] * b[1][2] + a[2][2] * b[2][2],
        ),
    )


def quad_norm_a3(v: Vec3) -> int:
    """Evaluate the quadratic form v^T Q_A3 v."""
    qv = apply_mat(Q_A3, v)
    return v[0] * qv[0] + v[1] * qv[1] + v[2] * qv[2]


def r_sym2(v: Vec3) -> Tuple[int, int, int, int, int, int]:
    """Return the 6 coordinates of the rank-1 symmetric form r(v) = v v^T in Sym^2(Q^3)."""
    return (
        v[0] * v[0],
        v[1] * v[1],
        v[2] * v[2],
        v[0] * v[1],
        v[0] * v[2],
        v[1] * v[2],
    )


def compute_S0() -> Simplex:
    """Enumerate minimal vectors of Q_A3 up to sign and verify rank 6 of {r(v)}."""
    # Q_A3^{-1} has diagonal (3/4, 1, 3/4), so v^T Q_A3 v = 2 implies |v_i| <= 1;
    # enumerate [-3, 3]^3 to confirm exhaustively.
    found = set()
    min_nonzero = None
    for x in range(-3, 4):
        for y in range(-3, 4):
            for z in range(-3, 4):
                if (x, y, z) == (0, 0, 0):
                    continue
                n = quad_norm_a3((x, y, z))
                if min_nonzero is None or n < min_nonzero:
                    min_nonzero = n
                    found = {norm_vec((x, y, z))}
                elif n == min_nonzero:
                    found.add(norm_vec((x, y, z)))
    if min_nonzero != 2:
        raise AssertionError(f"Expected minimum norm 2 for Q_A3, got {min_nonzero}")
    if len(found) != 6:
        raise AssertionError(f"Expected 6 minimal vectors up to sign, got {len(found)}")
    s0 = tuple(sorted(found))
    mat = flint.fmpq_mat([list(r_sym2(v)) for v in s0])
    if mat.rank() != 6:
        raise AssertionError(f"Expected rank 6 for r(S0), got {mat.rank()}")
    return s0


S0: Simplex = compute_S0()


def is_interior(sigma: Sequence[Vec3]) -> bool:
    """Return True iff the vectors of simplex sigma span Q^3 (rank 3)."""
    if len(sigma) < 3:
        return False
    mat = flint.fmpz_mat([[v[i] for v in sigma] for i in range(3)])
    return mat.rank() == 3


def perm_sign(seq_a: Sequence[Vec3], seq_b: Sequence[Vec3]) -> int:
    """Return the parity sign (+1 or -1) of the permutation sending seq_a to seq_b."""
    if len(seq_a) != len(seq_b):
        raise ValueError("Sequences must have equal length.")
    pos = {x: i for i, x in enumerate(seq_b)}
    p = [pos[x] for x in seq_a]
    inv = 0
    n = len(p)
    for i in range(n):
        for j in range(i + 1, n):
            if p[i] > p[j]:
                inv += 1
    return -1 if (inv & 1) else 1


def mat_act_simplex(g: Mat3, sigma: Sequence[Vec3]) -> Simplex:
    """Return the canonically ordered, sign-normalized image simplex g * sigma."""
    return tuple(sorted(norm_vec(apply_mat(g, v)) for v in sigma))


def chi_sigma(sigma: Simplex, g: Mat3) -> int:
    """Return the orientation sign chi_sigma(g) from g(sigma_canon) to (g * sigma)_canon."""
    img = [norm_vec(apply_mat(g, v)) for v in sigma]
    canon = tuple(sorted(img))
    return perm_sign(img, canon)


# ---------------------------------------------------------------------------
# Containing cones, star, SL_3(Z) equivalence, orbits, and stabilizers
# ---------------------------------------------------------------------------


def _build_t_by_det() -> Dict[int, List[Tuple[int, Mat3]]]:
    """Index nonzero 3x3 triples from +-S0 by |det(t)| together with adj(t)."""
    pm_s0 = list(S0) + [(-v[0], -v[1], -v[2]) for v in S0]
    by_det: Dict[int, List[Tuple[int, Mat3]]] = {}
    for t in itertools.permutations(pm_s0, 3):
        t_mat: Mat3 = (
            (t[0][0], t[1][0], t[2][0]),
            (t[0][1], t[1][1], t[2][1]),
            (t[0][2], t[1][2], t[2][2]),
        )
        dt = det3(t_mat)
        if dt != 0:
            by_det.setdefault(abs(dt), []).append((dt, adj3(t_mat)))
    return by_det


_T_BY_DET = _build_t_by_det()


def containing_cones(sigma: Sequence[Vec3]) -> Dict[Simplex, Mat3]:
    """Enumerate all perfect cones g * P0 containing interior simplex sigma.

    Returns {canonical_cone: g} with g in SL_3(Z) (det g = +1).
    """
    b_triple: Optional[Mat3] = None
    db = 0
    for comb in itertools.combinations(sigma, 3):
        b_mat: Mat3 = (
            (comb[0][0], comb[1][0], comb[2][0]),
            (comb[0][1], comb[1][1], comb[2][1]),
            (comb[0][2], comb[1][2], comb[2][2]),
        )
        db = det3(b_mat)
        if db != 0:
            b_triple = b_mat
            break
    if b_triple is None:
        raise ValueError(f"Simplex is not interior (rank < 3): {sigma}")

    adb = abs(db)
    sigma_set = set(sigma)
    cones: Dict[Simplex, Mat3] = {}
    for dt, adj_t in _T_BY_DET.get(adb, ()):
        num = matmul3(b_triple, adj_t)
        if all(num[i][j] % dt == 0 for i in range(3) for j in range(3)):
            g: Mat3 = (
                (num[0][0] // dt, num[0][1] // dt, num[0][2] // dt),
                (num[1][0] // dt, num[1][1] // dt, num[1][2] // dt),
                (num[2][0] // dt, num[2][1] // dt, num[2][2] // dt),
            )
            dg = det3(g)
            if dg in (1, -1):
                if dg == -1:
                    g = (
                        (-g[0][0], -g[0][1], -g[0][2]),
                        (-g[1][0], -g[1][1], -g[1][2]),
                        (-g[2][0], -g[2][1], -g[2][2]),
                    )
                gs0 = mat_act_simplex(g, S0)
                if sigma_set.issubset(gs0) and gs0 not in cones:
                    cones[gs0] = g
    if not cones:
        raise RuntimeError(f"No containing perfect cones found for interior simplex {sigma}")
    return cones


def star(sigma: Sequence[Vec3]) -> List[Simplex]:
    """Return all simplices tau containing interior simplex sigma in K."""
    sigma_canon = tuple(sorted(sigma))
    sigma_set = set(sigma_canon)
    cones = containing_cones(sigma_canon)
    taus = set()
    for cone in cones:
        extra = sorted(set(cone) - sigma_set)
        for r in range(len(extra) + 1):
            for comb in itertools.combinations(extra, r):
                taus.add(tuple(sorted(sigma_canon + comb)))
    return sorted(taus, key=lambda s: (len(s), s))


def boundary_W(sigma: Simplex) -> Dict[Simplex, int]:
    """Compute the dual boundary d(sigma) = sum_w (-1)^{pos(w)} [sigma u {w}] on W."""
    if len(sigma) >= 6:
        return {}
    cones = containing_cones(sigma)
    ws = set()
    for cone in cones:
        ws.update(cone)
    ws -= set(sigma)
    out: Dict[Simplex, int] = {}
    for w in ws:
        tau = tuple(sorted(sigma + (w,)))
        pos = tau.index(w)
        out[tau] = -1 if (pos & 1) else 1
    return out


def verify_dd_zero_on_star(sigma: Simplex) -> None:
    """Assert d(d(tau)) == 0 on W for every simplex tau in star(sigma)."""
    for tau in star(sigma):
        if len(tau) >= 5:
            # d_0 = 0 on W_0 (size 6), and d_1(size 5) has d_0 = 0
            continue
        d1 = boundary_W(tau)
        dd: Dict[Simplex, int] = {}
        for face, c1 in d1.items():
            for face2, c2 in boundary_W(face).items():
                dd[face2] = dd.get(face2, 0) + c1 * c2
        nonzero = {k: v for k, v in dd.items() if v != 0}
        if nonzero:
            raise AssertionError(f"d(d({tau})) != 0: {nonzero}")


def find_sl3_maps(sigma1: Simplex, sigma2: Simplex) -> List[Mat3]:
    """Return all matrices h in SL_3(Z) satisfying h * sigma1 = sigma2 (up to sign)."""
    if len(sigma1) != len(sigma2):
        return []
    b_triple: Optional[Mat3] = None
    db = 0
    for comb in itertools.combinations(sigma2, 3):
        b_mat: Mat3 = (
            (comb[0][0], comb[1][0], comb[2][0]),
            (comb[0][1], comb[1][1], comb[2][1]),
            (comb[0][2], comb[1][2], comb[2][2]),
        )
        db = det3(b_mat)
        if db != 0:
            b_triple = b_mat
            break
    if b_triple is None:
        raise ValueError(f"Target simplex is not interior: {sigma2}")

    pm_s1 = list(sigma1) + [(-v[0], -v[1], -v[2]) for v in sigma1]
    s2_set = frozenset(sigma2)
    res = set()
    for a in itertools.permutations(pm_s1, 3):
        a_mat: Mat3 = (
            (a[0][0], a[1][0], a[2][0]),
            (a[0][1], a[1][1], a[2][1]),
            (a[0][2], a[1][2], a[2][2]),
        )
        if det3(a_mat) != db:
            continue
        adj_a = adj3(a_mat)
        num = matmul3(b_triple, adj_a)
        if all(num[i][j] % db == 0 for i in range(3) for j in range(3)):
            h: Mat3 = (
                (num[0][0] // db, num[0][1] // db, num[0][2] // db),
                (num[1][0] // db, num[1][1] // db, num[1][2] // db),
                (num[2][0] // db, num[2][1] // db, num[2][2] // db),
            )
            if det3(h) == 1 and frozenset(norm_vec(apply_mat(h, v)) for v in sigma1) == s2_set:
                res.add(h)
    return sorted(res)


def verify_is_group(mats: Sequence[Mat3], sigma: Optional[Simplex] = None) -> None:
    """Assert that mats is a finite subgroup of SL_3(Z) and chi_sigma is multiplicative."""
    s = set(mats)
    if I3 not in s:
        raise AssertionError("Stabilizer does not contain identity I3.")
    for g in mats:
        if det3(g) != 1:
            raise AssertionError(f"Element not in SL_3(Z): {g}")
        if inv3(g) not in s:
            raise AssertionError(f"Stabilizer not closed under inverse for {g}")
        for h in mats:
            gh = matmul3(g, h)
            if gh not in s:
                raise AssertionError(f"Stabilizer not closed under product {g} * {h}")
            if sigma is not None and chi_sigma(sigma, gh) != chi_sigma(sigma, g) * chi_sigma(sigma, h):
                raise AssertionError(f"chi_sigma failed multiplicativity for {g}, {h}")


def compute_orbits_and_stabilizers() -> Tuple[Dict[int, List[Simplex]], Dict[int, List[List[Mat3]]]]:
    """Classify SL_3(Z)-orbit representatives and finite stabilizers for q = 0..3."""
    # Every cell of K is a face of a cone g * P0, and Q_A3 is the only perfect form in
    # dimension 3 up to equivalence (Voronoi), so the subsets of S0 meet every orbit.
    reps: Dict[int, List[Simplex]] = {}
    stabs: Dict[int, List[List[Mat3]]] = {}
    for q in range(4):
        size = 6 - q
        subs = [tuple(sorted(s)) for s in itertools.combinations(S0, size) if is_interior(s)]
        q_reps: List[Simplex] = []
        for s in subs:
            if not any(find_sl3_maps(r, s) for r in q_reps):
                q_reps.append(s)
        reps[q] = q_reps
        q_stabs: List[List[Mat3]] = []
        for r in q_reps:
            stab = find_sl3_maps(r, r)
            verify_is_group(stab, r)
            q_stabs.append(stab)
        stabs[q] = q_stabs
    return reps, stabs


def compute_boundary_terms(
    reps: Dict[int, List[Simplex]], h_choice: int = 0
) -> Dict[Tuple[int, int], List[Tuple[int, int, int, Mat3]]]:
    """Express d(sigma_i) via orbit representatives: (j_prev, eps_k, chi_sign, h_k^{-1})."""
    d_terms: Dict[Tuple[int, int], List[Tuple[int, int, int, Mat3]]] = {}
    for q in (1, 2, 3):
        for i, sigma in enumerate(reps[q]):
            bd = boundary_W(sigma)
            terms = []
            for tau, eps in bd.items():
                matched = False
                for j, rep_prev in enumerate(reps[q - 1]):
                    hs = find_sl3_maps(rep_prev, tau)
                    if hs:
                        h = hs[h_choice % len(hs)]
                        terms.append((j, eps, chi_sigma(rep_prev, h), inv3(h)))
                        matched = True
                        break
                if not matched:
                    raise RuntimeError(f"Boundary face {tau} of {sigma} did not match any orbit rep.")
            d_terms[(q, i)] = terms
    return d_terms


# ---------------------------------------------------------------------------
# Sym^m(Q^3) representation and equivariant chain complex (C_*, D)
# ---------------------------------------------------------------------------


def monomials(m: int) -> List[Tuple[int, int, int]]:
    """Return the canonical monomial basis {(a, b, c) : a + b + c = m} of Sym^m(Q^3)."""
    return [(a, b, m - a - b) for a in range(m, -1, -1) for b in range(m - a, -1, -1)]


def rho_fmpz_mat(m: int, g: Mat3) -> flint.fmpz_mat:
    """Construct the exact integer matrix rho_m(g) acting on Sym^m(Q^3)."""
    mons = monomials(m)
    idx = {mon: k for k, mon in enumerate(mons)}
    d = len(mons)
    lin_forms = [
        [(1, 0, 0, g[0][0]), (0, 1, 0, g[1][0]), (0, 0, 1, g[2][0])],
        [(1, 0, 0, g[0][1]), (0, 1, 0, g[1][1]), (0, 0, 1, g[2][1])],
        [(1, 0, 0, g[0][2]), (0, 1, 0, g[1][2]), (0, 0, 1, g[2][2])],
    ]
    lin_forms = [[t for t in lin if t[3] != 0] for lin in lin_forms]

    poly: Dict[Tuple[int, int, int], Dict[Tuple[int, int, int], int]] = {
        (0, 0, 0): {(0, 0, 0): 1}
    }
    for a in range(m + 1):
        for b in range(m - a + 1):
            for c in range(m - a - b + 1):
                if (a, b, c) == (0, 0, 0):
                    continue
                if c > 0:
                    prev, lin = poly[(a, b, c - 1)], lin_forms[2]
                elif b > 0:
                    prev, lin = poly[(a, b - 1, c)], lin_forms[1]
                else:
                    prev, lin = poly[(a - 1, b, c)], lin_forms[0]
                cur: Dict[Tuple[int, int, int], int] = {}
                for (pa, pb, pc), pval in prev.items():
                    for da, db, dc, lval in lin:
                        key = (pa + da, pb + db, pc + dc)
                        cur[key] = cur.get(key, 0) + pval * lval
                poly[(a, b, c)] = {k: v for k, v in cur.items() if v != 0}

    mat = flint.fmpz_mat(d, d)
    for col, mon in enumerate(mons):
        for key, val in poly[mon].items():
            mat[idx[key], col] = val
    return mat


def _is_zero_fmpq(mat: flint.fmpq_mat) -> bool:
    """Return True iff every rational entry of mat is zero."""
    return all(e == 0 for e in mat.entries())


class EquivariantComplex:
    """Exact equivariant chain complex (C_*, D) over Q for degree m."""

    def __init__(
        self,
        m: int,
        reps: Dict[int, List[Simplex]],
        stabs: Dict[int, List[List[Mat3]]],
        d_terms: Dict[Tuple[int, int], List[Tuple[int, int, int, Mat3]]],
    ) -> None:
        """Build stabiliser-twisted coinvariant spaces C_q, differentials D_q, and H_q(m)."""
        self.m = m
        self.reps = reps
        self.mons = monomials(m)
        self.mon_idx = {mon: k for k, mon in enumerate(self.mons)}
        self.d_m = len(self.mons)

        self._rho_z_cache: Dict[Mat3, flint.fmpz_mat] = {}
        self._rho_q_cache: Dict[Mat3, flint.fmpq_mat] = {}

        self.B_basis: Dict[int, List[flint.fmpq_mat]] = {}
        self.Pi_proj: Dict[int, List[flint.fmpq_mat]] = {}
        self.dim_C: List[int] = [0, 0, 0, 0]

        for q in range(4):
            self.B_basis[q] = []
            self.Pi_proj[q] = []
            for i in range(len(reps[q])):
                stab = stabs[q][i]
                rep = reps[q][i]
                e_sum = flint.fmpz_mat(self.d_m, self.d_m)
                for g in stab:
                    sgn = chi_sigma(rep, g)
                    mg = self.get_rho_z(g)
                    e_sum = e_sum + mg if sgn == 1 else e_sum - mg
                e_q = flint.fmpq_mat(e_sum) * flint.fmpq(1, len(stab))
                if not _is_zero_fmpq(e_q * e_q - e_q):
                    raise AssertionError(f"Averaging projector not idempotent at m={m}, q={q}, i={i}")
                rref_mat, rk = e_q.transpose().rref()
                pivs = []
                col = 0
                for r in range(rk):
                    while rref_mat[r, col] == 0:
                        col += 1
                    pivs.append(col)
                b_mat = flint.fmpq_mat(self.d_m, rk)
                pi_mat = flint.fmpq_mat(rk, self.d_m)
                for r in range(rk):
                    for c in range(self.d_m):
                        b_mat[c, r] = rref_mat[r, c]
                        pi_mat[r, c] = e_q[pivs[r], c]
                self.B_basis[q].append(b_mat)
                self.Pi_proj[q].append(pi_mat)
                self.dim_C[q] += rk

        self.D: Dict[int, flint.fmpq_mat] = {}
        for q in (1, 2, 3):
            d_mat = flint.fmpq_mat(self.dim_C[q - 1], self.dim_C[q])
            row_offs = [0]
            for j in range(len(reps[q - 1])):
                row_offs.append(row_offs[-1] + self.B_basis[q - 1][j].ncols())
            col_off = 0
            for i in range(len(reps[q])):
                ci = self.B_basis[q][i].ncols()
                if ci > 0:
                    for j, eps, sgn, h_inv in d_terms[(q, i)]:
                        rj = self.B_basis[q - 1][j].ncols()
                        if rj == 0:
                            continue
                        blk = (
                            self.Pi_proj[q - 1][j]
                            * self.get_rho_q(h_inv)
                            * self.B_basis[q][i]
                        ) * (eps * sgn)
                        for r in range(rj):
                            for c in range(ci):
                                d_mat[row_offs[j] + r, col_off + c] += blk[r, c]
                col_off += ci
            self.D[q] = d_mat

        for q in (2, 3):
            if not _is_zero_fmpq(self.D[q - 1] * self.D[q]):
                raise AssertionError(f"D_{q-1} * D_{q} != 0 at m={m}")

        self.ranks = {1: self.D[1].rank(), 2: self.D[2].rank(), 3: self.D[3].rank()}
        self.dim_H = [
            self.dim_C[0] - self.ranks[1],
            self.dim_C[1] - self.ranks[1] - self.ranks[2],
            self.dim_C[2] - self.ranks[2] - self.ranks[3],
            self.dim_C[3] - self.ranks[3],
        ]
        chi_c = sum(((-1) ** q) * self.dim_C[q] for q in range(4))
        chi_h = sum(((-1) ** q) * self.dim_H[q] for q in range(4))
        if chi_c != chi_h:
            raise AssertionError(f"Euler char mismatch at m={m}: chi(C)={chi_c} != chi(H)={chi_h}")

    def get_rho_z(self, g: Mat3) -> flint.fmpz_mat:
        """Return cached integer representation matrix rho_m(g)."""
        if g not in self._rho_z_cache:
            self._rho_z_cache[g] = rho_fmpz_mat(self.m, g)
        return self._rho_z_cache[g]

    def get_rho_q(self, g: Mat3) -> flint.fmpq_mat:
        """Return cached rational representation matrix rho_m(g) over Q."""
        if g not in self._rho_q_cache:
            self._rho_q_cache[g] = flint.fmpq_mat(self.get_rho_z(g))
        return self._rho_q_cache[g]

    def push_2chain(
        self, push_terms: Sequence[Tuple[int, flint.fmpq, Mat3]], v_vec: flint.fmpq_mat
    ) -> flint.fmpq_mat:
        """Push a 2-chain sum coeff*(tau_k tensor v) from W_2 tensor N_m to C_2."""
        z = flint.fmpq_mat(self.dim_C[2], 1)
        row_offs = [0]
        for j in range(len(self.reps[2])):
            row_offs.append(row_offs[-1] + self.B_basis[2][j].ncols())
        for j, coeff_sgn, h_inv in push_terms:
            rj = self.B_basis[2][j].ncols()
            if rj == 0:
                continue
            blk = (self.Pi_proj[2][j] * self.get_rho_q(h_inv) * v_vec) * coeff_sgn
            for r in range(rj):
                z[row_offs[j] + r, 0] += blk[r, 0]
        return z

    def rank_mod_im_D3(self, cols: Sequence[flint.fmpq_mat]) -> int:
        """Return the exact dimension of span(cols) in H_2(m) = ker(D_2) / im(D_3)."""
        if not cols:
            return 0
        d3 = self.D[3]
        ncols_d3 = d3.ncols()
        mat = flint.fmpq_mat(self.dim_C[2], ncols_d3 + len(cols))
        for r in range(self.dim_C[2]):
            for c in range(ncols_d3):
                mat[r, c] = d3[r, c]
            for k, col in enumerate(cols):
                mat[r, ncols_d3 + k] = col[r, 0]
        return mat.rank() - self.ranks[3]


# ---------------------------------------------------------------------------
# Finite BFS patch on W and torus fundamental classes
# ---------------------------------------------------------------------------


def _precompute_s0_face_cones() -> Tuple[
    List[Tuple[Simplex, List[Mat3]]], List[Tuple[Simplex, List[Mat3]]]
]:
    """Precompute SL_3(Z) transforms to containing cones for size-5 and size-4 faces of S0."""
    s0_f5 = [
        (tuple(sorted(f5)), list(containing_cones(f5).values()))
        for f5 in itertools.combinations(S0, 5)
    ]
    s0_f4 = [
        (tuple(sorted(f4)), list(containing_cones(f4).values()))
        for f4 in itertools.combinations(S0, 4)
    ]
    for _, hs in s0_f5:
        if len(hs) != 2:
            raise AssertionError(f"Expected 2 cones per size-5 face of S0, got {len(hs)}")
    return s0_f5, s0_f4


_S0_F5, _S0_F4 = _precompute_s0_face_cones()


def _face_sign(superset: Simplex, subset: Simplex) -> int:
    """Return (-1)^{pos(w)} where {w} = superset \\ subset in canonical order."""
    w = (set(superset) - set(subset)).pop()
    return -1 if (superset.index(w) & 1) else 1


class WPatch:
    """Finite BFS patch of the dual complex W centered at the perfect cone P0 = S0."""

    def __init__(self, max_depth: int) -> None:
        """Expand cones up to BFS depth max_depth and index incident W_0, W_1, W_2 cells."""
        self.max_depth = max_depth
        cones: Dict[Simplex, Tuple[int, Mat3]] = {S0: (0, I3)}
        q: deque[Simplex] = deque([S0])
        while q:
            c = q.popleft()
            d, g = cones[c]
            if d >= max_depth:
                continue
            for _, hs in _S0_F5:
                for h in hs:
                    gh = matmul3(g, h)
                    nc = mat_act_simplex(gh, S0)
                    if nc not in cones:
                        cones[nc] = (d + 1, gh)
                        q.append(nc)

        cones_set = set(cones.keys())
        self.cones_set = cones_set
        self.cones_list = sorted(cones_set)
        self.cone_idx = {c: i for i, c in enumerate(self.cones_list)}

        w1_adj: Dict[Simplex, List[Simplex]] = {}
        for _, (_, g) in cones.items():
            for f5, hs in _S0_F5:
                cf5 = mat_act_simplex(g, f5)
                if cf5 in w1_adj:
                    continue
                ncs = [mat_act_simplex(matmul3(g, h), S0) for h in hs]
                if all(nc in cones_set for nc in ncs):
                    w1_adj[cf5] = ncs
        self.w1_adj = w1_adj
        self.w1_list = sorted(w1_adj.keys())
        self.w1_idx = {f: i for i, f in enumerate(self.w1_list)}

        w2_adj: Dict[Simplex, List[Tuple[Vec3, Simplex]]] = {}
        for _, (_, g) in cones.items():
            for f4, hs in _S0_F4:
                cf4 = mat_act_simplex(g, f4)
                if cf4 in w2_adj:
                    continue
                ncs = [mat_act_simplex(matmul3(g, h), S0) for h in hs]
                if all(nc in cones_set for nc in ncs):
                    ws = set()
                    for nc in ncs:
                        ws.update(nc)
                    ws -= set(cf4)
                    faces5 = []
                    for w in ws:
                        f5 = tuple(sorted(cf4 + (w,)))
                        if f5 not in w1_adj:
                            raise AssertionError(f"Missing W1 face {f5} for W2 face {cf4}")
                        faces5.append((w, f5))
                    w2_adj[cf4] = faces5
        self.w2_adj = w2_adj
        self.w2_list = sorted(w2_adj.keys())

    @property
    def sizes(self) -> Dict[str, int]:
        """Return cell counts {"depth", "W0", "W1", "W2"} of this patch."""
        return {
            "depth": self.max_depth,
            "W0": len(self.cones_list),
            "W1": len(self.w1_list),
            "W2": len(self.w2_list),
        }

    def solve_1chain(self, g: Mat3) -> Optional[Dict[Simplex, flint.fmpq]]:
        """Find c_g in W_1(patch) with d_1(c_g) = g x0 - x0, verified exactly over Q."""
        target = mat_act_simplex(g, S0)
        if target not in self.cones_set:
            return None
        target_sgn = chi_sigma(S0, g)

        # Prefer a minimal-support BFS path so g' * c stays inside a small patch.
        adj: Dict[Simplex, List[Tuple[Simplex, Simplex, int, int]]] = {}
        for f5, (c1, c2) in self.w1_adj.items():
            s1, s2 = _face_sign(c1, f5), _face_sign(c2, f5)
            adj.setdefault(c1, []).append((c2, f5, s1, s2))
            adj.setdefault(c2, []).append((c1, f5, s2, s1))

        parent: Dict[Simplex, Optional[Tuple[Simplex, Simplex, int, int]]] = {S0: None}
        q: deque[Simplex] = deque([S0])
        while q:
            u = q.popleft()
            if u == target:
                break
            for v, f5, su, sv in adj.get(u, ()):
                if v not in parent:
                    parent[v] = (u, f5, su, sv)
                    q.append(v)

        chain: Optional[Dict[Simplex, flint.fmpq]] = None
        if target in parent:
            cand: Dict[Simplex, int] = {}
            cur = target
            need = target_sgn
            while cur != S0:
                info = parent[cur]
                assert info is not None
                u, f5, su, sv = info
                coeff = need // sv
                cand[f5] = cand.get(f5, 0) + coeff
                need = -coeff * su
                cur = u
            if need == 1:
                chain = {k: flint.fmpq(v) for k, v in cand.items() if v != 0}

        if chain is None:
            entries = [
                (self.cone_idx[c], j, _face_sign(c, f5))
                for j, f5 in enumerate(self.w1_list)
                for c in self.w1_adj[f5]
            ]
            rhs = (
                {self.cone_idx[S0]: target_sgn - 1}
                if target == S0
                else {self.cone_idx[target]: target_sgn, self.cone_idx[S0]: -1}
            )
            rhs = {k: v for k, v in rhs.items() if v != 0}
            sol = _solve_linear_rref(len(self.cones_list), len(self.w1_list), entries, rhs)
            if sol is None:
                return None
            chain = {self.w1_list[idx]: val for idx, val in sol.items()}

        bd = flint.fmpq_mat(len(self.cones_list), 1)
        for f5, coeff in chain.items():
            for c in self.w1_adj[f5]:
                bd[self.cone_idx[c], 0] += coeff * _face_sign(c, f5)
        expected = flint.fmpq_mat(len(self.cones_list), 1)
        expected[self.cone_idx[target], 0] += target_sgn
        expected[self.cone_idx[S0], 0] -= 1
        if not _is_zero_fmpq(bd - expected):
            raise AssertionError("Exact verification of d_1 c_g == g x0 - x0 failed.")
        return chain

    def solve_2chain(self, rhs: Dict[Simplex, flint.fmpq]) -> Optional[Dict[Simplex, flint.fmpq]]:
        """Solve d_2 s = rhs exactly over Q inside W_2(patch)."""
        if any(f not in self.w1_idx for f in rhs):
            return None
        entries = []
        for j, f4 in enumerate(self.w2_list):
            for w, f5 in self.w2_adj[f4]:
                entries.append((self.w1_idx[f5], j, -1 if (f5.index(w) & 1) else 1))
        rhs_idx = {self.w1_idx[f]: v for f, v in rhs.items() if v != 0}
        sol = _solve_linear_rref(len(self.w1_list), len(self.w2_list), entries, rhs_idx)
        if sol is None:
            return None
        s_chain = {self.w2_list[idx]: val for idx, val in sol.items()}

        bd = flint.fmpq_mat(len(self.w1_list), 1)
        for f4, coeff in s_chain.items():
            for w, f5 in self.w2_adj[f4]:
                bd[self.w1_idx[f5], 0] += coeff * (-1 if (f5.index(w) & 1) else 1)
        expected = flint.fmpq_mat(len(self.w1_list), 1)
        for f5, val in rhs.items():
            expected[self.w1_idx[f5], 0] = val
        if not _is_zero_fmpq(bd - expected):
            raise AssertionError("Exact verification of d_2 s == rhs failed.")
        return s_chain


def _solve_linear_rref(
    nrows: int,
    ncols: int,
    entries: Sequence[Tuple[int, int, int]],
    rhs_dict: Dict[int, object],
) -> Optional[Dict[int, flint.fmpq]]:
    """Solve linear system M x = rhs over Q via augmented fmpq_mat RREF."""
    mat = flint.fmpq_mat(nrows, ncols + 1)
    for r, c, v in entries:
        mat[r, c] = v
    for r, v in rhs_dict.items():
        mat[r, ncols] = v
    rref, rk = mat.rref()
    pivots = []
    col = 0
    for r in range(rk):
        while col < ncols + 1 and rref[r, col] == 0:
            col += 1
        if col == ncols:
            return None
        pivots.append(col)
    return {pcol: rref[r, ncols] for r, pcol in enumerate(pivots) if rref[r, ncols] != 0}


def act_1chain(g: Mat3, chain: Dict[Simplex, flint.fmpq]) -> Dict[Simplex, flint.fmpq]:
    """Return the oriented image g * chain in W_1 for g in SL_3(Z)."""
    out: Dict[Simplex, flint.fmpq] = {}
    for f, coeff in chain.items():
        gf = mat_act_simplex(g, f)
        out[gf] = out.get(gf, flint.fmpq(0)) + coeff * chi_sigma(f, g)
    return {k: v for k, v in out.items() if v != 0}


def compute_torus_push_terms(
    g1: Mat3,
    g2: Mat3,
    reps: Dict[int, List[Simplex]],
    max_search_depth: int = 8,
    patches_cache: Optional[Dict[int, WPatch]] = None,
) -> Tuple[List[Tuple[int, flint.fmpq, Mat3]], Dict[str, int]]:
    """Solve the torus 2-chain s for commuting (g1, g2) on a BFS patch and reduce to C_2."""
    if matmul3(g1, g2) != matmul3(g2, g1):
        raise ValueError("Generators g1 and g2 do not commute.")
    for depth in range(1, max_search_depth + 1):
        if patches_cache is not None and depth in patches_cache:
            patch = patches_cache[depth]
        else:
            patch = WPatch(depth)
            if patches_cache is not None:
                patches_cache[depth] = patch
        c1 = patch.solve_1chain(g1)
        c2 = patch.solve_1chain(g2)
        if c1 is None or c2 is None:
            continue
        rhs: Dict[Simplex, flint.fmpq] = {}
        for f, v in c1.items():
            rhs[f] = rhs.get(f, flint.fmpq(0)) + v
        for f, v in act_1chain(g1, c2).items():
            rhs[f] = rhs.get(f, flint.fmpq(0)) + v
        for f, v in act_1chain(g2, c1).items():
            rhs[f] = rhs.get(f, flint.fmpq(0)) - v
        for f, v in c2.items():
            rhs[f] = rhs.get(f, flint.fmpq(0)) - v
        rhs = {k: v for k, v in rhs.items() if v != 0}
        s_chain = patch.solve_2chain(rhs)
        if s_chain is None:
            continue

        push_terms: List[Tuple[int, flint.fmpq, Mat3]] = []
        for tau, coeff in s_chain.items():
            matched = False
            for j, rep in enumerate(reps[2]):
                hs = find_sl3_maps(rep, tau)
                if hs:
                    h = hs[0]
                    push_terms.append((j, coeff * chi_sigma(rep, h), inv3(h)))
                    matched = True
                    break
            if not matched:
                raise RuntimeError(f"Simplex {tau} in s did not match any q=2 orbit rep.")
        return push_terms, patch.sizes

    raise RuntimeError(f"Failed to solve torus 2-chain within BFS depth {max_search_depth}.")


def _pair_fixed_nullspace(
    cx: EquivariantComplex, ident: flint.fmpz_mat, g1: Mat3, g2: Mat3
) -> Tuple[flint.fmpz_mat, int]:
    """Compute an exact basis of ker(rho(g1) - I) intersect ker(rho(g2) - I) in N_m."""
    d_m = cx.d_m
    d1 = cx.get_rho_z(g1) - ident
    d2 = cx.get_rho_z(g2) - ident
    stack = flint.fmpz_mat(2 * d_m, d_m)
    for r in range(d_m):
        for c in range(d_m):
            stack[r, c] = d1[r, c]
            stack[d_m + r, c] = d2[r, c]
    return stack.nullspace()


def verify_fixed_subspaces(cx: EquivariantComplex) -> None:
    """Assert exact dimensions and bases of U-fixed and U'-fixed subspaces in N_m."""
    m = cx.m
    d_m = cx.d_m
    ident = flint.fmpz_mat(d_m, d_m)
    for i in range(d_m):
        ident[i, i] = 1

    ns_u, null_u = _pair_fixed_nullspace(cx, ident, GEN_A, GEN_B)
    if null_u != 1:
        raise AssertionError(f"Expected dim(N_{m}^U) == 1, got {null_u}")
    e1_idx = cx.mon_idx[(m, 0, 0)]
    if ns_u[e1_idx, 0] == 0 or any(ns_u[r, 0] != 0 for r in range(d_m) if r != e1_idx):
        raise AssertionError(f"U-fixed subspace at m={m} is not spanned by e1^{m}")

    ns_up, null_up = _pair_fixed_nullspace(cx, ident, GEN_AP, GEN_BP)
    if null_up != m + 1:
        raise AssertionError(f"Expected dim(N_{m}^U') == {m + 1}, got {null_up}")
    for col in range(null_up):
        for r, (a, b, c) in enumerate(cx.mons):
            if c > 0 and ns_up[r, col] != 0:
                raise AssertionError(f"U'-fixed vector at m={m} depends on e3 at {(a, b, c)}")


# ---------------------------------------------------------------------------
# Per-m evaluation and CLI driver
# ---------------------------------------------------------------------------


def evaluate_degree_m(
    m: int,
    reps: Dict[int, List[Simplex]],
    stabs: Dict[int, List[List[Mat3]]],
    d_terms: Dict[Tuple[int, int], List[Tuple[int, int, int, Mat3]]],
    s_u_terms: Sequence[Tuple[int, flint.fmpq, Mat3]],
    patch_u: Dict[str, int],
    s_up_terms: Sequence[Tuple[int, flint.fmpq, Mat3]],
    patch_up: Dict[str, int],
) -> Dict[str, object]:
    """Compute exact homology, torus class ranks, and cycle checks for degree m."""
    t0 = time.perf_counter()
    cx = EquivariantComplex(m, reps, stabs, d_terms)

    # Textbook control at m = 0 (Soule): H_0(SL_3(Z); Q) = Q, H_{1,2,3} = 0
    if m == 0 and cx.dim_H != [1, 0, 0, 0]:
        raise AssertionError(f"Soule control failed at m=0: dim_H={cx.dim_H}")

    verify_fixed_subspaces(cx)

    v_u = flint.fmpq_mat(cx.d_m, 1)
    v_u[cx.mon_idx[(m, 0, 0)], 0] = 1
    z_u = cx.push_2chain(s_u_terms, v_u)
    if not _is_zero_fmpq(cx.D[2] * z_u):
        raise AssertionError(f"D_2(z_U) != 0 at m={m}")

    z_up_cols: List[flint.fmpq_mat] = []
    for a in range(m + 1):
        v = flint.fmpq_mat(cx.d_m, 1)
        v[cx.mon_idx[(a, m - a, 0)], 0] = 1
        zu = cx.push_2chain(s_up_terms, v)
        if not _is_zero_fmpq(cx.D[2] * zu):
            raise AssertionError(f"D_2(z_U') != 0 at m={m}, a={a}")
        z_up_cols.append(zu)

    t_u = cx.rank_mod_im_D3([z_u]) > 0
    r_up = cx.rank_mod_im_D3(z_up_cols)
    r_both = cx.rank_mod_im_D3([z_u] + z_up_cols)

    # Negative test: v = e2^m (and e2^{m-1} e3), neither U-fixed for m >= 1
    neg_e2m_not_cycle: Optional[bool]
    neg_e2m_e3_not_cycle: Optional[bool]
    if m >= 1:
        v_bad = flint.fmpq_mat(cx.d_m, 1)
        v_bad[cx.mon_idx[(0, m, 0)], 0] = 1
        z_bad = cx.push_2chain(s_u_terms, v_bad)
        neg_e2m_not_cycle = not _is_zero_fmpq(cx.D[2] * z_bad)
        if (m % 2 == 1 and m >= 3) and not neg_e2m_not_cycle:
            raise AssertionError(f"Expected D_2(z(e2^{m})) != 0 at odd m={m} >= 3")

        v_bad2 = flint.fmpq_mat(cx.d_m, 1)
        v_bad2[cx.mon_idx[(0, m - 1, 1)], 0] = 1
        z_bad2 = cx.push_2chain(s_u_terms, v_bad2)
        neg_e2m_e3_not_cycle = not _is_zero_fmpq(cx.D[2] * z_bad2)
    else:
        neg_e2m_not_cycle = None
        neg_e2m_e3_not_cycle = None

    elapsed = time.perf_counter() - t0
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "m": m,
        "dim_N_m": cx.d_m,
        "dims_C_q": cx.dim_C,
        "dims_H_q": cx.dim_H,
        "euler_char_C": sum(((-1) ** q) * cx.dim_C[q] for q in range(4)),
        "euler_char_H": sum(((-1) ** q) * cx.dim_H[q] for q in range(4)),
        "T_U": t_u,
        "r_U_prime": r_up,
        "r_both": r_both,
        "patch_sizes": {"U": patch_u, "U_prime": patch_up},
        "orbit_counts_per_size": {str(6 - q): len(reps[q]) for q in range(4)},
        "stabiliser_orders_per_size": {
            str(6 - q): [len(s) for s in stabs[q]] for q in range(4)
        },
        "neg_test_e2m_not_cycle": neg_e2m_not_cycle,
        "neg_test_e2m_minus_1_e3_not_cycle": neg_e2m_e3_not_cycle,
        "wall_time_s": round(elapsed, 6),
        "peak_memory_kb": int(ru.ru_maxrss),
    }


def _worker_eval(args: Tuple) -> Dict[str, object]:
    """Unpack per-degree arguments for ProcessPoolExecutor.map."""
    return evaluate_degree_m(*args)


def run_all(mmax: int, workers: int = 4, out_path: str = "results.json") -> List[Dict[str, object]]:
    """Compute homology and torus classes for m = 0..mmax and write JSON results."""
    t_total_start = time.perf_counter()
    reps, stabs = compute_orbits_and_stabilizers()
    d_terms = compute_boundary_terms(reps, h_choice=0)

    patches_cache: Dict[int, WPatch] = {}
    s_u_terms, patch_u = compute_torus_push_terms(
        GEN_A, GEN_B, reps, patches_cache=patches_cache
    )
    s_up_terms, patch_up = compute_torus_push_terms(
        GEN_AP, GEN_BP, reps, patches_cache=patches_cache
    )

    tasks = [
        (m, reps, stabs, d_terms, s_u_terms, patch_u, s_up_terms, patch_up)
        for m in range(mmax + 1)
    ]

    if workers > 1 and mmax >= 4:
        w = min(workers, 4)
        with ProcessPoolExecutor(max_workers=w) as executor:
            records = list(executor.map(_worker_eval, tasks))
    else:
        records = [_worker_eval(t) for t in tasks]

    records.sort(key=lambda r: int(r["m"]))
    for rec in records:
        print(
            f"m={rec['m']:2d} | C={rec['dims_C_q']} | H={rec['dims_H_q']} | "
            f"T_U={str(rec['T_U']):5s} | r_U'={rec['r_U_prime']} | r_both={rec['r_both']} | "
            f"neg(e2^m)={str(rec['neg_test_e2m_not_cycle']):5s} | "
            f"t={rec['wall_time_s']:.3f}s | rss={rec['peak_memory_kb']}KB",
            flush=True,
        )

    total_time = time.perf_counter() - t_total_start
    print(f"Total wall time (m=0..{mmax}): {total_time:.3f}s", flush=True)

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2)
    return records


def main() -> None:
    """Parse CLI arguments and run the homology computation."""
    parser = argparse.ArgumentParser(
        description="Exact rational homology of SL_3(Z) with coefficients Sym^m(Q^3)."
    )
    parser.add_argument("--mmax", type=int, default=25, help="Maximum degree m (default: 25)")
    parser.add_argument(
        "--workers", type=int, default=4, help="Number of worker processes (max 4)"
    )
    parser.add_argument(
        "--out", type=str, default="results.json", help="Output JSON path (default: results.json)"
    )
    args = parser.parse_args()
    if args.mmax < 0:
        raise ValueError("--mmax must be non-negative")
    if args.workers < 1 or args.workers > 4:
        raise ValueError("--workers must be between 1 and 4")
    run_all(args.mmax, workers=args.workers, out_path=args.out)


if __name__ == "__main__":
    main()
