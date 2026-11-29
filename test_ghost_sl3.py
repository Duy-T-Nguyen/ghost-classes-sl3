"""Verification suite for ghost_sl3.py."""

from __future__ import annotations

import json
from pathlib import Path
import random

import flint
import pytest

import ghost_sl3 as gs


def _rand_int_mat(rng: random.Random, bound: int = 3) -> gs.Mat3:
    return tuple(
        tuple(rng.randint(-bound, bound) for _ in range(3)) for _ in range(3)
    )  # type: ignore[return-value]


def _rand_sl3_mat(rng: random.Random, steps: int = 4) -> gs.Mat3:
    g = gs.I3
    for _ in range(steps):
        i, j = rng.sample([0, 1, 2], 2)
        k = rng.choice([-2, -1, 1, 2])
        elem = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        elem[i][j] = k
        g = gs.matmul3(g, tuple(tuple(r) for r in elem))  # type: ignore[arg-type]
    assert gs.det3(g) == 1
    return g


def test_rho_m_exact_and_multiplicative() -> None:
    rng = random.Random(16)
    for m in (0, 1, 2, 3, 5, 8, 12):
        d = (m + 1) * (m + 2) // 2
        ident = flint.fmpz_mat(d, d)
        for i in range(d):
            ident[i, i] = 1
        assert gs.rho_fmpz_mat(m, gs.I3) == ident

        for _ in range(4):
            g = _rand_int_mat(rng, bound=3)
            h = _rand_int_mat(rng, bound=3)
            gh = gs.matmul3(g, h)
            assert gs.rho_fmpz_mat(m, gh) == gs.rho_fmpz_mat(m, g) * gs.rho_fmpz_mat(m, h)

        s = _rand_sl3_mat(rng)
        assert gs.rho_fmpz_mat(m, s) * gs.rho_fmpz_mat(m, gs.inv3(s)) == ident


def test_s0_minimal_vectors_and_independence() -> None:
    assert len(gs.S0) == 6
    for v in gs.S0:
        assert gs.quad_norm_a3(v) == 2
        assert gs.norm_vec(v) == v
    mat = flint.fmpq_mat([list(gs.r_sym2(v)) for v in gs.S0])
    assert mat.rank() == 6


def test_containing_cones_and_star() -> None:
    rng = random.Random(16)
    size5_subs = [
        tuple(sorted(sub))
        for sub in __import__("itertools").combinations(gs.S0, 5)
        if gs.is_interior(sub)
    ]
    assert len(size5_subs) == 6
    for sub in size5_subs:
        cones = gs.containing_cones(sub)
        assert len(cones) == 2
        for g in (_rand_sl3_mat(rng), gs.GEN_A, gs.GEN_B, gs.GEN_BP):
            gsub = gs.mat_act_simplex(g, sub)
            assert len(gs.containing_cones(gsub)) == 2

    # Star of S0's size-3 interior rep contains size 3..6 interior simplices
    reps, _ = gs.compute_orbits_and_stabilizers()
    st3 = gs.star(reps[3][0])
    assert reps[3][0] in st3
    assert all(gs.is_interior(tau) for tau in st3)
    assert any(len(tau) == 6 for tau in st3)

    # Non-interior simplex raises ValueError
    with pytest.raises(ValueError):
        gs.containing_cones(((1, 0, 0), (0, 1, 0), (1, 1, 0)))


def test_orbits_and_stabilisers_are_groups() -> None:
    rng = random.Random(16)
    reps, stabs = gs.compute_orbits_and_stabilizers()
    assert [len(reps[q]) for q in range(4)] == [1, 1, 2, 1]
    assert [len(s) for s in stabs[0]] == [24]
    assert [len(s) for s in stabs[1]] == [8]
    assert sorted(len(s) for s in stabs[2]) == [12, 24]
    assert [len(s) for s in stabs[3]] == [24]

    for q in range(4):
        for rep, stab in zip(reps[q], stabs[q]):
            gs.verify_is_group(stab, rep)
            g = _rand_sl3_mat(rng)
            img = gs.mat_act_simplex(g, rep)
            maps = gs.find_sl3_maps(rep, img)
            assert len(maps) == len(stab)


def test_dd_zero_and_well_defined_on_coinvariants() -> None:
    reps, stabs = gs.compute_orbits_and_stabilizers()
    for q in range(4):
        for rep in reps[q]:
            gs.verify_dd_zero_on_star(rep)

    d_terms_0 = gs.compute_boundary_terms(reps, h_choice=0)
    d_terms_1 = gs.compute_boundary_terms(reps, h_choice=1)
    d_terms_last = gs.compute_boundary_terms(reps, h_choice=-1)

    for m in (0, 1, 2, 3, 5, 6, 9, 10):
        cx0 = gs.EquivariantComplex(m, reps, stabs, d_terms_0)
        cx1 = gs.EquivariantComplex(m, reps, stabs, d_terms_1)
        cx_last = gs.EquivariantComplex(m, reps, stabs, d_terms_last)
        for q in (1, 2, 3):
            assert cx0.D[q] == cx1.D[q]
            assert cx0.D[q] == cx_last.D[q]

        # Test independence of lift x -> x + (chi(g) rho(g) y - y) for q=1..3
        for q in (1, 2, 3):
            row_offs = [0]
            for j in range(len(reps[q - 1])):
                row_offs.append(row_offs[-1] + cx0.B_basis[q - 1][j].ncols())
            col_off = 0
            for i, rep in enumerate(reps[q]):
                ci = cx0.B_basis[q][i].ncols()
                if ci == 0:
                    continue
                for g in stabs[q][i]:
                    sgn_g = gs.chi_sigma(rep, g)
                    rel_mat = cx0.get_rho_q(g) * sgn_g - flint.fmpq_mat(
                        [[1 if r == c else 0 for c in range(cx0.d_m)] for r in range(cx0.d_m)]
                    )
                    # Push boundary of (rep tensor rel_mat) to C_{q-1}; must be 0!
                    bd_rel = flint.fmpq_mat(cx0.dim_C[q - 1], cx0.d_m)
                    for j, eps, sgn_h, h_inv in d_terms_0[(q, i)]:
                        rj = cx0.B_basis[q - 1][j].ncols()
                        if rj == 0:
                            continue
                        blk = (cx0.Pi_proj[q - 1][j] * cx0.get_rho_q(h_inv) * rel_mat) * (
                            eps * sgn_h
                        )
                        for r in range(rj):
                            for c in range(cx0.d_m):
                                bd_rel[row_offs[j] + r, c] += blk[r, c]
                    assert all(e == 0 for e in bd_rel.entries())
                col_off += ci


def test_soule_and_euler_characteristic() -> None:
    reps, stabs = gs.compute_orbits_and_stabilizers()
    d_terms = gs.compute_boundary_terms(reps, h_choice=0)
    cx0 = gs.EquivariantComplex(0, reps, stabs, d_terms)
    assert cx0.dim_H == [1, 0, 0, 0]

    for m in range(11):
        cx = gs.EquivariantComplex(m, reps, stabs, d_terms)
        chi_c = sum(((-1) ** q) * cx.dim_C[q] for q in range(4))
        chi_h = sum(((-1) ** q) * cx.dim_H[q] for q in range(4))
        assert chi_c == chi_h


def test_transvection_classes_and_negative_test() -> None:
    reps, stabs = gs.compute_orbits_and_stabilizers()
    d_terms = gs.compute_boundary_terms(reps, h_choice=0)
    patches_cache = {}
    s_u_terms, patch_u = gs.compute_torus_push_terms(
        gs.GEN_A, gs.GEN_B, reps, patches_cache=patches_cache
    )
    s_up_terms, patch_up = gs.compute_torus_push_terms(
        gs.GEN_AP, gs.GEN_BP, reps, patches_cache=patches_cache
    )
    assert patch_u["W0"] > 0 and patch_up["W0"] > 0

    for m in range(8):
        rec = gs.evaluate_degree_m(
            m, reps, stabs, d_terms, s_u_terms, patch_u, s_up_terms, patch_up
        )
        assert rec["r_U_prime"] == 0
        assert rec["T_U"] == (m % 2 == 1)
        assert rec["r_both"] == (1 if m % 2 == 1 else 0)
        if m in (3, 5, 7):
            assert rec["neg_test_e2m_not_cycle"] is True
        if m == 6:
            assert rec["neg_test_e2m_minus_1_e3_not_cycle"] is True


def test_results_json_complete() -> None:
    res_path = Path(__file__).parent / "results.json"
    assert res_path.exists(), "results.json must be generated before final validation"
    data = json.loads(res_path.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    assert [r["m"] for r in data] == list(range(26))
    assert data[0]["dims_H_q"] == [1, 0, 0, 0]
    required_keys = {
        "m",
        "dims_H_q",
        "dims_C_q",
        "T_U",
        "r_U_prime",
        "r_both",
        "orbit_counts_per_size",
        "stabiliser_orders_per_size",
        "patch_sizes",
        "wall_time_s",
        "peak_memory_kb",
        "neg_test_e2m_not_cycle",
    }
    for rec in data:
        assert required_keys.issubset(rec.keys())
        assert rec["euler_char_C"] == rec["euler_char_H"]
        if rec["m"] >= 3 and rec["m"] % 2 == 1:
            assert rec["neg_test_e2m_not_cycle"] is True
