# Rational homology of SL_3(Z) with Sym^m(Q^3) coefficients: verification code

Consistency check for the note *Transvection classes of GL_k(Z) in the lowest degree, and the absence of ghost
classes for SL_3(Z)* (Tien-Duy Nguyen). Licence: Apache-2.0.

Computes exact rational homology `H_q(SL_3(Z); Sym^m(Q^3))` (`q = 0..3`, `m = 0..25`) from the perfect-form cell complex of `Q_A3` and tests whether the transvection class `[U; e1^m]` (`U = {I + a E12 + b E13}`, the fundamental class of this rank-2 lattice tensored with `e1^m`) and the classes `[U'; v]` (`U' = {I + a E13 + b E23}`) are nonzero in `H_2`.

The dimensions agree with Theorem 16 and Remark 19 of Bajpai, Harder, Horozov and Moya Giusti, and `T_U` is `True` for every odd `m`, as Theorem 1.1 of the note predicts for `k = 3`. No proof in the note depends on it.

## Found an error?

If you find a genuine error in the note or in this code, please open an issue here or write to
tdnguyen.research@gmail.com. Once the error is confirmed, you will be thanked by name in the
Acknowledgments of the corrected version of the note and in this README, if you agree to be named.

## Requirements

- Python 3 (tested with 3.13)
- `python-flint==0.9.0` and `pytest==9.2.0` (see `requirements.txt`)

## Reproduce

Run from the root of this repository:

```bash
python ghost_sl3.py --mmax 25 --workers 4 --out results.json
```

Measured runtime and memory (`m = 0..25`, 4 workers): `17.29s` wall time, `203,256 KB` (~198 MB) peak RSS per worker.

## Tests

Run from the root of this repository:

```bash
python -m pytest -q test_ghost_sl3.py
```

All randomness (random integer and `SL_3(Z)` test matrices) uses seed `16` (`8 passed in 5.00s`).

## Output (`results.json`)

Each record in the JSON array corresponds to one degree `m`:
- `m`: Polynomial degree of `Sym^m(Q^3)`.
- `dim_N_m`: Dimension `(m+1)(m+2)/2` of `Sym^m(Q^3)`.
- `dims_C_q`: Dimensions `[dim C_0, dim C_1, dim C_2, dim C_3]` of equivariant chain spaces.
- `dims_H_q`: Exact homology dimensions `[dim H_0, dim H_1, dim H_2, dim H_3]`.
- `euler_char_C`: Alternating sum `sum (-1)^q dim C_q`.
- `euler_char_H`: Alternating sum `sum (-1)^q dim H_q` (verified equal to `euler_char_C`).
- `T_U`: Boolean indicating whether `[U; e1^m] != 0` in `H_2`.
- `r_U_prime`: Dimension of the span of `[U'; v]` in `H_2` over all `U'`-fixed `v`.
- `r_both`: Combined rank in `H_2` of `[U; e1^m]` and all `[U'; v]`.
- `patch_sizes`: BFS patch sizes (`depth`, `W0`, `W1`, `W2`) used for `U` and `U'`.
- `orbit_counts_per_size`: Number of `SL_3(Z)`-orbits of interior simplices of sizes `6, 5, 4, 3`.
- `stabiliser_orders_per_size`: Finite stabiliser orders `|Gamma_sigma|` per orbit, by simplex size.
- `neg_test_e2m_not_cycle`: Whether `D_2 z(e2^m) != 0` (`null` at `m=0`; `True` for odd `m >= 3`).
- `neg_test_e2m_minus_1_e3_not_cycle`: Whether `D_2 z(e2^{m-1} e3) != 0` (`null` at `m=0`).
- `wall_time_s`: Elapsed wall time in seconds for degree `m`.
- `peak_memory_kb`: Process `ru_maxrss` in kilobytes recorded after evaluating degree `m`.

## extras/

A small puzzle (`lr-puzzle.json` and `note.enc`; see `extras/README.md`). It is not needed to reproduce anything, and nothing in the note depends on it.
