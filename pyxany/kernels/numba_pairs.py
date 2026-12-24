"""Compiled two-center S/T blocks and their gradient, parallel over atom pairs.

Same quadrature as integrals/twocenter.py (two atom-centered grids joined by a
two-atom Becke partition) for Slater functions, but every pair is one task for
one thread: a single pair is too small a job to split over threads (ADR 0021
C4). tests/test_backends.py pins these kernels to the numpy routines.
"""

from __future__ import annotations

import numba as nb
import numpy as np

from ..basis.harmonics import MAX_L, index_of
from .numba_impl import (
    _COEFFS,
    _COUNTS,
    _OFFSETS,
    _POWERS,
    _smooth_step,
    _smooth_step_and_derivative,
)

#: Points handled together: long enough for SIMD, short enough for the L1 cache.
_BATCH = 64
_N_LM = (MAX_L + 1) ** 2
#: Pairs per task handed to a thread.
PAIRS_PER_TASK = 4


@nb.njit(cache=True, fastmath=True)
def _evaluate(first, last, norms, zetas, powers_n, lm_index, x, r, n, hessian, Y, pw, rad, out,
              offsets, counts, coeffs, powers):
    """``out[j, c, :n]`` = value, gradient (and Hessian) of functions ``first..last``.

    ``x[:, :n]`` and ``r[:n]`` are the points relative to the atom. Components:
    0 value; 1-3 gradient; 4-9 Hessian xx, yy, zz, xy, xz, yz. The formulas are
    those of ``_chi_grad_block`` in numba_impl.py and their derivative.
    """
    for a in range(3):
        for k in range(n):
            pw[a, 0, k] = 1.0
        for p in range(1, MAX_L + 1):
            for k in range(n):
                pw[a, p, k] = pw[a, p - 1, k] * x[a, k]
    done = np.zeros(_N_LM, dtype=np.bool_)
    n_comp = 10 if hessian else 4
    for j in range(first, last):
        i = lm_index[j]
        if not done[i]:                       # solid harmonic, shared by the shells
            done[i] = True
            Y[i, :n_comp, :n] = 0.0
            for t in range(offsets[i], offsets[i] + counts[i]):
                c = coeffs[t]
                p0 = powers[t, 0]
                p1 = powers[t, 1]
                p2 = powers[t, 2]
                for k in range(n):
                    Y[i, 0, k] += c * pw[0, p0, k] * pw[1, p1, k] * pw[2, p2, k]
                if p0 > 0:
                    for k in range(n):
                        Y[i, 1, k] += c * p0 * pw[0, p0 - 1, k] * pw[1, p1, k] * pw[2, p2, k]
                if p1 > 0:
                    for k in range(n):
                        Y[i, 2, k] += c * p1 * pw[0, p0, k] * pw[1, p1 - 1, k] * pw[2, p2, k]
                if p2 > 0:
                    for k in range(n):
                        Y[i, 3, k] += c * p2 * pw[0, p0, k] * pw[1, p1, k] * pw[2, p2 - 1, k]
                if not hessian:
                    continue
                if p0 > 1:
                    f = c * p0 * (p0 - 1)
                    for k in range(n):
                        Y[i, 4, k] += f * pw[0, p0 - 2, k] * pw[1, p1, k] * pw[2, p2, k]
                if p1 > 1:
                    f = c * p1 * (p1 - 1)
                    for k in range(n):
                        Y[i, 5, k] += f * pw[0, p0, k] * pw[1, p1 - 2, k] * pw[2, p2, k]
                if p2 > 1:
                    f = c * p2 * (p2 - 1)
                    for k in range(n):
                        Y[i, 6, k] += f * pw[0, p0, k] * pw[1, p1, k] * pw[2, p2 - 2, k]
                if p0 > 0 and p1 > 0:
                    f = c * p0 * p1
                    for k in range(n):
                        Y[i, 7, k] += f * pw[0, p0 - 1, k] * pw[1, p1 - 1, k] * pw[2, p2, k]
                if p0 > 0 and p2 > 0:
                    f = c * p0 * p2
                    for k in range(n):
                        Y[i, 8, k] += f * pw[0, p0 - 1, k] * pw[1, p1, k] * pw[2, p2 - 1, k]
                if p1 > 0 and p2 > 0:
                    f = c * p1 * p2
                    for k in range(n):
                        Y[i, 9, k] += f * pw[0, p0, k] * pw[1, p1 - 1, k] * pw[2, p2 - 1, k]
        # radial part g = N r^p e^(-z r), h = g'/r, q = h'/r; shared by the m of a shell
        p = powers_n[j]
        z = zetas[j]
        if j == first or z != zetas[j - 1] or p != powers_n[j - 1] or norms[j] != norms[j - 1]:
            for k in range(n):
                inv = 1.0 / max(r[k], 1e-14)
                g = norms[j] * np.exp(-z * r[k])
                for _ in range(p):
                    g *= r[k]
                u = p * inv - z                          # g'/g
                rad[0, k] = g
                rad[1, k] = g * u * inv
                rad[2, k] = g * (u * u - p * inv * inv - u * inv) * inv * inv
        o = j - first
        S = Y[i]
        for k in range(n):
            out[o, 0, k] = rad[0, k] * S[0, k]
        for a in range(3):
            for k in range(n):
                out[o, 1 + a, k] = rad[1, k] * x[a, k] * S[0, k] + rad[0, k] * S[1 + a, k]
        if hessian:
            for a in range(3):
                for k in range(n):
                    out[o, 4 + a, k] = (rad[2, k] * x[a, k] * x[a, k] * S[0, k]
                                        + rad[1, k] * (S[0, k] + 2.0 * x[a, k] * S[1 + a, k])
                                        + rad[0, k] * S[4 + a, k])
            for c, a, b in ((7, 0, 1), (8, 0, 2), (9, 1, 2)):
                for k in range(n):
                    out[o, c, k] = (rad[2, k] * x[a, k] * x[b, k] * S[0, k]
                                    + rad[1, k] * (x[a, k] * S[1 + b, k] + x[b, k] * S[1 + a, k])
                                    + rad[0, k] * S[c, k])


@nb.njit(cache=True)
def _points(own, other, centers, radial_r, i_r, dirs, i_dir, n, x, r):
    """Points ``i_dir..i_dir+n`` of one shell of ``own``, relative to both atoms."""
    rad = radial_r[own, i_r]
    for a in range(3):
        shift = centers[own, a] - centers[other, a]
        for k in range(n):
            x[0, a, k] = rad * dirs[i_dir + k, a]
            x[1, a, k] = x[0, a, k] + shift
    for s in range(2):
        for k in range(n):
            r[s, k] = np.sqrt(x[s, 0, k] ** 2 + x[s, 1, k] ** 2 + x[s, 2, k] ** 2)


@nb.njit(parallel=True, cache=True, fastmath=True)
def _overlap_kinetic(pairs, centers, starts, order, norms, zetas, powers_n, lm_index, radial_r,
                     radial_w, dirs, w_ang, size_a, stiffness, S, T,
                     offsets, counts, coeffs, powers):
    widest = 0
    for i in range(len(starts) - 1):
        widest = max(widest, starts[i + 1] - starts[i])
    n_dir = len(dirs)
    for q in nb.prange(len(pairs)):
        x = np.empty((2, 3, _BATCH))
        r = np.empty((2, _BATCH))
        w = np.empty(_BATCH)
        Y = np.empty((_N_LM, 10, _BATCH))
        pw = np.empty((3, MAX_L + 1, _BATCH))
        rad = np.empty((3, _BATCH))
        fa = np.empty((widest, 10, _BATCH))
        fb = np.empty((widest, 10, _BATCH))
        A = pairs[q, 0]
        B = pairs[q, 1]
        na = starts[A + 1] - starts[A]
        n_b = starts[B + 1] - starts[B]
        s_blk = np.zeros((na, n_b))
        t_blk = np.zeros((na, n_b))
        R = np.sqrt((centers[A, 0] - centers[B, 0]) ** 2 + (centers[A, 1] - centers[B, 1]) ** 2
                    + (centers[A, 2] - centers[B, 2]) ** 2)
        for side in range(2):
            own = A if side == 0 else B
            other = B if side == 0 else A
            for i_r in range(radial_r.shape[1]):
                for i_dir in range(0, n_dir, _BATCH):
                    n = min(_BATCH, n_dir - i_dir)
                    _points(own, other, centers, radial_r, i_r, dirs, i_dir, n, x, r)
                    for k in range(n):
                        mu = (r[0, k] - r[1, k]) / R
                        # two cells only, so s(nu_AB) + s(nu_BA) = 1
                        w[k] = radial_w[own, i_r] * w_ang[i_dir + k] * _smooth_step(
                            mu + size_a[own, other] * (1.0 - mu * mu), stiffness)
                    sa = side
                    _evaluate(starts[A], starts[A + 1], norms, zetas, powers_n, lm_index, x[sa],
                              r[sa], n, False, Y, pw, rad, fa, offsets, counts, coeffs, powers)
                    _evaluate(starts[B], starts[B + 1], norms, zetas, powers_n, lm_index,
                              x[1 - sa], r[1 - sa], n, False, Y, pw, rad, fb,
                              offsets, counts, coeffs, powers)
                    for i in range(na):
                        for c in range(4):
                            for k in range(n):
                                fa[i, c, k] *= w[k]
                        for j in range(n_b):
                            s = 0.0
                            t = 0.0
                            for k in range(n):
                                s += fa[i, 0, k] * fb[j, 0, k]
                                t += (fa[i, 1, k] * fb[j, 1, k] + fa[i, 2, k] * fb[j, 2, k]
                                      + fa[i, 3, k] * fb[j, 3, k])
                            s_blk[i, j] += s
                            t_blk[i, j] += 0.5 * t
        for i in range(na):
            for j in range(n_b):
                S[order[starts[A] + i], order[starts[B] + j]] = s_blk[i, j]
                T[order[starts[A] + i], order[starts[B] + j]] = t_blk[i, j]


@nb.njit(parallel=True, cache=True, fastmath=True)
def _overlap_kinetic_gradient(pairs, centers, starts, order, norms, zetas, powers_n, lm_index,
                              radial_r, radial_w, dirs, w_ang, size_a, stiffness, P, W, out,
                              offsets, counts, coeffs, powers):
    widest = 0
    for i in range(len(starts) - 1):
        widest = max(widest, starts[i + 1] - starts[i])
    n_dir = len(dirs)
    for q in nb.prange(len(pairs)):
        x = np.empty((2, 3, _BATCH))
        r = np.empty((2, _BATCH))
        Y = np.empty((_N_LM, 10, _BATCH))
        pw = np.empty((3, MAX_L + 1, _BATCH))
        rad = np.empty((3, _BATCH))
        fixed = np.empty((widest, 10, _BATCH))
        moving = np.empty((widest, 10, _BATCH))
        U = np.empty((4, _BATCH))
        F = np.empty(_BATCH)
        dF = np.empty((3, _BATCH))
        g = np.zeros(3)
        A = pairs[q, 0]
        B = pairs[q, 1]
        R = np.sqrt((centers[A, 0] - centers[B, 0]) ** 2 + (centers[A, 1] - centers[B, 1]) ** 2
                    + (centers[A, 2] - centers[B, 2]) ** 2)
        for side in range(2):
            # A's points stay and the B functions move with R_B; B's points move
            # with B, so relative to them the A functions move the other way
            own = A if side == 0 else B
            other = B if side == 0 else A
            sign = -1.0 if side == 0 else 1.0
            a = size_a[own, other]
            for i_r in range(radial_r.shape[1]):
                for i_dir in range(0, n_dir, _BATCH):
                    n = min(_BATCH, n_dir - i_dir)
                    _points(own, other, centers, radial_r, i_r, dirs, i_dir, n, x, r)
                    _evaluate(starts[own], starts[own + 1], norms, zetas, powers_n, lm_index,
                              x[0], r[0], n, False, Y, pw, rad, fixed,
                              offsets, counts, coeffs, powers)
                    _evaluate(starts[other], starts[other + 1], norms, zetas, powers_n, lm_index,
                              x[1], r[1], n, True, Y, pw, rad, moving,
                              offsets, counts, coeffs, powers)
                    F[:n] = 0.0
                    dF[:, :n] = 0.0
                    for j in range(starts[other + 1] - starts[other]):
                        U[:, :n] = 0.0
                        nu = order[starts[other] + j]
                        for i in range(starts[own + 1] - starts[own]):
                            mu_ = order[starts[own] + i]
                            # P and W are symmetric; the factor 2 counts the (B, A) block
                            d = -2.0 * W[mu_, nu]
                            c = P[mu_, nu]
                            for k in range(n):
                                U[0, k] += d * fixed[i, 0, k]
                                U[1, k] += c * fixed[i, 1, k]
                                U[2, k] += c * fixed[i, 2, k]
                                U[3, k] += c * fixed[i, 3, k]
                        m = moving[j]
                        for k in range(n):
                            F[k] += (U[0, k] * m[0, k] + U[1, k] * m[1, k] + U[2, k] * m[2, k]
                                     + U[3, k] * m[3, k])
                            dF[0, k] += (U[0, k] * m[1, k] + U[1, k] * m[4, k]
                                         + U[2, k] * m[7, k] + U[3, k] * m[8, k])
                            dF[1, k] += (U[0, k] * m[2, k] + U[1, k] * m[7, k]
                                         + U[2, k] * m[5, k] + U[3, k] * m[9, k])
                            dF[2, k] += (U[0, k] * m[3, k] + U[1, k] * m[8, k]
                                         + U[2, k] * m[9, k] + U[3, k] * m[6, k])
                    for k in range(n):
                        raw = radial_w[own, i_r] * w_ang[i_dir + k]
                        mu = (r[0, k] - r[1, k]) / R
                        cell, slope = _smooth_step_and_derivative(
                            mu + a * (1.0 - mu * mu), stiffness)
                        # d cell / d R_other; the B sub-grid enters with the opposite sign
                        slope *= -sign * raw * F[k] * (1.0 - 2.0 * a * mu) / R
                        inv = 1.0 / max(r[1, k], 1e-300)
                        for c in range(3):
                            g[c] += sign * raw * cell * dF[c, k] + slope * (
                                x[1, c, k] * inv + mu * (centers[own, c] - centers[other, c]) / R)
        for c in range(3):
            out[q, c] = g[c]


def _pack(molecule, basis, pairs, radii, n_r, n_a, stiffness):
    """The kernels' common arguments: functions sorted by atom, radial and angular grids."""
    from ..grid.angular import spherical_product
    from ..grid.becke import size_adjustment
    from ..grid.radial import treutler_ahlrichs_m4

    atom_of = np.array([f.atom_idx for f in basis], np.int64)
    order = np.argsort(atom_of, kind="stable").astype(np.int64)
    starts = np.searchsorted(atom_of[order], np.arange(len(molecule) + 1)).astype(np.int64)
    fs = [basis[m] for m in order]
    r, w = (np.array(v) for v in zip(*(treutler_ahlrichs_m4(n_r, R) for R in radii), strict=True))
    dirs, w_ang = spherical_product(n_a)
    return (np.asarray(pairs, np.int64).reshape(-1, 2),
            np.ascontiguousarray(molecule.positions, np.float64), starts, order,
            np.array([f.norm for f in fs], float), np.array([f.zeta for f in fs], float),
            np.array([f.n - 1 - f.l for f in fs], np.int64),
            np.array([index_of(f.l, f.m) for f in fs], np.int64),
            np.ascontiguousarray(r), np.ascontiguousarray(w * r * r),
            np.ascontiguousarray(dirs), np.ascontiguousarray(w_ang),
            size_adjustment(np.asarray(radii, float)), int(stiffness))


def overlap_kinetic(molecule, basis, pairs, radii, n_r, n_a, stiffness, S, T) -> None:
    """Write the blocks ``S[A, B]`` and ``T[A, B]`` of every pair (A, B)."""
    args = _pack(molecule, basis, pairs, radii, n_r, n_a, stiffness)
    with nb.parallel_chunksize(PAIRS_PER_TASK):
        _overlap_kinetic(*args, S, T, _OFFSETS, _COUNTS, _COEFFS, _POWERS)


def overlap_kinetic_gradient(molecule, basis, pairs, radii, n_r, n_a, stiffness, P, W):
    """``d/dR_B [tr(P T) - tr(W S)]`` of every pair (A, B), shape (n_pairs, 3)."""
    args = _pack(molecule, basis, pairs, radii, n_r, n_a, stiffness)
    out = np.empty((len(args[0]), 3))
    with nb.parallel_chunksize(PAIRS_PER_TASK):
        _overlap_kinetic_gradient(*args, np.ascontiguousarray(P), np.ascontiguousarray(W), out,
                                  _OFFSETS, _COUNTS, _COEFFS, _POWERS)
    return out
