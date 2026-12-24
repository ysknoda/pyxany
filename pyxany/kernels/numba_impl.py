"""Numba-accelerated inner loops.

Only imported when numba is installed and not disabled through
``PYXANY_DISABLE_NUMBA``.  Every kernel here must reproduce its numpy counterpart
to machine precision -- tests/test_backends.py runs the whole SCF both ways and
compares total energies.

Compilation is lazy (``cache=True``, no import-time warm-up) so that importing
``pyxany`` stays fast for the CLI subcommands that never touch a grid.
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np

from ..basis.harmonics import flat_coefficient_table, index_of

_OFFSETS, _COUNTS, _COEFFS, _POWERS = flat_coefficient_table()


@nb.njit(cache=True, fastmath=True)
def _solid_harmonic_terms(idx, dx, dy, dz, offsets, counts, coeffs, powers):
    """Evaluate one real solid harmonic from the packed monomial table."""
    acc = 0.0
    o = offsets[idx]
    for t in range(counts[idx]):
        term = coeffs[o + t]
        px = powers[o + t, 0]
        py = powers[o + t, 1]
        pz = powers[o + t, 2]
        for _ in range(px):
            term *= dx
        for _ in range(py):
            term *= dy
        for _ in range(pz):
            term *= dz
        acc += term
    return acc


@nb.njit(cache=True, parallel=True, fastmath=True)
def _chi_block(norms, zetas, powers_n, lm_index, d, r, out, cols,
               offsets, counts, coeffs, powers):
    """Fill ``out[:, cols]`` with STO values for one atom's basis functions."""
    n_pts = d.shape[0]
    n_f = norms.shape[0]
    for k in nb.prange(n_pts):
        dx = d[k, 0]
        dy = d[k, 1]
        dz = d[k, 2]
        rk = r[k]
        for j in range(n_f):
            rad = norms[j] * np.exp(-zetas[j] * rk)
            p = powers_n[j]
            for _ in range(p):
                rad *= rk
            ang = _solid_harmonic_terms(lm_index[j], dx, dy, dz,
                                        offsets, counts, coeffs, powers)
            out[k, cols[j]] = rad * ang


@nb.njit(cache=True, parallel=True, fastmath=True)
def _chi_all(centers, norms, zetas, powers_n, lm_index, points, out,
             offsets, counts, coeffs, powers):
    """``out[k, j]`` = STO ``j`` (centered at ``centers[j]``) at ``points[k]``.

    One call for functions on any number of atoms: the per-atom calls of
    :func:`_chi_block` cost a thread launch each, which dominates on small
    point blocks.
    """
    n_pts = points.shape[0]
    n_f = norms.shape[0]
    for k in nb.prange(n_pts):
        for j in range(n_f):
            dx = points[k, 0] - centers[j, 0]
            dy = points[k, 1] - centers[j, 1]
            dz = points[k, 2] - centers[j, 2]
            rk = np.sqrt(dx * dx + dy * dy + dz * dz)
            rad = norms[j] * np.exp(-zetas[j] * rk)
            for _ in range(powers_n[j]):
                rad *= rk
            out[k, j] = rad * _solid_harmonic_terms(lm_index[j], dx, dy, dz,
                                                    offsets, counts, coeffs, powers)


def chi_all(centers, norms, zetas, powers_n, l_arr, m_arr, points, out):
    """Wrapper for :func:`_chi_all` translating (l, m) into table indices."""
    lm_index = np.array([index_of(int(l), int(m)) for l, m in zip(l_arr, m_arr)], np.int64)
    _chi_all(np.ascontiguousarray(centers, np.float64),
             np.ascontiguousarray(norms, np.float64),
             np.ascontiguousarray(zetas, np.float64),
             np.ascontiguousarray(powers_n, np.int64),
             lm_index, np.ascontiguousarray(points, np.float64), out,
             _OFFSETS, _COUNTS, _COEFFS, _POWERS)


def chi_block(norms, zetas, powers_n, l_arr, m_arr, d, r, out, cols):
    """Wrapper translating (l, m) pairs into flat-table indices."""
    lm_index = np.array([index_of(int(l), int(m)) for l, m in zip(l_arr, m_arr)], np.int64)
    _chi_block(np.ascontiguousarray(norms, np.float64),
               np.ascontiguousarray(zetas, np.float64),
               np.ascontiguousarray(powers_n, np.int64),
               lm_index,
               np.ascontiguousarray(d, np.float64),
               np.ascontiguousarray(r, np.float64),
               out, np.ascontiguousarray(cols, np.int64),
               _OFFSETS, _COUNTS, _COEFFS, _POWERS)


@nb.njit(cache=True, fastmath=True)
def _ipow(x, p):
    v = 1.0
    for _ in range(p):
        v *= x
    return v


@nb.njit(cache=True, parallel=True, fastmath=True)
def _chi_grad_block(norms, zetas, powers_n, lm_index, d, r, out, cols,
                    offsets, counts, coeffs, powers):
    """Fill ``out[:, cols, :]`` with STO gradients w.r.t. the electron.

    ``grad chi = g'(r) rhat S_lm + g(r) grad S_lm`` with
    ``g = N r^p e^(-zeta r)``; ``grad S_lm`` differentiates the monomial table.
    """
    n_pts = d.shape[0]
    n_f = norms.shape[0]
    for k in nb.prange(n_pts):
        dx = d[k, 0]
        dy = d[k, 1]
        dz = d[k, 2]
        rk = r[k]
        rs = rk if rk > 1e-14 else 1e-14
        for j in range(n_f):
            e = norms[j] * np.exp(-zetas[j] * rk)
            p = powers_n[j]
            g = e * _ipow(rk, p)
            if p == 0:
                dg = -zetas[j] * e
            else:
                dg = e * (p * _ipow(rk, p - 1) - zetas[j] * _ipow(rk, p))
            idx = lm_index[j]
            o = offsets[idx]
            s = 0.0
            sx = 0.0
            sy = 0.0
            sz = 0.0
            for t in range(counts[idx]):
                c = coeffs[o + t]
                px = powers[o + t, 0]
                py = powers[o + t, 1]
                pz = powers[o + t, 2]
                mx = _ipow(dx, px)
                my = _ipow(dy, py)
                mz = _ipow(dz, pz)
                s += c * mx * my * mz
                if px > 0:
                    sx += c * px * _ipow(dx, px - 1) * my * mz
                if py > 0:
                    sy += c * py * mx * _ipow(dy, py - 1) * mz
                if pz > 0:
                    sz += c * pz * mx * my * _ipow(dz, pz - 1)
            radial = dg * s / rs
            col = cols[j]
            out[k, col, 0] = radial * dx + g * sx
            out[k, col, 1] = radial * dy + g * sy
            out[k, col, 2] = radial * dz + g * sz


def chi_grad_block(norms, zetas, powers_n, l_arr, m_arr, d, r, out, cols):
    """Gradient counterpart of :func:`chi_block` (``out`` is (n_pts, nb, 3))."""
    lm_index = np.array([index_of(int(l), int(m)) for l, m in zip(l_arr, m_arr)], np.int64)
    _chi_grad_block(np.ascontiguousarray(norms, np.float64),
                    np.ascontiguousarray(zetas, np.float64),
                    np.ascontiguousarray(powers_n, np.int64),
                    lm_index,
                    np.ascontiguousarray(d, np.float64),
                    np.ascontiguousarray(r, np.float64),
                    out, np.ascontiguousarray(cols, np.int64),
                    _OFFSETS, _COUNTS, _COEFFS, _POWERS)


@nb.njit(cache=True, fastmath=True)
def _poisson_radial_sorted(rs, ws, fs):
    n = rs.shape[0]
    V = np.empty(n)
    inner = 0.0
    for i in range(n):
        inner += ws[i] * fs[i]
        V[i] = inner / (rs[i] if rs[i] > 1e-20 else 1e-20)
    outer = 0.0
    for i in range(n - 1, -1, -1):
        V[i] += outer
        outer += ws[i] * fs[i] / (rs[i] if rs[i] > 1e-20 else 1e-20)
    return V


def poisson_radial(r, w, rho):
    """O(n) two-sweep spherical Poisson solve (same contract as the numpy one)."""
    r = np.ascontiguousarray(r, np.float64)
    w = np.ascontiguousarray(w, np.float64)
    integrand = 4.0 * np.pi * r * r * np.ascontiguousarray(rho, np.float64)
    order = np.argsort(r)
    V = _poisson_radial_sorted(r[order], w[order], integrand[order])
    out = np.empty_like(V)
    out[order] = V
    return out


@nb.njit(cache=True, parallel=True, fastmath=True)
def density_from_chi(chi, P, out):
    """rho_k = sum_{mn} P_{mn} chi_{km} chi_{kn}, without an (n_pts, nb) temporary."""
    n_pts = chi.shape[0]
    nb_ = chi.shape[1]
    for k in nb.prange(n_pts):
        acc = 0.0
        for m in range(nb_):
            cm = chi[k, m]
            if cm == 0.0:
                continue
            row = 0.0
            for n in range(nb_):
                row += P[m, n] * chi[k, n]
            acc += cm * row
        out[k] = acc


@nb.njit(cache=True)
def numerov_outward(g, h, l, m, out):
    """Integrate v'' = g v outward from the inner boundary through index m."""
    n = g.shape[0]
    for i in range(n):
        out[i] = 0.0
    inv12 = h * h / 12.0
    out[0] = 1e-30
    out[1] = out[0] * np.exp((l + 0.5) * h)
    top = m + 1 if m + 1 < n - 1 else n - 2
    for i in range(1, top + 1):
        fi = 1.0 - inv12 * g[i]
        fp = 1.0 - inv12 * g[i + 1]
        fm = 1.0 - inv12 * g[i - 1]
        out[i + 1] = ((12.0 - 10.0 * fi) * out[i] - fm * out[i - 1]) / fp
        if out[i + 1] > 1e200 or out[i + 1] < -1e200:
            for k in range(i + 2):
                out[k] *= 1e-200
    return out


@nb.njit(cache=True)
def numerov_inward(g, h, r, kappa, m, out):
    """Integrate v'' = g v inward from the outer boundary down through index m."""
    n = g.shape[0]
    for i in range(n):
        out[i] = 0.0
    inv12 = h * h / 12.0
    out[n - 1] = 1e-30
    # v = u/sqrt(r) ~ exp(-kappa r)/sqrt(r), so v[n-1]/v[n-2] carries
    # sqrt(r[n-2]/r[n-1]) -- not its reciprocal.
    decay = np.exp(-kappa * (r[n - 1] - r[n - 2])) * np.sqrt(r[n - 2] / r[n - 1])
    out[n - 2] = out[n - 1] / (decay if decay > 1e-300 else 1e-300)
    bottom = m - 1 if m - 1 > 1 else 1
    for i in range(n - 2, bottom - 1, -1):
        fi = 1.0 - inv12 * g[i]
        fp = 1.0 - inv12 * g[i + 1]
        fm = 1.0 - inv12 * g[i - 1]
        out[i - 1] = ((12.0 - 10.0 * fi) * out[i] - fp * out[i + 1]) / fm
        if out[i - 1] > 1e200 or out[i - 1] < -1e200:
            for k in range(i - 1, n):
                out[k] *= 1e-200
    return out


# --------------------------------------------------------------------------
# Becke cell weights: the O(N_atoms^2) product per point, compiled
# --------------------------------------------------------------------------
@nb.njit(cache=True, fastmath=False)
def _smooth_step(nu, stiffness):
    f = min(max(nu, -1.0), 1.0)
    for _ in range(stiffness):
        f = 1.5 * f - 0.5 * f * f * f
    return 0.5 * (1.0 - f)


@nb.njit(parallel=True, cache=True)
def becke_own_cell(points, owner, centers, a, inv_r, stiffness, out):
    """Own-cell Becke weight ``P_owner / sum_C P_C`` of every point (see grid/becke.py)."""
    n_pts = points.shape[0]
    n_at = centers.shape[0]
    for k in nb.prange(n_pts):
        dist = np.empty(n_at)
        for i in range(n_at):
            dx = points[k, 0] - centers[i, 0]
            dy = points[k, 1] - centers[i, 1]
            dz = points[k, 2] - centers[i, 2]
            dist[i] = np.sqrt(dx * dx + dy * dy + dz * dz)
        total = 0.0
        own = 0.0
        for i in range(n_at):
            p = 1.0
            for j in range(n_at):
                if i == j:
                    continue
                mu = (dist[i] - dist[j]) * inv_r[i, j]
                p *= _smooth_step(mu + a[i, j] * (1.0 - mu * mu), stiffness)
                if p == 0.0:
                    break
            total += p
            if i == owner[k]:
                own = p
        if total > 1e-300:
            out[k] = own / total
        else:  # far from everything: nearest atom takes the point
            best = 0
            for i in range(1, n_at):
                if dist[i] < dist[best]:
                    best = i
            out[k] = 1.0 if best == owner[k] else 0.0


# --------------------------------------------------------------------------
# Hartree potential: sum of every atom's multipole expansion at each point
# --------------------------------------------------------------------------
def harmonic_recursion_table(l_max):
    """``(diag, up, down)`` of the solid-harmonic recursion on the unit sphere.

    ``S_l,l = diag_l (x S_l-1,l-1 - y S_l-1,-(l-1))`` (and its sine partner),
    ``S_lm = up_lm z S_l-1,m - down_lm S_l-2,m``: the recursion of
    basis/solid_harmonics.py with its square roots taken once, not per point.
    """
    n_lm = (l_max + 1) ** 2
    diag, up, down = np.zeros(l_max + 1), np.zeros(n_lm), np.zeros(n_lm)
    for l in range(1, l_max + 1):
        diag[l] = np.sqrt((2.0 * l - 1.0) / (2.0 * l))
        for m in range(-(l - 1), l):
            c = l * l + m + l
            den = np.sqrt(l * l - m * m)
            up[c] = (2.0 * l - 1.0) / den
            if abs(m) <= l - 2:
                down[c] = np.sqrt((l - 1.0) ** 2 - m * m) / den
    return diag, up, down


#: Sums over (l, m) may be reordered (SIMD); no other fast-math assumption.
_SUM = {"reassoc", "contract", "nsz"}
#: Points handled together, so that one atom's spline table stays in cache.
_BATCH = 64


@nb.njit(cache=True)
def _segment(knots, n, r):
    """Index ``i`` with ``knots[i] <= r < knots[i + 1]``, for r inside the knots."""
    lo = 0
    hi = n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if knots[mid] <= r:
            lo = mid
        else:
            hi = mid
    return lo


@nb.njit(parallel=True, cache=True, fastmath=_SUM)
def hartree_evaluate(points, centers, knots, n_knots, coefs, v_first, v_last, l_max,
                     diag, up, down, out):
    """``V(r_k) = sum_A sum_lm v^A_lm(|r_k - R_A|) S_lm(u)`` (see integrals/coulomb.py).

    ``knots[A, :n_knots[A]]`` and ``coefs[A, :, :n_knots[A] - 1]`` are the
    cubic-spline breakpoints and coefficients (scipy's ``CubicSpline.c``
    layout) of atom A's radial multipole potentials, zero-padded to a common
    length and already multiplied by the normalization of ``Y_lm``; inside the
    first node V_l ~ r^l, beyond the last V_l ~ r^-(l+1). ``u`` is the unit
    vector from the atom to the point.
    """
    n_pts = points.shape[0]
    n_at = centers.shape[0]
    n_lm = (l_max + 1) * (l_max + 1)
    for q in nb.prange((n_pts + _BATCH - 1) // _BATCH):
        first = q * _BATCH
        last = min(n_pts, first + _BATCH)
        S = np.empty(n_lm)
        S[0] = 1.0
        for k in range(first, last):
            out[k] = 0.0
        for A in range(n_at):
            nk = n_knots[A]
            r0 = knots[A, 0]
            r_last = knots[A, nk - 1]
            for k in range(first, last):
                x = points[k, 0] - centers[A, 0]
                y = points[k, 1] - centers[A, 1]
                z = points[k, 2] - centers[A, 2]
                r = np.sqrt(x * x + y * y + z * z)
                inv = 1.0 / max(r, 1e-300)
                x *= inv
                y *= inv
                z *= inv
                for l in range(1, l_max + 1):
                    b = l * l
                    p = (l - 1) * (l - 1)
                    pc = S[p + 2 * (l - 1)]
                    ps = S[p] if l > 1 else 0.0
                    S[b + 2 * l] = diag[l] * (x * pc - y * ps)
                    S[b] = diag[l] * (y * pc + x * ps)
                    for c in range(1, 2 * l):
                        S[b + c] = up[b + c] * z * S[p + c - 1]
                    if l > 1:
                        g = (l - 2) * (l - 2)
                        for c in range(2, 2 * l - 1):
                            S[b + c] -= down[b + c] * S[g + c - 2]
                acc = 0.0
                if r < r0 or r > r_last:
                    ratio = r / r0 if r < r0 else r_last / r
                    v = v_first if r < r0 else v_last
                    f = 1.0 if r < r0 else ratio
                    for l in range(l_max + 1):
                        part = 0.0
                        for c in range(l * l, (l + 1) * (l + 1)):
                            part += v[A, c] * S[c]
                        acc += part * f
                        f *= ratio
                else:
                    i = _segment(knots[A], nk, r)
                    t = r - knots[A, i]
                    c0 = coefs[A, 0, i]
                    c1 = coefs[A, 1, i]
                    c2 = coefs[A, 2, i]
                    c3 = coefs[A, 3, i]
                    for c in range(n_lm):
                        acc += (((c0[c] * t + c1[c]) * t + c2[c]) * t + c3[c]) * S[c]
                out[k] += acc


@nb.njit(parallel=True, cache=True, fastmath=_SUM)
def hartree_evaluate_grad(points, centers, knots, n_knots, coefs, v_first, v_last, l_max,
                          diag, up, down, out):
    """Exact gradient of the potential :func:`hartree_evaluate` returns.

    Differentiates the same piecewise radial functions (cubic spline, r^l
    inside the first node, r^-(l+1) beyond the last) and carries the solid
    harmonic recursion forward with its x, y, z derivatives. With the solid
    harmonic taken at the unit vector ``u``, each term ``v_l(r) S_lm(u)`` has
    ``grad = (v_l' - l v_l / r) S_lm u + (v_l / r) (grad S_lm)(u)``.
    """
    n_pts = points.shape[0]
    n_at = centers.shape[0]
    n_lm = (l_max + 1) * (l_max + 1)
    for q in nb.prange((n_pts + _BATCH - 1) // _BATCH):
        first = q * _BATCH
        last = min(n_pts, first + _BATCH)
        S = np.empty(n_lm)
        Sx = np.zeros(n_lm)
        Sy = np.zeros(n_lm)
        Sz = np.zeros(n_lm)
        along = np.empty(n_lm)      # coefficient of S_lm u
        across = np.empty(n_lm)     # coefficient of grad S_lm
        S[0] = 1.0
        for k in range(first, last):
            out[k, 0] = 0.0
            out[k, 1] = 0.0
            out[k, 2] = 0.0
        for A in range(n_at):
            nk = n_knots[A]
            r0 = knots[A, 0]
            r_last = knots[A, nk - 1]
            for k in range(first, last):
                x = points[k, 0] - centers[A, 0]
                y = points[k, 1] - centers[A, 1]
                z = points[k, 2] - centers[A, 2]
                r = np.sqrt(x * x + y * y + z * z)
                inv = 1.0 / max(r, 1e-300)
                x *= inv
                y *= inv
                z *= inv
                for l in range(1, l_max + 1):
                    b = l * l
                    p = (l - 1) * (l - 1)
                    e = p + 2 * (l - 1)
                    f = diag[l]
                    if l > 1:
                        ps = S[p]
                        psx = Sx[p]
                        psy = Sy[p]
                        psz = Sz[p]
                    else:
                        ps = 0.0
                        psx = 0.0
                        psy = 0.0
                        psz = 0.0
                    i = b + 2 * l
                    S[i] = f * (x * S[e] - y * ps)
                    Sx[i] = f * (S[e] + x * Sx[e] - y * psx)
                    Sy[i] = f * (x * Sy[e] - ps - y * psy)
                    Sz[i] = f * (x * Sz[e] - y * psz)
                    S[b] = f * (y * S[e] + x * ps)
                    Sx[b] = f * (y * Sx[e] + ps + x * psx)
                    Sy[b] = f * (S[e] + y * Sy[e] + x * psy)
                    Sz[b] = f * (y * Sz[e] + x * psz)
                    for c in range(1, 2 * l):
                        w = up[b + c]
                        S[b + c] = w * z * S[p + c - 1]
                        Sx[b + c] = w * z * Sx[p + c - 1]
                        Sy[b + c] = w * z * Sy[p + c - 1]
                        Sz[b + c] = w * (S[p + c - 1] + z * Sz[p + c - 1])
                    if l > 1:
                        g = (l - 2) * (l - 2) - 2
                        for c in range(2, 2 * l - 1):
                            w = down[b + c]
                            S[b + c] -= w * S[g + c]
                            Sx[b + c] -= w * (2.0 * x * S[g + c] + Sx[g + c])
                            Sy[b + c] -= w * (2.0 * y * S[g + c] + Sy[g + c])
                            Sz[b + c] -= w * (2.0 * z * S[g + c] + Sz[g + c])
                if r < r0:                          # v_l = v_first (r / r0)^l
                    f = 1.0 / r0
                    across[0] = 0.0
                    along[0] = 0.0
                    for l in range(1, l_max + 1):
                        for c in range(l * l, (l + 1) * (l + 1)):
                            across[c] = v_first[A, c] * f
                            along[c] = 0.0
                        f *= r / r0
                elif r > r_last:                    # v_l = v_last (r_last / r)^(l+1)
                    f = r_last * inv * inv
                    for l in range(l_max + 1):
                        for c in range(l * l, (l + 1) * (l + 1)):
                            across[c] = v_last[A, c] * f
                            along[c] = -(2 * l + 1) * across[c]
                        f *= r_last * inv
                else:
                    i = _segment(knots[A], nk, r)
                    t = r - knots[A, i]
                    c0 = coefs[A, 0, i]
                    c1 = coefs[A, 1, i]
                    c2 = coefs[A, 2, i]
                    c3 = coefs[A, 3, i]
                    for l in range(l_max + 1):
                        for c in range(l * l, (l + 1) * (l + 1)):
                            v = (((c0[c] * t + c1[c]) * t + c2[c]) * t + c3[c]) * inv
                            across[c] = v
                            along[c] = (3.0 * c0[c] * t + 2.0 * c1[c]) * t + c2[c] - l * v
                radial = 0.0
                gx = 0.0
                gy = 0.0
                gz = 0.0
                for c in range(n_lm):
                    radial += along[c] * S[c]
                    gx += across[c] * Sx[c]
                    gy += across[c] * Sy[c]
                    gz += across[c] * Sz[c]
                out[k, 0] += gx + radial * x
                out[k, 1] += gy + radial * y
                out[k, 2] += gz + radial * z


@nb.njit(parallel=True, cache=True)
def point_charge_field(points, centers, charges, sigma, want_grad, v_out, g_out):
    """Electron potential energy of Gaussian point charges and its gradient.

    ``v = -sum_i q_i erf(d_i / sigma) / d_i``; see pyxany/embedding.py.
    """
    n_pts = points.shape[0]
    n_q = centers.shape[0]
    c = 2.0 / np.sqrt(np.pi) / sigma
    for k in nb.prange(n_pts):
        v = 0.0
        gx = 0.0
        gy = 0.0
        gz = 0.0
        for i in range(n_q):
            dx = points[k, 0] - centers[i, 0]
            dy = points[k, 1] - centers[i, 1]
            dz = points[k, 2] - centers[i, 2]
            d = np.sqrt(dx * dx + dy * dy + dz * dz)
            if d < 1e-8 * sigma:
                v -= charges[i] * c
                continue
            e = math.erf(d / sigma) / d
            v -= charges[i] * e
            if want_grad:
                de = (c * np.exp(-(d / sigma) ** 2) - e) / d
                f = -charges[i] * de / d
                gx += f * dx
                gy += f * dy
                gz += f * dz
        v_out[k] = v
        if want_grad:
            g_out[k, 0] = gx
            g_out[k, 1] = gy
            g_out[k, 2] = gz


@nb.njit(cache=True)
def _smooth_step_and_derivative(nu, stiffness):
    f = min(max(nu, -1.0), 1.0)
    df = 1.0
    for _ in range(stiffness):
        df *= 1.5 * (1.0 - f * f)
        f = 1.5 * f - 0.5 * f * f * f
    return 0.5 * (1.0 - f), -0.5 * df


@nb.njit(parallel=True, cache=True)
def own_cell_weight_gradient(points, order, starts, coeff, centers, a, stiffness, out):
    """``out[A, B] = sum_{k owned by A} coeff_k d w_A(r_k) / d R_B`` (points fixed).

    ``order[starts[A]:starts[A+1]]`` lists the points owned by atom A; each
    thread handles whole atoms, so it writes only its own ``out[A]`` rows.
    Same expressions as grid/becke.py:own_cell_weight_gradient.
    """
    n_at = centers.shape[0]
    for A in nb.prange(n_at):
        dist = np.empty(n_at)
        unit = np.empty((n_at, 3))
        P = np.empty(n_at)
        s = np.empty((n_at, n_at))
        dln = np.empty((n_at, n_at))
        for q in range(starts[A], starts[A + 1]):
            k = order[q]
            for i in range(n_at):
                d0 = points[k, 0] - centers[i, 0]
                d1 = points[k, 1] - centers[i, 1]
                d2 = points[k, 2] - centers[i, 2]
                dist[i] = np.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
                inv = 1.0 / max(dist[i], 1e-300)
                unit[i, 0] = d0 * inv
                unit[i, 1] = d1 * inv
                unit[i, 2] = d2 * inv
            for i in range(n_at):
                P[i] = 1.0
                for j in range(n_at):
                    if i == j:
                        continue
                    R0 = centers[i, 0] - centers[j, 0]
                    R1 = centers[i, 1] - centers[j, 1]
                    R2 = centers[i, 2] - centers[j, 2]
                    Rij = np.sqrt(R0 * R0 + R1 * R1 + R2 * R2)
                    mu = (dist[i] - dist[j]) / Rij
                    sv, dsv = _smooth_step_and_derivative(mu + a[i, j] * (1.0 - mu * mu),
                                                          stiffness)
                    s[i, j] = sv
                    dln[i, j] = (dsv / sv if sv > 1e-300 else 0.0) * (1.0 - 2.0 * a[i, j] * mu)
                    P[i] *= sv
            Z = 0.0
            for i in range(n_at):
                Z += P[i]
            if Z <= 1e-300:
                Z = 1.0
            w_own = P[A] / Z
            for i in range(n_at):
                pre = coeff[k] * ((1.0 if i == A else 0.0) - w_own) / Z * P[i]
                if pre == 0.0:
                    continue
                for j in range(n_at):
                    if i == j:
                        continue
                    R0 = centers[i, 0] - centers[j, 0]
                    R1 = centers[i, 1] - centers[j, 1]
                    R2 = centers[i, 2] - centers[j, 2]
                    Rij2 = R0 * R0 + R1 * R1 + R2 * R2
                    Rij = np.sqrt(Rij2)
                    mu = (dist[i] - dist[j]) / Rij
                    alpha = pre * dln[i, j]
                    # d mu / d R_i and d mu / d R_j
                    out[A, i, 0] += alpha * (-unit[i, 0] / Rij - mu * R0 / Rij2)
                    out[A, i, 1] += alpha * (-unit[i, 1] / Rij - mu * R1 / Rij2)
                    out[A, i, 2] += alpha * (-unit[i, 2] / Rij - mu * R2 / Rij2)
                    out[A, j, 0] += alpha * (unit[j, 0] / Rij + mu * R0 / Rij2)
                    out[A, j, 1] += alpha * (unit[j, 1] / Rij + mu * R1 / Rij2)
                    out[A, j, 2] += alpha * (unit[j, 2] / Rij + mu * R2 / Rij2)


# --------------------------------------------------------------------------
# Element-specific X-alpha: Becke-weighted alpha(r) and its force term
# (ADR 0011; compiled for ADR 0012 P0, where the numpy loops were projected at
# ~20 min per call for Si47H60 with alpha_hf)
# --------------------------------------------------------------------------
@nb.njit(parallel=True, cache=True)
def alpha_mix(points, centers, a, inv_r, alphas, stiffness, out):
    """``alpha(r_k) = sum_A P_A alpha_A / sum_A P_A`` (see scf/alpha_field.py)."""
    n_pts = points.shape[0]
    n_at = centers.shape[0]
    for k in nb.prange(n_pts):
        dist = np.empty(n_at)
        for i in range(n_at):
            dx = points[k, 0] - centers[i, 0]
            dy = points[k, 1] - centers[i, 1]
            dz = points[k, 2] - centers[i, 2]
            dist[i] = np.sqrt(dx * dx + dy * dy + dz * dz)
        total = 0.0
        num = 0.0
        for i in range(n_at):
            p = 1.0
            for j in range(n_at):
                if i == j:
                    continue
                mu = (dist[i] - dist[j]) * inv_r[i, j]
                p *= _smooth_step(mu + a[i, j] * (1.0 - mu * mu), stiffness)
                if p == 0.0:
                    break
            total += p
            num += p * alphas[i]
        if total > 1e-300:
            out[k] = num / total
        else:  # far from everything: the nearest atom's value, as becke_weights
            best = 0
            for i in range(1, n_at):
                if dist[i] < dist[best]:
                    best = i
            out[k] = alphas[best]


@nb.njit(parallel=True, cache=True)
def alpha_mixture_gradient(points, order, starts, coeff, centers, a, alphas, stiffness,
                           out):
    """``out[O, B] = sum_{k owned by O} coeff_k d alpha(r_k)/dR_B``, points moving
    with their owner O (scf/alpha_field.py:alpha_mixture_gradient summed over O).

    Each thread handles whole owner atoms and writes only its ``out[O]`` rows.
    """
    n_at = centers.shape[0]
    for O in nb.prange(n_at):
        dist = np.empty(n_at)
        unit = np.empty((n_at, 3))
        P = np.empty(n_at)
        r_dnu = np.empty((n_at, n_at))
        mus = np.empty((n_at, n_at))
        g = np.empty((n_at, 3))
        for q in range(starts[O], starts[O + 1]):
            k = order[q]
            for i in range(n_at):
                d0 = points[k, 0] - centers[i, 0]
                d1 = points[k, 1] - centers[i, 1]
                d2 = points[k, 2] - centers[i, 2]
                dist[i] = np.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
                inv = 1.0 / max(dist[i], 1e-300)
                unit[i, 0] = d0 * inv
                unit[i, 1] = d1 * inv
                unit[i, 2] = d2 * inv
            for c in range(n_at):
                P[c] = 1.0
                for e in range(n_at):
                    if c == e:
                        continue
                    R0 = centers[c, 0] - centers[e, 0]
                    R1 = centers[c, 1] - centers[e, 1]
                    R2 = centers[c, 2] - centers[e, 2]
                    R = np.sqrt(R0 * R0 + R1 * R1 + R2 * R2)
                    mu = (dist[c] - dist[e]) / R
                    sv, dsv = _smooth_step_and_derivative(mu + a[c, e] * (1.0 - mu * mu),
                                                          stiffness)
                    P[c] *= sv
                    ratio = dsv / sv if sv > 1e-300 else 0.0
                    r_dnu[c, e] = ratio * (1.0 - 2.0 * a[c, e] * mu)
                    mus[c, e] = mu
            Z = 0.0
            num = 0.0
            for c in range(n_at):
                Z += P[c]
                num += P[c] * alphas[c]
            if Z <= 0.0:
                Z = 1.0
            abar = num / Z
            for i in range(n_at):
                g[i, 0] = 0.0
                g[i, 1] = 0.0
                g[i, 2] = 0.0
            for c in range(n_at):
                if P[c] == 0.0:
                    continue
                for e in range(n_at):
                    if c == e:
                        continue
                    R0 = centers[c, 0] - centers[e, 0]
                    R1 = centers[c, 1] - centers[e, 1]
                    R2 = centers[c, 2] - centers[e, 2]
                    R = np.sqrt(R0 * R0 + R1 * R1 + R2 * R2)
                    coef = (alphas[c] - abar) / Z * P[c] * r_dnu[c, e] / R
                    mu = mus[c, e]
                    for x in range(3):
                        e_ce = (centers[c, x] - centers[e, x]) / R
                        g[c, x] += coef * (-unit[c, x] - mu * e_ce)
                        g[e, x] += coef * (unit[e, x] + mu * e_ce)
            ck = coeff[k]
            for x in range(3):
                total = 0.0
                for b in range(n_at):
                    out[O, b, x] += ck * g[b, x]
                    total += g[b, x]
                out[O, O, x] -= ck * total     # the owner moves the point
