"""The numba and numpy code paths must produce identical numbers."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import make_config
from pyxany.basis import build_basis
from pyxany.kernels import backend_name, numpy_impl, poisson_radial
from pyxany.scf import run_scf

SCRIPT = """
import json, sys
sys.path.insert(0, {src!r})
sys.path.insert(0, {tests!r})
from conftest import make_config, make_molecule
from pyxany.basis import build_basis
from pyxany.scf import run_scf
from pyxany.kernels import backend_name
mol = make_molecule("h2o", [("O",0,0,0.1173),("H",0,0.7572,-0.4692),("H",0,-0.7572,-0.4692)])
cfg = make_config(basis={{"set":"dz"}}, scf={{"max_iter":60,"e_tol":1e-9,"d_tol":1e-8}})
res = run_scf(mol, build_basis(mol, cfg), cfg, verbose=0)
print(json.dumps({{"backend": backend_name(), "E": res.total_energy}}))
"""


def test_poisson_backends_agree():
    from pyxany.grid.radial import log_squared_map

    r, w = log_squared_map(400, 1.0)
    rho = np.exp(-(r**2)) / np.pi**1.5
    assert np.abs(poisson_radial(r, w, rho)
                  - numpy_impl.poisson_radial(r, w, rho)).max() < 1e-14


@pytest.mark.slow
def test_total_energy_is_backend_independent(tmp_path):
    """Whether numba is active must not change a single digit of the energy."""
    root = Path(__file__).resolve().parent.parent
    script = tmp_path / "probe.py"
    script.write_text(SCRIPT.format(src=str(root), tests=str(root / "tests")))

    results = {}
    for disable in ("0", "1"):
        env = dict(os.environ, PYXANY_DISABLE_NUMBA=disable)
        out = subprocess.run([sys.executable, str(script)], capture_output=True,
                             text=True, env=env, check=True)
        payload = out.stdout.strip().splitlines()[-1]
        import json

        data = json.loads(payload)
        results[data["backend"]] = data["E"]

    assert len(results) == 2, f"both backends must be exercised, got {results}"
    energies = list(results.values())
    assert abs(energies[0] - energies[1]) < 1e-10, results


def test_backend_name_is_reported():
    assert backend_name() in ("numba", "numpy")


def test_chi_matrix_is_backend_independent(h2o):
    """Compare the active backend against the generic path on the same points."""
    from pyxany.basis.evaluate import chi_matrix
    from pyxany.basis.harmonics import solid_harmonic

    cfg = make_config(basis={"set": "dzp"})
    basis = build_basis(h2o, cfg)
    rng = np.random.default_rng(0)
    pts = rng.normal(scale=2.0, size=(500, 3))
    fast = chi_matrix(basis, h2o.positions, pts)

    slow = np.empty_like(fast)
    for mu, f in enumerate(basis):
        d = pts - h2o.positions[f.atom_idx]
        r = np.linalg.norm(d, axis=1)
        slow[:, mu] = f.g(r) * solid_harmonic(f.l, f.m, d[:, 0], d[:, 1], d[:, 2])
    assert np.abs(fast - slow).max() < 1e-13


def _numba_or_skip():
    from pyxany import kernels

    if kernels._numba() is None:
        pytest.skip("numba not installed")
    return kernels


def test_compiled_becke_weights_match_numpy():
    kernels = _numba_or_skip()
    from pyxany.grid.becke import becke_weights, size_adjustment

    rng = np.random.default_rng(1)
    C = rng.normal(size=(6, 3)) * 2.0
    radii = rng.uniform(0.5, 2.0, size=6)
    pts = C[rng.integers(0, 6, 3000)] + rng.normal(size=(3000, 3))
    owner = rng.integers(0, 6, 3000)
    ref = becke_weights(pts, C, radii)[np.arange(3000), owner]
    got = kernels.becke_own_cell(pts, owner, C, size_adjustment(radii), 3)
    assert np.abs(got - ref).max() < 1e-13


def test_compiled_becke_gradient_matches_numpy():
    kernels = _numba_or_skip()
    import pyxany.grid.becke as becke

    rng = np.random.default_rng(2)
    C = rng.normal(size=(5, 3)) * 2.0
    radii = rng.uniform(0.5, 2.0, size=5)
    pts = C[rng.integers(0, 5, 2000)] + rng.normal(size=(2000, 3))
    owner = np.argmin(np.linalg.norm(pts[:, None] - C[None], axis=2), axis=1)
    coeff = rng.normal(size=2000)
    got = kernels.own_cell_weight_gradient(pts, owner, coeff, C, becke.size_adjustment(radii), 3)
    saved = kernels.own_cell_weight_gradient
    try:
        kernels.own_cell_weight_gradient = lambda *a, **k: None   # force the numpy path
        ref = becke.own_cell_weight_gradient(pts, owner, coeff, C, radii)
    finally:
        kernels.own_cell_weight_gradient = saved
    assert np.abs(got - ref).max() < 1e-11 * max(1.0, np.abs(ref).max())


def test_compiled_hartree_summation_matches_numpy(h2o):
    kernels = _numba_or_skip()
    from pyxany.grid import build_molecular_grid
    from pyxany.integrals import coulomb

    grid = build_molecular_grid(h2o, 25, 10)
    rho = sum(float(a.Z) * np.exp(-np.sum((grid.points - a.pos) ** 2, axis=1)) for a in h2o)
    fast = coulomb.hartree_potential(grid, rho, h2o.positions, l_max=9)
    saved = kernels.hartree_evaluate
    try:
        kernels.hartree_evaluate = lambda *a, **k: None
        ref = coulomb.hartree_potential(grid, rho, h2o.positions, l_max=9)
    finally:
        kernels.hartree_evaluate = saved
    assert np.abs(fast - ref).max() < 1e-12 * np.abs(ref).max()


def test_compiled_chi_gradient_matches_numpy(h2o, monkeypatch):
    """Includes points on the nuclei, where rhat is undefined."""
    _numba_or_skip()
    import pyxany.basis.evaluate as ev

    basis = build_basis(h2o, make_config(basis={"set": "dzp"}))
    rng = np.random.default_rng(1)
    pts = np.vstack([h2o.positions, rng.normal(scale=2.0, size=(500, 3))])
    fast = ev.chi_grad_matrix(basis, h2o.positions, pts)
    monkeypatch.setattr(ev, "chi_grad_block_kernel", lambda: None)
    slow = ev.chi_grad_matrix(basis, h2o.positions, pts)
    assert np.abs(fast - slow).max() < 1e-12 * max(1.0, np.abs(slow).max())


def test_compiled_hartree_gradient_matches_finite_differences(h2o):
    """Off the first and last radial knots, where the piecewise radial
    functions have a kink and only one-sided derivatives exist."""
    _numba_or_skip()
    from pyxany.integrals.coulomb import hartree_potential

    cfg = make_config(basis={"set": "dz"})
    res = run_scf(h2o, build_basis(h2o, cfg), cfg, verbose=0)
    grid, rho, lmax = res.grid, res.terms.density(res.P), cfg.grid.l_max
    rng = np.random.default_rng(2)
    pts = np.vstack([grid.points[1::97] + 1e-3, rng.normal(scale=6.0, size=(50, 3))])
    g = hartree_potential(grid, rho, h2o.positions, l_max=lmax, eval_points=pts, gradient=True)
    h = 1e-5
    fd = np.empty_like(g)
    for x in range(3):
        e = np.zeros(3)
        e[x] = h
        vp = hartree_potential(grid, rho, h2o.positions, l_max=lmax, eval_points=pts + e)
        vm = hartree_potential(grid, rho, h2o.positions, l_max=lmax, eval_points=pts - e)
        fd[:, x] = (vp - vm) / (2 * h)
    assert np.abs(g - fd).max() < 1e-6 * max(1.0, np.abs(fd).max())


def test_analytic_hartree_gradient_leaves_forces_unchanged(h2o, monkeypatch):
    _numba_or_skip()
    import pyxany.forces.analytic as fa
    from pyxany.integrals.coulomb import hartree_potential

    cfg = make_config(basis={"set": "dz"})
    res = run_scf(h2o, build_basis(h2o, cfg), cfg, verbose=0)
    F_exact = fa.compute_forces(res, cfg, project=False)

    def no_gradient(*args, gradient=False, **kwargs):
        return None if gradient else hartree_potential(*args, **kwargs)

    monkeypatch.setattr(fa, "hartree_potential", no_gradient)
    F_fd = fa.compute_forces(res, cfg, project=False)
    assert np.abs(F_exact - F_fd).max() < 1e-7


@pytest.fixture
def every_l():
    """Slater functions with l = 0..3 on three atoms (one bare), no symmetry."""
    from conftest import make_molecule
    from pyxany.basis.types import STO

    mol = make_molecule("m", [("O", 0.0, 0.1, 0.0), ("Si", 0.4, 1.3, -0.7), ("H", 1.5, -0.2, 0.6)])
    basis = [STO(atom_idx=a, n=n, l=l, m=m, zeta=z)
             for a, shells in ((0, ((1, 0, 7.6), (2, 1, 2.2), (3, 2, 2.0))),
                               (1, ((3, 0, 1.6), (3, 1, 1.4), (4, 3, 1.9), (3, 0, 1.1))))
             for n, l, z in shells for m in range(-l, l + 1)]
    return mol, basis


def _serial(monkeypatch):
    """Send S and T through the one-pair-at-a-time routines."""
    from pyxany.integrals import overlap

    monkeypatch.setattr(overlap, "pair_kernels", lambda basis: None)


def test_pair_kernels_match_the_reference_blocks(every_l, monkeypatch):
    _numba_or_skip()
    from pyxany.integrals.overlap import build_overlap_kinetic

    mol, basis = every_l
    S, T = build_overlap_kinetic(mol, basis)
    _serial(monkeypatch)
    S0, T0 = build_overlap_kinetic(mol, basis)
    assert np.abs(S0[:9, 9:]).max() > 0.05                  # the blocks are not empty
    assert np.abs(S - S0).max() < 1e-13
    assert np.abs(T - T0).max() < 1e-12


def test_exact_pair_gradient_matches_finite_differences(every_l, monkeypatch):
    """Basis Hessians, moving sub-grid and Becke-weight terms together."""
    _numba_or_skip()
    from pyxany.integrals.overlap import build_overlap_kinetic, overlap_kinetic_gradient

    mol, basis = every_l
    rng = np.random.default_rng(4)
    P, W = rng.normal(size=(2, len(basis), len(basis)))
    P, W = P + P.T, W + W.T
    exact = overlap_kinetic_gradient(mol, basis, P, W)
    h, fd = 1e-4, np.zeros((3, 3))
    for a in range(3):
        for x in range(3):
            value = []
            for step in (h, -h):
                moved = mol.copy()
                moved[a].pos[x] += step
                S, T = build_overlap_kinetic(moved, basis)
                value.append(np.sum(P * T) - np.sum(W * S))
            fd[a, x] = (value[0] - value[1]) / (2 * h)
    assert np.abs(exact).max() > 0.1
    assert np.abs(exact - fd).max() < 1e-6 * np.abs(fd).max()
    assert np.abs(exact.sum(axis=0)).max() < 1e-12
    # what a run without numba, or with another kind of basis, uses
    _serial(monkeypatch)
    assert np.abs(overlap_kinetic_gradient(mol, basis, P, W) - exact).max() \
        < 1e-6 * np.abs(exact).max()


def test_hartree_gradient_matches_finite_differences_of_the_potential(h2o):
    """Inside the first node, between the nodes and beyond the last one."""
    _numba_or_skip()
    from pyxany.grid.molecular import grid_from_config
    from pyxany.integrals.coulomb import evaluate_hartree, hartree_multipoles

    grid = grid_from_config(h2o, make_config(grid={"n_r": 25, "n_a": 10}).grid)
    d = np.linalg.norm(grid.points - h2o.positions[1] - [0.3, 0.1, 0.2], axis=1)
    v = hartree_multipoles(grid, np.exp(-1.4 * d), 9)
    rng = np.random.default_rng(5)
    far = 1.2 * max(r[-1] for r in grid.radii)
    points = np.vstack([rng.normal(scale=2.0, size=(100, 3)),
                        far * rng.normal(size=(20, 3)) + [far, 0, 0]])

    def potential(p):
        return evaluate_hartree(p, h2o.positions, grid.radii, v, 9)

    exact = evaluate_hartree(points, h2o.positions, grid.radii, v, 9, gradient=True)
    h = 1e-4
    fd = np.stack([(potential(points + h * e) - potential(points - h * e)) / (2 * h)
                   for e in np.eye(3)], axis=1)
    assert np.abs(exact - fd).max() < 1e-6 * np.abs(fd).max()
    # inside the first node of the oxygen (r_0 ~ 1e-5 Bohr)
    r0 = grid.radii[0][0]
    inside = h2o.positions[0] + 0.5 * r0 * np.array([[1.0, 0.3, 0.2], [-0.2, 0.9, 0.1]])
    h = 0.05 * r0
    fd = np.stack([(potential(inside + h * e) - potential(inside - h * e)) / (2 * h)
                   for e in np.eye(3)], axis=1)
    got = evaluate_hartree(inside, h2o.positions, grid.radii, v, 9, gradient=True)
    assert np.abs(got - fd).max() < 1e-5
    at_nucleus = evaluate_hartree(h2o.positions, h2o.positions, grid.radii, v, 9)
    near = evaluate_hartree(h2o.positions + 1e-9, h2o.positions, grid.radii, v, 9)
    assert np.abs(at_nucleus - near).max() < 1e-7


def test_compiled_alpha_field_matches_numpy():
    """alpha(r) and its force term, compiled (ADR 0012 P0) vs the numpy loops."""
    from pyxany.molecule import Atom, Molecule
    from pyxany.parallel import numba_enabled, set_numba_mode
    from pyxany.scf import alpha_field as af

    if not numba_enabled():
        pytest.skip("numba not available")
    rng = np.random.default_rng(3)
    els = ["Si", "H", "O", "Ga"]
    mol = Molecule([Atom.from_element(els[i % 4], rng.uniform(-5, 5, 3)) for i in range(9)])
    table = {"Si": 0.72, "H": 0.97, "O": 0.74, "Ga": 0.70}

    class Cfg:
        uniform_alpha = None

        def alpha_for(self, e):
            return table[e]

    cfg = Cfg()
    alphas = af.atom_alphas(mol, cfg)
    pts = rng.uniform(-8, 8, (3000, 3))
    owner = rng.integers(0, len(mol), 3000)
    coeff = rng.normal(size=3000)
    fast = (af.alpha_on_points(pts, mol, cfg),
            af.alpha_mixture_gradient(pts, owner, coeff, mol, alphas))
    try:
        set_numba_mode("off")
        slow = (af.alpha_on_points(pts, mol, cfg),
                af.alpha_mixture_gradient(pts, owner, coeff, mol, alphas))
    finally:
        set_numba_mode("auto")
    assert np.abs(fast[0] - slow[0]).max() < 1e-12
    assert np.abs(fast[1] - slow[1]).max() < 1e-10 * max(1.0, np.abs(slow[1]).max())
