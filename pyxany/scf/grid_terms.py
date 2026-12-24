"""Grid-integrated matrices, either from a cached chi or in bounded-memory chunks.

The chi matrix is ``(n_grid_points x n_basis)``.  For a few hundred atoms in a
polarized basis that is tens of gigabytes on one rank, so it cannot always be
held.  Two strategies, chosen from the memory budget:

**cached**  build chi once and reuse it for every term.  Fastest, and what a
molecule-sized job should do.

**chunked** walk the grid in blocks, accumulating the ``n_basis x n_basis``
matrices as we go.  Memory drops from ``O(N_grid n_basis)`` to
``O(chunk n_basis)``; chi is evaluated twice per SCF iteration (once to build
the density the Hartree solver needs, once to contract the potentials) instead
of once, which is the price of the bound.

Both paths must produce identical numbers -- ``tests/test_chunking.py`` asserts
it on a real SCF.

**block-sparse** (``grid.basis_cutoff > 0``, ADR 0009) splits the grid into
spatially compact blocks (median bisection) and keeps, per block, only the
basis functions that can exceed the cutoff anywhere in it (one reach per
function, ADR 0021 C1). Each block's products then cost ``n_active^2`` instead
of ``n_basis^2``; the dropped values are below the cutoff by construction.
Blocks are cached when their total size fits the budget, otherwise rebuilt on
every pass.
"""

from __future__ import annotations

import numpy as np

from ..basis.evaluate import chi_matrix
from ..parallel import allreduce_array
from ..timing import timer


class GridTerms:
    """Evaluates density and potential matrices on the grid.

    ``chunk_size=None`` caches chi; an integer processes that many points at a
    time and never materializes the whole thing.
    """

    def __init__(self, basis, molecule, grid, chunk_size: int | None = None,
                 cutoff: float = 0.0, budget_mb: float = 4096.0):
        self.basis = basis
        self.molecule = molecule
        self.grid = grid
        self.chunk_size = chunk_size
        self.n_basis = len(basis)
        self.cutoff = float(cutoff)
        self._chi = None
        self._sparse = None
        if self.cutoff > 0:
            with timer("scf.chi"):
                self._sparse = SparseBlocks(basis, molecule, grid.local_points, self.cutoff,
                                            budget_mb)
            return
        if chunk_size is None:
            with timer("scf.chi"):
                self._chi = chi_matrix(basis, molecule.positions, grid.local_points)

    # -- introspection -----------------------------------------------------
    @property
    def cached(self) -> bool:
        if self._sparse is not None:
            return self._sparse.cached
        return self._chi is not None

    @property
    def sparsity(self) -> dict | None:
        """Block-sparse statistics, or None for the dense paths."""
        return None if self._sparse is None else self._sparse.stats()

    @property
    def chi(self) -> np.ndarray | None:
        """The cached chi matrix, or None when running chunked."""
        return self._chi

    def blocks(self):
        """Yield ``(chi_block, weights_block)`` covering this rank's grid slice."""
        if self._chi is not None:
            yield self._chi, self.grid.local_weights
            return
        positions = self.molecule.positions
        for points, weights in self.grid.chunks(self.chunk_size):
            yield chi_matrix(self.basis, positions, points), weights

    def point_blocks(self, chunk: int):
        """Yield ``(point indices, active functions, chi block)`` over the grid slice.

        The blocks and the dropped functions are those of :meth:`density`, so a
        derivative summed over them is the derivative of what the SCF computed.
        ``chunk`` bounds the points per block of the dense paths.
        """
        if self._sparse is not None:
            yield from self._sparse.blocks()
            return
        every = np.arange(self.n_basis)
        points = self.grid.local_points
        for start in range(0, len(points), chunk):
            idx = np.arange(start, min(start + chunk, len(points)))
            yield idx, every, (self._chi[idx] if self._chi is not None else
                               chi_matrix(self.basis, self.molecule.positions, points[idx]))

    # -- quantities --------------------------------------------------------
    def density(self, P: np.ndarray) -> np.ndarray:
        """rho on this rank's grid slice."""
        if self._sparse is not None:
            rho = np.zeros(self.grid.n_local)     # points no function reaches stay 0
            for idx, act, chi in self._sparse.blocks():
                rho[idx] = np.einsum("km,km->k", chi @ P[np.ix_(act, act)], chi)
            return rho
        rho = np.empty(self.grid.n_local)
        offset = 0
        for chi, _w in self.blocks():
            n = len(chi)
            rho[offset:offset + n] = np.einsum("km,mn,kn->k", chi, P, chi,
                                               optimize=True)
            offset += n
        return rho

    def potential_matrix(self, v: np.ndarray, reduce: bool = True) -> np.ndarray:
        """``<mu| v |nu>`` for a potential sampled on this rank's grid slice."""
        if self._sparse is not None:
            return self.potential_matrices({"v": v}, reduce=reduce)["v"]
        M = np.zeros((self.n_basis, self.n_basis))
        offset = 0
        for chi, w in self.blocks():
            n = len(chi)
            M += (chi * (w * v[offset:offset + n])[:, None]).T @ chi
            offset += n
        return allreduce_array(M) if reduce else M

    def potential_matrices(self, potentials: dict, reduce: bool = True) -> dict:
        """Several potential matrices in one pass over the grid.

        Under chunking this is what keeps the extra chi evaluations to one per
        iteration rather than one per term.
        """
        out = {k: np.zeros((self.n_basis, self.n_basis)) for k in potentials}
        if self._sparse is not None:
            w_all = self.grid.local_weights
            for idx, act, chi in self._sparse.blocks():
                ix = np.ix_(act, act)
                for key, v in potentials.items():
                    out[key][ix] += (chi * (w_all[idx] * v[idx])[:, None]).T @ chi
            if reduce:
                for m in out.values():
                    allreduce_array(m)
            return out
        offset = 0
        for chi, w in self.blocks():
            n = len(chi)
            for key, v in potentials.items():
                out[key] += (chi * (w * v[offset:offset + n])[:, None]).T @ chi
            offset += n
        if reduce:
            for m in out.values():
                allreduce_array(m)
        return out


def choose_strategy(grid, n_basis: int, setting, budget_mb: float):
    """Resolve ``grid.chunk_size`` to an explicit chunk size or None.

    ``'auto'`` caches chi when it fits a quarter of the budget (several working
    copies are alive at once) and otherwise picks the largest block that does.
    """
    if setting == "auto" or setting is None:
        return grid.choose_chunk_size(n_basis, budget_mb)
    size = int(setting)
    return None if size <= 0 or size >= grid.n_local else size


def terms_from_config(basis, molecule, grid, grid_cfg) -> tuple[GridTerms, int | None]:
    """The evaluator the ``grid`` section asks for, and its chunk size."""
    chunk = choose_strategy(grid, len(basis), grid_cfg.chunk_size, grid_cfg.memory_budget_mb)
    return GridTerms(basis, molecule, grid, chunk_size=chunk, cutoff=grid_cfg.basis_cutoff,
                     budget_mb=grid_cfg.memory_budget_mb), chunk


def function_reach(basis, molecule, tol: float) -> np.ndarray:
    """Per basis function, the distance beyond which it is < ``tol``.

    ``|chi_lm| <= |g(r)| r^l sqrt((2l+1) / 4pi)`` for every m and direction
    (addition theorem), so all functions of a shell get the same reach and the
    screening does not depend on the orientation of the axes. Radial step
    0.1 Bohr out to 120 Bohr, plus one step of margin.
    """
    r = np.arange(0.05, 120.0, 0.1)
    reach = np.zeros(len(basis))
    shells: dict[tuple, float] = {}
    counter: dict[tuple, int] = {}
    for mu, f in enumerate(basis):
        # the k-th function of this (l, m) on an atom of this species is the
        # same function on every such atom
        slot = (f.atom_idx, f.l, f.m)
        k = counter[slot] = counter.get(slot, -1) + 1
        key = (molecule[f.atom_idx].symbol, f.l, k)
        if key not in shells:
            peak = np.abs(f.g(r)) * r**f.l * np.sqrt((2 * f.l + 1) / (4.0 * np.pi))
            above = np.where(peak >= tol)[0]
            shells[key] = r[above.max()] + 0.1 if len(above) else 0.0
        reach[mu] = shells[key]
    return reach


def basis_reach(basis, molecule, tol: float) -> np.ndarray:
    """Per atom, the distance beyond which all its basis functions are < ``tol``."""
    reach = np.zeros(len(molecule))
    np.maximum.at(reach, [f.atom_idx for f in basis], function_reach(basis, molecule, tol))
    return reach


def spatial_blocks(points: np.ndarray, leaf: int = 2048) -> list[np.ndarray]:
    """Index sets of compact point blocks: bisect at the median of the longest axis."""
    out = []
    stack = [np.arange(len(points))]
    while stack:
        idx = stack.pop()
        if len(idx) <= leaf:
            out.append(np.sort(idx))
            continue
        p = points[idx]
        axis = int(np.argmax(p.max(axis=0) - p.min(axis=0)))
        order = np.argsort(p[:, axis], kind="stable")
        half = len(idx) // 2
        stack.append(idx[order[half:]])
        stack.append(idx[order[:half]])
    return out


class SparseBlocks:
    """Grid blocks with the basis functions that matter on each (ADR 0009)."""

    def __init__(self, basis, molecule, points, tol: float, budget_mb: float,
                 leaf: int = 2048):
        self.basis = basis
        self.positions = molecule.positions
        self.points = points
        reach = function_reach(basis, molecule, tol)
        atom_of = np.array([f.atom_idx for f in basis], dtype=int)
        self.layout = []                       # (point indices, active functions)
        for idx in spatial_blocks(points, leaf):
            lo, hi = points[idx].min(axis=0), points[idx].max(axis=0)
            # distance from each nucleus to the block's bounding box
            gap = np.maximum(np.maximum(lo - self.positions, self.positions - hi), 0.0)
            act = np.where(np.linalg.norm(gap, axis=1)[atom_of] < reach)[0]
            if len(act):
                self.layout.append((idx, act))
        size_mb = sum(len(i) * len(a) for i, a in self.layout) * 8 / 1024**2
        self.size_mb = size_mb
        self.cached = size_mb <= budget_mb / 4.0
        self._chi = [self._evaluate(i, a) for i, a in self.layout] if self.cached else None

    def _evaluate(self, idx, act):
        return chi_matrix([self.basis[m] for m in act], self.positions, self.points[idx])

    def blocks(self):
        """Yield ``(point indices, active function indices, chi block)``."""
        for k, (idx, act) in enumerate(self.layout):
            yield idx, act, (self._chi[k] if self._chi is not None else self._evaluate(idx, act))

    def stats(self) -> dict:
        n = sum(len(i) for i, _ in self.layout)
        kept = sum(len(i) * len(a) for i, a in self.layout)
        return {
            "blocks": len(self.layout),
            "kept_fraction": kept / max(1, n * len(self.basis)),
            "chi_mb": self.size_mb,
            "cached": self.cached,
        }
