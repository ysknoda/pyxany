"""Orbitals, densities and the electrostatic potential on a box of points (ADR 0019).

Works from a finished SCF or from its checkpoint, through the same code, so
both give the same cube files.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from ..basis.evaluate import chi_matrix
from ..config import ConfigError
from ..integrals.coulomb import evaluate_hartree, hartree_multipoles, nuclear_potential
from ..io.cube import Box
from ..parallel import allreduce_array, local_slice
from ..timing import timer

#: the switches of ``output.cube``, besides ``orbitals``
QUANTITIES = ("density", "spin_density", "difference_density", "esp")

_ORBITAL = re.compile(r"(?:homo(?:-(\d+))?|lumo(?:\+(\d+))?|([1-9]\d*))(?:_([ab]))?", re.I)


@dataclass(frozen=True)
class Orbital:
    """One entry of ``output.cube.orbitals``."""

    spec: object
    anchor: str          #: ``homo``, ``lumo`` or ``number``
    offset: int          #: below homo, above lumo, or the 0-based number
    spin: str | None     #: ``a``, ``b`` or None: every channel

    def position(self, homo: int, lumo: int, n: int) -> int | None:
        """0-based place in order of energy, or None if there is no such level."""
        k = {"homo": homo - self.offset, "lumo": lumo + self.offset,
             "number": self.offset}[self.anchor]
        absent = (self.anchor == "homo" and homo < 0) or (self.anchor == "lumo" and lumo < 0)
        return None if absent or not 0 <= k < n else k


def parse_orbital(spec) -> Orbital:
    """``homo``, ``homo-1``, ``lumo+2`` or a 1-based number, with ``_a``/``_b`` for one spin."""
    m = None if isinstance(spec, bool) else _ORBITAL.fullmatch(str(spec).strip())
    if m is None:
        raise ConfigError(f"output.cube: cannot interpret orbital {spec!r}; write homo, homo-1, "
                          f"lumo, lumo+2 or a number from 1, followed by _a or _b for one spin")
    below, above, number, spin = m.groups()
    text = str(spec).strip().lower()
    if number:
        return Orbital(spec, "number", int(number) - 1, spin and spin.lower())
    return Orbital(spec, text[:4], int(below or above or 0), spin and spin.lower())


def requested(cube: dict) -> bool:
    return bool(cube["orbitals"]) or any(cube[q] for q in QUANTITIES)


def check_request(cube: dict, molecule, config, n_basis: int) -> None:
    """Refuse what this system cannot give, before the SCF is run for it."""
    from ..scf.driver import is_unrestricted
    from ..scf.occupations import spin_electron_counts

    open_shell = is_unrestricted(molecule, config)
    if cube["spin_density"] and not open_shell:
        raise ConfigError("output.cube: there is no spin density in a spin-restricted calculation")
    if open_shell:
        counts = dict(zip("ab", spin_electron_counts(molecule.n_electrons, molecule.multiplicity),
                          strict=True))
    else:
        counts = {"": molecule.n_electrons / 2.0}
    levels = {spin: (int(np.floor(n + 0.5)) - 1, int(np.floor(n + 0.5)), n_basis)
              for spin, n in counts.items()}
    for spec in cube["orbitals"]:
        _places(parse_orbital(spec), levels)


def _places(orbital: Orbital, levels: dict) -> list[tuple[str, int]]:
    """``(spin, position)`` of an orbital in every channel it exists in."""
    if orbital.spin and orbital.spin not in levels:
        raise ConfigError(f"output.cube: orbital {orbital.spec!r} names a spin, but the "
                          f"calculation is spin-restricted")
    found = [(spin, orbital.position(*lv)) for spin, lv in levels.items()
             if orbital.spin in (None, spin)]
    found = [(spin, k) for spin, k in found if k is not None]
    if not found:
        sizes = ", ".join(f"{lv[0] + 1} occupied of {lv[2]}{' (' + s + ')' if s else ''}"
                          for s, lv in levels.items())
        raise ConfigError(f"output.cube: there is no orbital {orbital.spec!r}; levels: {sizes}")
    return found


class Electrostatics:
    """``V(r) = sum_A Z_A/|r - R_A| - int rho(r')/|r - r'| dr' + V_embedding(r)``.

    Hartree per elementary charge, positive where a positive charge is
    repelled. ``rho`` is the electron density on the full DV grid.
    """

    def __init__(self, molecule, grid, rho, l_max: int, external=None) -> None:
        self.molecule, self.grid, self.l_max, self.external = molecule, grid, l_max, external
        self.v_radial = hartree_multipoles(grid, rho, l_max)

    def __call__(self, points: np.ndarray) -> np.ndarray:
        mol = self.molecule
        # the three terms as potential energies of an electron, hence the sign
        v = nuclear_potential(points, mol.positions, mol.charges)
        v += evaluate_hartree(points, mol.positions, self.grid.radii, self.v_radial, self.l_max)
        if self.external is not None:
            v += self.external.potential(points)
        return -v


@dataclass
class State:
    """What the volumetric quantities need of an SCF."""

    molecule: object
    basis: object
    config: object
    P: np.ndarray
    P_a: np.ndarray | None
    P_b: np.ndarray | None
    #: spin -> (eps, occupations, C); the spin is "" for a restricted run
    channels: dict[str, tuple]
    grid: object = None
    terms: object = None
    S: np.ndarray | None = None
    #: spins whose orbitals the checkpoint lacks
    missing: tuple[str, ...] = field(default=())

    @classmethod
    def from_scf(cls, r, config) -> State:
        channels = ({"a": (r.eps_a, r.occ_a, r.C_a), "b": (r.eps_b, r.occ_b, r.C_b)}
                    if r.unrestricted else {"": (r.eps, r.occupations, r.C)})
        return cls(r.molecule, r.basis, config, r.P, r.P_a, r.P_b, channels, r.grid, r.terms, r.S)

    @classmethod
    def from_checkpoint(cls, path, config, molecule, basis) -> tuple[State, object]:
        """The state and the checkpoint, after checking that they belong to the input."""
        from ..scf import checkpoint as ck
        from ..scf.driver import is_unrestricted

        unrestricted = is_unrestricted(molecule, config)
        ckpt = ck.read(path)
        ck.require_same_system(
            ckpt, ck.system_fingerprint(molecule, basis, config, unrestricted), len(basis), path)
        if not ck.same_geometry(ckpt, molecule):
            raise ConfigError(
                f"{path}: written at another geometry than {config.molecule.structure}. After "
                f"'pyxany opt', name the relaxed structure: --set "
                f"molecule.structure=<prefix>_final.xyz (relative to the input file)")
        missing: tuple[str, ...] = ()
        if not unrestricted:
            channels = {"": (ckpt.eps, ckpt.occ, ckpt.C)}
        else:
            channels = {"a": (ckpt.eps, ckpt.occ, ckpt.C)}
            if ckpt.C_b is None:
                missing = ("b",)
            else:
                channels["b"] = (ckpt.eps_b, ckpt.occ_b, ckpt.C_b)
        return cls(molecule, basis, config, ckpt.P, ckpt.P_a, ckpt.P_b, channels,
                   missing=missing), ckpt

    # -- pieces ------------------------------------------------------------
    def density_on_grid(self) -> np.ndarray:
        """The electron density on the full DV grid."""
        from ..grid.molecular import grid_from_config
        from ..scf.driver import gather_full
        from ..scf.grid_terms import terms_from_config

        if self.terms is None:
            self.grid = grid_from_config(self.molecule, self.config.grid)
            self.terms, _ = terms_from_config(self.basis, self.molecule, self.grid,
                                              self.config.grid)
        return gather_full(self.grid, self.terms.density(self.P))

    def electrostatics(self) -> Electrostatics:
        from ..embedding import from_config

        rho = self.density_on_grid()
        return Electrostatics(self.molecule, self.grid, rho, self.config.grid.l_max,
                              from_config(self.config))

    def guess_density(self) -> np.ndarray:
        """Density matrix of the superposed free atoms, as the SCF starts from."""
        from ..integrals.overlap import build_overlap_kinetic
        from ..scf.guess import rescale_to_electron_count, sad_density

        g = self.config.grid
        if self.S is None:
            self.S, _ = build_overlap_kinetic(
                self.molecule, self.basis, n_r=g.pair["n_r"], n_a=g.pair["n_a"],
                screening_tol=g.screening_tol, n_r_1c=g.one_center["n_r"])
        P = sad_density(self.molecule, self.basis, self.config.scf.alpha_for,
                        g.atom["n_points"], (g.guess["n_r"], g.guess["n_a"]))
        return rescale_to_electron_count(P, self.S, self.molecule.n_electrons)

    def orbital(self, spec) -> list[tuple[str, int, np.ndarray]]:
        """``(spin, 1-based number, coefficients)`` for one entry of ``orbitals``."""
        wanted = parse_orbital(spec)
        if wanted.spin in self.missing or (wanted.spin is None and self.missing):
            raise ConfigError(
                f"output.cube: the checkpoint holds no beta orbitals (it was written by pyxany "
                f"0.2.0a5 or older), which {spec!r} needs; ask for _a, or rewrite it with "
                f"'pyxany run --restart'")
        levels, order = {}, {}
        for spin, (eps, occ, _) in self.channels.items():
            by_energy = np.argsort(eps, kind="stable")
            by_energy = by_energy[np.isfinite(eps[by_energy])]     # dropped combinations
            # the half-filling rule of SCFResult.homo_lumo
            filled = occ[by_energy] >= (0.5 if spin else 1.0) - 1e-12
            homo = int(np.flatnonzero(filled).max(initial=-1))
            empty = np.flatnonzero(~filled)
            levels[spin] = homo, int(empty[0]) if len(empty) else -1, len(by_energy)
            order[spin] = by_energy
        return [(spin, k + 1, self.channels[spin][2][:, order[spin][k]])
                for spin, k in _places(wanted, levels)]


@dataclass
class Field:
    suffix: str          #: ``_density``, ``_mo_5``, ... of the file name
    title: str
    values: np.ndarray


def evaluate(state: State, cube: dict) -> tuple[Box, list[Field], list[str]]:
    """Every requested quantity on the box around the molecule.

    Returns the box, the fields, and a message for each orbital that does not
    exist after all. Under MPI every rank must call this; each evaluates its
    share of the points and all get the complete fields.
    """
    with timer("cube"):
        mol, basis = state.molecule, state.basis
        box = Box.around(mol, cube["spacing"], cube["margin"])
        orbitals: dict[tuple[str, int], np.ndarray] = {}
        problems = []
        for spec in cube["orbitals"]:
            try:
                orbitals.update({(s, n): c for s, n, c in state.orbital(spec)})
            except ConfigError as exc:
                problems.append(str(exc))
        matrices = []
        if cube["density"]:
            matrices.append(("_density", "electron density, e/Bohr^3", state.P))
        if cube["spin_density"]:
            matrices.append(("_spin", "spin density (alpha - beta), e/Bohr^3",
                             state.P_a - state.P_b))
        if cube["difference_density"]:
            matrices.append(("_diffdens", "density minus superposed free atoms, e/Bohr^3",
                             state.P - state.guess_density()))
        fields = [Field(f"_mo_{n}{'_' + s if s else ''}",
                        f"orbital {n}{ {'a': ' alpha', 'b': ' beta'}.get(s, '') }, Bohr^-3/2",
                        np.zeros(len(box))) for s, n in orbitals]
        n_mo = len(fields)
        fields += [Field(suffix, title, np.zeros(len(box))) for suffix, title, _ in matrices]
        potential = state.electrostatics() if cube["esp"] else None
        if potential:
            fields.append(Field("_esp", "electrostatic potential, Hartree/e", np.zeros(len(box))))
        C = np.column_stack(list(orbitals.values())) if orbitals else None

        mine = local_slice(len(box))
        step = _block_size(state.config.grid, len(basis))
        for lo in range(mine.start, mine.stop, step):
            part = slice(lo, min(lo + step, mine.stop))
            points = box.points(part)
            if n_mo or matrices:
                chi = chi_matrix(basis, mol.positions, points)
            if n_mo:
                for f, psi in zip(fields[:n_mo], (chi @ C).T, strict=True):
                    f.values[part] = psi
            for f, (_, _, P) in zip(fields[n_mo:], matrices, strict=False):
                f.values[part] = np.einsum("km,km->k", chi @ P, chi)
            if potential:
                fields[-1].values[part] = potential(points)
        for f in fields:
            allreduce_array(f.values)
        return box, fields, problems


def _block_size(grid_cfg, n_basis: int) -> int:
    """Points at a time: ``grid.chunk_size``, or what a quarter of the budget holds."""
    if isinstance(grid_cfg.chunk_size, int) and grid_cfg.chunk_size > 0:
        return grid_cfg.chunk_size
    return max(1, int(grid_cfg.memory_budget_mb / 4.0 * 1024**2 / (8 * n_basis)))
