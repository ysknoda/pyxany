"""Python API: :func:`run`, :func:`optimize` and :func:`scan` (ADR 0017).

Provisional: while the package is alpha these signatures may change between
releases.

    import pyxany

    result = pyxany.run("water.yaml", overrides={"scf.alpha": 0.75})
    if result.converged:
        print(result.energy, result.gap_ev, result.forces)
    result.write("results")          # the files 'pyxany run' writes

The functions print nothing and write nothing unless asked, leave the caller's
configuration, numba mode and timers as they were, return an unconverged
calculation as a result (``result.converged`` is False), and raise
:class:`~pyxany.config.ConfigError` for a bad input. Under MPI every rank calls
them, and ``write`` too; rank 0 alone writes.

``single_point``, ``relax`` and ``scan_points`` hold the calculations themselves
and are what the CLI commands call; they take a resolved configuration.
"""

from __future__ import annotations

import copy
import csv
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from os import PathLike
from pathlib import Path

import numpy as np

from .basis import build_basis
from .basis.sto import coverage_notes
from .config import Config, ConfigError
from .constants import ANG_TO_BOHR, EV_TO_KCAL_MOL, HARTREE_TO_EV
from .forces import compute_forces, compute_forces_fd, optimize_geometry
from .forces.optimize import OptimizationResult, write_trajectory
from .io.cube import write_cube
from .io.report import format_results
from .io.results import (
    json_safe,
    population_dict,
    result_dict,
    write_json,
    write_npz,
    write_text,
)
from .io.xyz import write_xyz
from .io.yaml_input import load_config, load_molecule
from .parallel import is_root, mpi_print, numba_mode, set_numba_mode
from .properties import dipole_moment, volumetric
from .relativity import heavy_element_warning
from .scf import run_scf
from .scf.driver import SCFResult
from .timing import REGISTRY, timer


# -- results -----------------------------------------------------------------
@dataclass(frozen=True, eq=False, repr=False)
class RunResult:
    """A single-point calculation."""

    scf: SCFResult
    config: Config                       #: the resolved settings that were used
    forces: np.ndarray | None = None     #: Ha/Bohr, or None if ``forces.enabled`` is off
    dipole: np.ndarray | None = None     #: Debye, or None if ``properties.dipole`` is off
    #: |sum F| before the net translation was projected out (grid-derivative error)
    raw_force_residual: float | None = None
    #: this calculation's timings; None while it is still being timed (CLI)
    timing: dict | None = None

    def __repr__(self) -> str:
        return (f"{type(self).__name__}({self.molecule.name!r}, energy={self.energy:.9f} Ha, "
                f"converged={self.converged})")

    @property
    def converged(self) -> bool:
        return bool(self.scf.converged)

    @property
    def energy(self) -> float:
        """Total energy, Hartree."""
        return float(self.scf.total_energy)

    @property
    def gap_ev(self) -> float:
        """HOMO-LUMO gap over both spins, eV (not finite when there is no LUMO)."""
        return float(self.scf.gap_ev())

    @property
    def molecule(self):
        return self.scf.molecule

    @cached_property
    def populations(self) -> dict:
        """The ``population`` block of :meth:`to_dict`: charges and bond orders."""
        return json_safe(population_dict(self.scf))

    def report(self) -> str:
        """The text of ``<prefix>_results.txt``."""
        return self._report

    def to_dict(self) -> dict:
        """The content of ``<prefix>_results.json``."""
        return copy.deepcopy(self._payload)

    # computed once: both repeat the bonding analysis
    @cached_property
    def _report(self) -> str:
        return format_results(self.scf, self.config, forces=self.forces, dipole=self.dipole,
                              raw_residual=self.raw_force_residual)

    @cached_property
    def _payload(self) -> dict:
        return json_safe(result_dict(
            self.scf, self.config, forces=self.forces, dipole=self.dipole,
            extra=self._extra(), raw_residual=self.raw_force_residual, timing=self.timing))

    def _extra(self) -> dict | None:
        return None

    def write(self, outdir=None) -> list[Path]:
        """Write what the command writes; returns the paths (none off rank 0).

        ``outdir`` defaults to ``output.dir`` and is created. The ``output``
        section selects the files. Without matplotlib the figures are left out.
        Under MPI every rank must call it: the cube files are evaluated by all.
        """
        fields, problems = [], []
        if volumetric.requested(self.config.output.cube):
            box, fields, problems = volumetric.evaluate(
                volumetric.State.from_scf(self.scf, self.config), self.config.output.cube)
        if self.config.runtime.verbosity:
            for line in problems:
                mpi_print(f"  [warning] {line}")
        if not is_root():
            return []
        out = _Output(self.config, outdir)
        cfg = self.config.output
        write_text(out.path("_results.txt"), self.report())
        write_xyz(out.path("_final.xyz"), self.molecule,
                  f"{self.molecule.name}  E = {self.energy:.9f} Ha")
        if cfg.json:
            write_json(out.path("_results.json"), self._payload)
        if cfg.npz:
            write_npz(out.path("_matrices.npz"), self.scf)
        if cfg.figure:
            self._figures(out)
        for f in fields:
            write_cube(out.path(f"{f.suffix}.cube"), self.molecule, box, f.values, f.title)
        if self.timing is not None:       # the CLI writes it once its own clock stops
            write_json(out.path("_timing.json"), self.timing)
        return out.written

    def _figures(self, out: _Output) -> None:
        # pyxany.plotting imports matplotlib inside its functions, so importing
        # the module succeeds without matplotlib; test for matplotlib itself.
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            if self.config.runtime.verbosity:
                mpi_print("  [note] matplotlib is not installed; skipping the figure")
            return
        from .plotting import bonding_figures, summary_figure
        from .properties import bonding

        summary_figure(self.scf, self.config, out.path("_results.png"), forces=self.forces)
        stem = out.dir / (self.config.output.prefix or self.molecule.name or "pyxany")
        out.written += map(Path, bonding_figures(bonding.analyze(self.scf, self.config),
                                                 self.scf, self.config, str(stem)))


@dataclass(frozen=True, eq=False, repr=False)
class OptimizeResult(RunResult):
    """A geometry optimization; energy, forces and ``scf`` are those of its final geometry."""

    optimization: OptimizationResult | None = None

    @property
    def converged(self) -> bool:
        """Both the forces and the final SCF met their criteria."""
        return bool(self.optimization.converged and self.scf.converged)

    @property
    def trajectory(self) -> list[dict]:
        """Each energy/gradient evaluation: step, E, f_max, scf_converged, positions (Bohr).

        Those of this call; after a restart the earlier ones are in the ledger.
        """
        return self.optimization.trajectory

    def _extra(self) -> dict:
        block = {
            "converged": bool(self.optimization.converged),
            "n_evaluations": self.optimization.n_steps,
            "energies": [float(t["E"]) for t in self.trajectory],
            "max_force": [float(t["f_max"]) for t in self.trajectory],
        }
        if self.optimization.restarted_from is not None:
            block["restarted_from"] = self.optimization.restarted_from
        return {"optimization": block}

    def write(self, outdir=None) -> list[Path]:
        """Write what ``pyxany opt`` writes; see :meth:`RunResult.write`."""
        if not is_root():
            return []
        out = _Output(self.config, outdir)
        if self.config.optimize.trajectory and (
                out.dir / f"{out.prefix}_traj.xyz" != self.optimization.trajectory_path):
            # not already streamed there while it ran
            write_trajectory(out.path("_traj.xyz"), self.molecule, self.trajectory)
        write_xyz(out.path("_final.xyz"), self.molecule,
                  f"{self.molecule.name}  optimized  E = {self.energy:.9f} Ha")
        write_text(out.path("_results.txt"), self.report())
        if self.config.output.json:
            write_json(out.path("_results.json"), self._payload)
        return out.written


@dataclass(frozen=True, eq=False, repr=False)
class ScanResult:
    """Energies along a bond length or an angle."""

    config: Config
    kind: str                            #: ``bond`` or ``angle``
    atoms: tuple[int, ...]               #: 0-based
    #: one dict per point: value, energy_hartree, converged, n_iterations
    rows: list[dict]
    timing: dict | None = None

    def __repr__(self) -> str:
        return (f"ScanResult({self.kind} {self.atoms}, {len(self.rows)} points, "
                f"converged={self.converged})")

    @property
    def unit(self) -> str:
        return "Angstrom" if self.kind == "bond" else "degrees"

    @property
    def values(self) -> np.ndarray:
        return np.array([r["value"] for r in self.rows])

    @property
    def energies(self) -> np.ndarray:
        """Total energies, Hartree."""
        return np.array([r["energy_hartree"] for r in self.rows])

    @property
    def converged(self) -> bool:
        """Every point converged."""
        return all(r["converged"] for r in self.rows)

    @property
    def minimum(self) -> dict | None:
        """The row of lowest energy among the converged points, if any."""
        good = [r for r in self.rows if r["converged"]]
        return min(good, key=lambda r: r["energy_hartree"]) if good else None

    def write(self, outdir=None) -> list[Path]:
        """Write ``<prefix>_scan.csv``; see :meth:`RunResult.write`."""
        if not is_root():
            return []
        out = _Output(self.config, outdir)
        with open(out.path("_scan.csv"), "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        return out.written


class _Output:
    """Names the files of one ``write`` call and remembers them."""

    def __init__(self, config, outdir) -> None:
        self.dir = Path(config.output.dir if outdir is None else outdir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.prefix = config.output.prefix
        self.written: list[Path] = []

    def path(self, suffix: str) -> Path:
        self.written.append(self.dir / f"{self.prefix}{suffix}")
        return self.written[-1]


# -- public functions --------------------------------------------------------
def run(config, *, overrides: dict | None = None, restart=None, checkpoint=None,
        verbosity: int | None = None) -> RunResult:
    """Single-point SCF with forces and properties.

    config      a :class:`~pyxany.config.Config`, the path of a YAML input, or a
                mapping with the same keys. ``molecule.structure`` is relative to
                the YAML file, and to the working directory for a mapping.
    overrides   ``{"scf.alpha": 0.75}``, as ``--set`` does
    restart     checkpoint file to start from
    checkpoint  file to keep the SCF state in (none by default)
    verbosity   0 (default) prints nothing, 1 and more print as the CLI does. The
                input's own ``runtime.verbosity`` applies to the CLI; here it
                counts only when given in ``overrides``.
    """
    return _call(config, overrides, verbosity,
                 lambda cfg, mol: single_point(cfg, mol, restart=restart, checkpoint=checkpoint))


def optimize(config, *, overrides: dict | None = None, restart=None, checkpoint=None,
             resumable: bool = False, verbosity: int | None = None) -> OptimizeResult:
    """Geometry optimization, controlled by the ``optimize`` section; see :func:`run`.

    resumable   keep ``<prefix>_opt.jsonl``, ``_traj.xyz`` and ``_scf.npz`` in
                ``output.dir`` while it runs, as ``pyxany opt`` does
    restart     True continues the optimization recorded there (and implies
                ``resumable``); a file is an SCF checkpoint that seeds the first
                density
    """
    stream = resumable or restart is True

    def body(cfg, mol):
        path = checkpoint
        if stream and path is None:
            path = Path(cfg.output.dir) / f"{cfg.output.prefix}_scf.npz"
        return relax(cfg, mol, restart=restart, checkpoint=path, stream=stream)
    return _call(config, overrides, verbosity, body)


def scan(config, coord: str, start: float, stop: float, steps: int = 11, *,
         overrides: dict | None = None, restart=None, checkpoint=None,
         verbosity: int | None = None) -> ScanResult:
    """SCF energies at ``steps`` values from ``start`` to ``stop``; see :func:`run`.

    ``coord`` is ``"bond:i,j"`` (Angstrom) or ``"angle:i,j,k"`` (degrees), with
    0-based atom indices.
    """
    def body(cfg, mol):
        return scan_points(cfg, mol, coord, start, stop, steps, restart=restart,
                           checkpoint=checkpoint, printing=bool(cfg.runtime.verbosity))
    return _call(config, overrides, verbosity, body)


def _call(config, overrides, verbosity, body):
    """Resolve the input, run ``body``, and put the process-wide state back."""
    mode = numba_mode()
    try:
        cfg = _resolve(config, overrides or {}, verbosity)
        select_backend(cfg.runtime.numba)
        with REGISTRY.isolated(enabled=cfg.output.timing):
            with timer("total"):
                result = body(cfg, load_structure(cfg))
            timing = REGISTRY.to_dict() if cfg.output.timing else None
        return replace(result, timing=timing)
    except FileNotFoundError as exc:      # charges, checkpoint: an input error, as in the CLI
        raise ConfigError(str(exc)) from exc
    finally:
        set_numba_mode(mode)


def _resolve(config, overrides: dict, verbosity: int | None) -> Config:
    if isinstance(config, (str, PathLike)):
        cfg = load_config(config)
    elif isinstance(config, Mapping):
        cfg = Config.from_dict(copy.deepcopy(dict(config)))
    elif isinstance(config, Config):
        cfg = copy.deepcopy(config)
        for derived in ("_embedding_charges", "_pseudo_zeta"):
            cfg.__dict__.pop(derived, None)   # the settings may have changed since
    else:
        raise ConfigError("expected a Config, a path to a YAML input or a mapping; "
                          f"got {type(config).__name__}")
    if verbosity is not None:
        cfg.runtime.verbosity = verbosity
    elif "runtime.verbosity" not in overrides:
        cfg.runtime.verbosity = 0
    cfg.apply_overrides({k: v for k, v in overrides.items()
                         if verbosity is None or k != "runtime.verbosity"})
    return cfg


# -- shared with the CLI -----------------------------------------------------
def select_backend(mode: str) -> None:
    try:
        set_numba_mode(mode)
    except RuntimeError as exc:
        raise ConfigError(str(exc)) from None


def load_structure(cfg: Config):
    """Read the structure, check what refers to its atoms, derive terminator exponents."""
    molecule = load_molecule(cfg)
    bad = [p for p in cfg.properties.overlap_population.get("pairs", [])
           if max(p) >= len(molecule) or p[0] == p[1]]
    if bad:
        raise ConfigError(f"properties.overlap_population.pairs {bad}: atom indices are "
                          f"0-based and must name two different atoms of the "
                          f"{len(molecule)} in {cfg.molecule.structure}")
    if any(a.is_pseudo for a in molecule):
        from .basis.pseudo_h import derive_exponents

        cfg._pseudo_zeta = derive_exponents(molecule, cfg.scf.alpha_for("H"),
                                            cfg.grid.atom["n_points"])
    if cfg.runtime.verbosity:
        # here, not in run_scf: an optimization or a scan runs many SCFs
        for line in heavy_element_warning(molecule) + coverage_notes(molecule, cfg.basis.set):
            mpi_print(line)
    return molecule


def make_basis(cfg: Config, molecule):
    return build_basis(molecule, cfg, getattr(cfg, "_pseudo_zeta", None))


def single_point(cfg: Config, molecule, *, restart=None, checkpoint=None) -> RunResult:
    """The calculation of :func:`run`."""
    verbosity = cfg.runtime.verbosity
    basis = make_basis(cfg, molecule)
    volumetric.check_request(cfg.output.cube, molecule, cfg, len(basis))
    scf = run_scf(molecule, basis, cfg, verbose=verbosity, restart=restart,
                  checkpoint_path=checkpoint)
    forces = residual = dipole = None
    if cfg.forces.enabled:
        if cfg.forces.method == "finite_difference":
            forces = compute_forces_fd(molecule, cfg, step=cfg.forces.fd_step, verbose=verbosity)
        else:
            forces = compute_forces(scf, cfg)
            residual = compute_forces.last_translation_residual
    if cfg.properties.dipole:
        dipole = dipole_moment(molecule, scf.grid, scf.terms.density(scf.P))
    return RunResult(scf, cfg, forces, dipole, residual)


def relax(cfg: Config, molecule, *, restart=None, checkpoint=None, stream: bool) -> OptimizeResult:
    """The calculation of :func:`optimize`; ``stream`` records each step in output.dir."""
    cfg.optimize.enabled = True
    res = optimize_geometry(molecule, cfg, verbose=cfg.runtime.verbosity, restart=restart,
                            checkpoint_path=checkpoint, stream=stream)
    return OptimizeResult(res.scf, cfg, res.forces, None, res.raw_force_residual,
                          optimization=res)


def scan_points(cfg: Config, molecule, coord: str, start: float, stop: float, steps: int, *,
                restart=None, checkpoint=None, printing: bool) -> ScanResult:
    """The calculation of :func:`scan`."""
    kind, indices = parse_coord(coord, len(molecule))
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ConfigError(f"scan: steps must be an integer >= 1, got {steps!r}")
    values = np.linspace(start, stop, steps)
    check_range(kind, values)
    say = mpi_print if printing else (lambda *_: None)
    unit = "Angstrom" if kind == "bond" else "degrees"
    say(f"  SCAN  {kind} {indices}  from {values[0]:g} to {values[-1]:g} {unit}"
        f"  ({steps} points)")
    say(f"  {'value':>12} {'E (Ha)':>18} {'dE (kcal/mol)':>15} {'converged':>10}")
    say("  " + "-" * 60)

    rows: list[dict] = []
    guess = None
    for v in values:
        trial = molecule.copy()
        set_coord(trial, kind, indices, float(v))
        # each point starts from the previous point's density (ADR 0004)
        res = run_scf(trial, make_basis(cfg, trial), cfg, verbose=0, initial=guess,
                      restart=restart, checkpoint_path=checkpoint)
        guess, restart = {"P": res.P, "P_a": res.P_a, "P_b": res.P_b}, None
        rows.append({"value": float(v), "energy_hartree": res.total_energy,
                     "converged": bool(res.converged),
                     "n_iterations": res.n_iterations})
        e0 = rows[0]["energy_hartree"]
        say(f"  {v:>12.5f} {res.total_energy:>18.9f} "
            f"{(res.total_energy - e0) * HARTREE_TO_EV * EV_TO_KCAL_MOL:>15.4f} "
            f"{str(res.converged):>10}")
    say("  " + "-" * 60)

    result = ScanResult(cfg, kind, tuple(indices), rows)
    if best := result.minimum:
        say(f"  minimum at {best['value']:.5f} {unit}   "
            f"E = {best['energy_hartree']:.9f} Ha  (converged points only)")
    n_bad = sum(not r["converged"] for r in rows)
    if n_bad:
        # used to exit 0 and report a minimum taken from unconverged SCFs
        say(f"  [warning] the SCF did not converge at {n_bad} of {len(rows)} "
            f"points; raise scf.max_iter")
    return result


def parse_coord(spec: str, n_atoms: int):
    kind, _, rest = spec.partition(":")
    kind = kind.strip().lower()
    if kind not in ("bond", "angle"):
        raise ConfigError(f"--coord: expected 'bond:i,j' or 'angle:i,j,k', got {spec!r}")
    try:
        indices = [int(t) for t in rest.split(",")]
    except ValueError:
        raise ConfigError(f"--coord {spec!r}: atom indices must be integers") from None
    want = 2 if kind == "bond" else 3
    if (len(indices) != want or any(not 0 <= i < n_atoms for i in indices)
            or len(set(indices)) != want):
        raise ConfigError(f"--coord {spec!r}: need {want} different atom indices in "
                          f"0..{n_atoms - 1}")
    return kind, indices


def check_range(kind: str, values) -> None:
    if kind == "bond" and min(values) <= 0:
        raise ConfigError("--range: bond lengths must be > 0 Angstrom")
    if kind == "angle" and not (0 < min(values) and max(values) < 180):
        # 190 deg used to fold back to 170 while the CSV recorded 190
        raise ConfigError("--range: angles must lie strictly between 0 and 180 degrees")


def set_coord(molecule, kind: str, indices: list[int], value: float) -> None:
    """Move the last atom of ``indices`` so that the bond or angle equals ``value``."""
    pos = molecule.positions
    if kind == "bond":
        i, j = indices
        d = pos[j] - pos[i]
        unit = d / np.linalg.norm(d)
        pos[j] = pos[i] + unit * value * ANG_TO_BOHR
    else:
        i, j, k = indices
        v1 = pos[i] - pos[j]
        v2 = pos[k] - pos[j]
        axis = np.cross(v1, v2)
        norm = np.linalg.norm(axis)
        if norm < 1e-8:
            # linear: any axis perpendicular to the bond. A fixed z axis did
            # nothing for a molecule along z (CO2 stayed at 180 deg).
            helper = np.eye(3)[int(np.argmin(np.abs(v2)))]
            axis = np.cross(v2, helper)
            axis /= np.linalg.norm(axis)
        else:
            axis = axis / norm
        current = np.degrees(np.arccos(np.clip(
            np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1)))
        pos[k] = pos[j] + _rotate(v2, axis, np.radians(value - current))
    molecule.positions = pos


def _rotate(v, axis, angle):
    """Rodrigues rotation of ``v`` about ``axis`` by ``angle`` radians."""
    c, s = np.cos(angle), np.sin(angle)
    return v * c + np.cross(axis, v) * s + axis * np.dot(axis, v) * (1.0 - c)
