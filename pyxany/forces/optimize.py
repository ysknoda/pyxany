"""Geometry optimization driven by analytic forces.

Uses scipy's L-BFGS-B on the (energy, gradient) pair.  Frozen atoms are removed
from the optimization vector entirely rather than having their gradient zeroed,
so the optimizer never spends steps on coordinates that cannot move -- this is
what makes ``--freeze-core`` (relax only the pseudo-hydrogen terminators of a
cluster) cheap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from ..basis import build_basis
from ..config import ConfigError
from ..constants import BOHR_TO_ANG
from ..io.xyz import append_frame
from ..parallel import bcast_object, is_root, mpi_print
from ..scf import run_scf
from ..timing import timer
from . import ledger as ledger_mod
from .analytic import compute_forces, project_out_translation
from .finite_difference import compute_forces_fd

#: config name -> the scipy solver actually used.  `cg` is named for what it is:
#: the option used to be called `steepest_descent` while running conjugate
#: gradient, so the banner reported a method that was never run.
SCIPY_METHOD = {"lbfgs": "L-BFGS-B", "cg": "CG"}


class _Converged(Exception):
    """Raised from the objective to stop scipy once max|F| < f_max."""


@dataclass
class OptimizationResult:
    converged: bool
    molecule: object
    energy: float
    forces: np.ndarray
    n_steps: int
    trajectory: list = field(default_factory=list)
    scf: object = None
    #: where the frames were streamed while it ran, or None
    trajectory_path: Path | None = None
    #: recorded step this invocation continued from (ADR 0018), or None
    restarted_from: int | None = None
    #: |sum F| of the reported geometry before projection (None: finite differences)
    raw_force_residual: float | None = None


def write_trajectory(path, molecule, trajectory) -> None:
    """Write recorded evaluations (``OptimizationResult.trajectory``) as .xyz frames."""
    frame = molecule.copy()
    open(path, "w").close()
    for step in trajectory:
        frame.positions = step["positions"]
        append_frame(path, frame, _frame_comment(step))


def _frame_comment(step: dict) -> str:
    return (f"step {step['step']}  E = {step['E']:.9f} Ha  "
            f"max|F| = {step['f_max']:.3e} Ha/Bohr")


def freeze_mask(molecule, freeze) -> np.ndarray:
    """Boolean mask of atoms held fixed.

    ``"none"``  nothing frozen
    ``"core"``  everything except the pseudo-hydrogen terminators
    list        the given atom indices
    """
    n = len(molecule)
    mask = np.zeros(n, dtype=bool)
    if freeze in (None, "none"):
        return mask
    if freeze == "core":
        for i, atom in enumerate(molecule):
            mask[i] = not atom.is_pseudo
        if mask.all():
            raise ConfigError(
                "optimize.freeze='core' would freeze every atom: the structure has "
                "no pseudo-hydrogen terminators to relax"
            )
        return mask
    for i in freeze:
        if not 0 <= i < n:
            raise ConfigError(f"optimize.freeze: atom index {i} out of range 0..{n - 1}")
        mask[i] = True
    return mask


def _resume(ledger_path, molecule, frozen, f_max: float, restart, checkpoint_path):
    """``(ledger or None, evaluation to start from or None, SCF checkpoint or None)``."""
    record = ledger_mod.load(ledger_path)
    if record is not None:
        ledger_mod.check(record, ledger_path, molecule, frozen)
    if restart is True:
        # rank 0 decides: on a shared file system the ranks may not agree
        found = bcast_object(checkpoint_path is not None and Path(checkpoint_path).is_file())
        restart = checkpoint_path if found else None
        if record is None and restart is None:
            raise ConfigError(f"nothing to restart: neither {ledger_path} nor an SCF "
                              f"checkpoint exists")
    return record, record and record.restart_point(f_max), restart


def optimize_geometry(molecule, config, verbose: int = 1, restart=None,
                      checkpoint_path=None, stream: bool = True) -> OptimizationResult:
    """Relax the geometry until ``max|F| < config.optimize.f_max``.

    ``stream`` keeps the ledger (and the trajectory, if ``optimize.trajectory``)
    in ``output.dir`` while it runs; without it no file is written (the Python
    API's default).

    ``restart`` is an SCF checkpoint that seeds the first density, or True for
    ``checkpoint_path`` if that exists. With ``stream`` it also continues the
    optimization recorded in the ledger, if there is one (ADR 0018).
    """
    opt_cfg = config.optimize
    frozen = freeze_mask(molecule, opt_cfg.freeze)
    moving = np.where(~frozen)[0]
    if len(moving) == 0:
        raise ConfigError("optimize: every atom is frozen, nothing to do")

    current = molecule.copy()
    state = {"n": 0, "best": None, "traj": [], "scf": None}
    # Same directory as every other output file, not the working directory.
    out_dir = Path(config.output.dir)
    ledger_path = out_dir / f"{config.output.prefix}_opt.jsonl" if stream else None
    traj_path = (out_dir / f"{config.output.prefix}_traj.xyz"
                 if stream and opt_cfg.trajectory else None)
    record = begin = None
    if restart and stream:
        record, begin, restart = _resume(ledger_path, molecule, frozen, opt_cfg.f_max,
                                         restart, checkpoint_path)
    elif restart is True:
        restart = checkpoint_path
    first_step = record.evaluations[-1]["step"] + 1 if record and record.evaluations else 1
    if begin:
        current.positions = begin["positions"]
    if stream and is_root():
        out_dir.mkdir(parents=True, exist_ok=True)
        ledger_mod.append(ledger_path, fresh=record is None, record=ledger_mod.start_record(
            molecule, frozen, begin and begin["step"]))
        if traj_path:
            # rebuilt from the ledger: a kill can leave half a frame behind
            write_trajectory(traj_path, molecule, [
                {"step": e["step"], "E": e["energy_hartree"], "f_max": e["max_force"],
                 "positions": e["positions"]} for e in (record.evaluations if record else [])])
    if verbose and record:
        mpi_print(f"  [restart] {ledger_path}: {len(record.evaluations)} evaluations recorded; "
                  + (f"starting from evaluation {begin['step']}  "
                     f"(E = {begin['energy_hartree']:.9f} Ha, "
                     f"max|F| = {begin['max_force']:.3e} Ha/Bohr)" if begin else
                     "none has a converged SCF, so starting from the input structure"))

    if verbose:
        mpi_print("=" * 78)
        mpi_print(f"  Geometry optimization ({SCIPY_METHOD[opt_cfg.method]})   "
                  f"f_max = {opt_cfg.f_max:g} Ha/Bohr   "
                  f"{len(moving)}/{len(molecule)} atoms free")
        mpi_print("=" * 78)
        mpi_print(f"  {'step':>4}  {'E (Ha)':>17}  {'max|F|':>11}  {'rms F':>11}")
        mpi_print("  " + "-" * 52)

    # Removing the net translation is legitimate only while the whole molecule
    # is free; with anything frozen it injects a uniform spurious force into the
    # moving atoms (1.8e-3 Ha/Bohr for water on the default grid, larger than
    # the default f_max of 1e-3), so scipy would be handed an energy and a
    # gradient that do not correspond.  Applying it to the finite-difference
    # branch as well keeps the two forces.method settings consistent.
    anything_frozen = bool(frozen.any())
    # fixed embedding charges break translation invariance the same way
    embedded = bool(config.embedding.charges)
    project = (not anything_frozen) and (not embedded) and getattr(
        config.forces, "project_translation", True)

    def energy_and_gradient(x: np.ndarray):
        residual = None
        pos = current.positions
        pos[moving] = x.reshape(-1, 3)
        current.positions = pos
        basis = build_basis(current, config)
        # start from the previous evaluation's density (ADR 0004); the first may
        # come from a checkpoint
        result = run_scf(current, basis, config, verbose=0, initial=state.get("guess"),
                         restart=restart if state["n"] == 0 else None,
                         checkpoint_path=checkpoint_path)
        state["guess"] = {"P": result.P, "P_a": result.P_a, "P_b": result.P_b}
        if config.forces.method == "finite_difference":
            forces = compute_forces_fd(current, config, step=config.forces.fd_step,
                                       atoms=list(moving), verbose=0)
            if project:
                forces = project_out_translation(forces)
        else:
            forces = compute_forces(result, config, project=project)
            residual = getattr(compute_forces, "last_translation_residual", None)
        state["n"] += 1
        step = first_step + state["n"] - 1
        f_move = forces[moving]
        f_max = float(np.abs(f_move).max())
        if verbose:
            mpi_print(f"  {step:>4}  {result.total_energy:>17.9f}  {f_max:>11.3e}  "
                      f"{float(np.sqrt(np.mean(f_move**2))):>11.3e}")
        if ledger_path:
            # before the optimizer sees the values, so that a kill loses at most
            # the evaluation in progress
            ledger_mod.append(ledger_path, ledger_mod.evaluation_record(
                step, current.positions, result.total_energy, forces, f_max, result.converged))
        state["traj"].append({"step": step, "E": result.total_energy,
                              "f_max": f_max, "scf_converged": bool(result.converged),
                              "positions": current.positions.copy()})
        if traj_path and is_root():
            append_frame(traj_path, current, _frame_comment(state["traj"][-1]))
        record = (result.total_energy, forces.copy(), current.positions.copy(), result, residual)
        # Keep the evaluation the result will report: the lowest energy (which is
        # where L-BFGS-B ends, res.x) -- not simply the last one, which is often a
        # rejected line-search trial whose geometry, energy and forces do not
        # belong to the minimizer's answer.
        if state["best"] is None or result.total_energy < state["best"][0]:
            state["best"] = record
        if f_max < opt_cfg.f_max:
            # Converged by the stated criterion. On a finite grid E and the
            # analytic forces are not exactly consistent, so the point where F
            # vanishes need not be the energy minimum; L-BFGS-B would reject it
            # and stall at the energy minimum with |F| above f_max.
            state["best"] = record
            raise _Converged
        # scipy minimizes E and wants dE/dx = -F
        return result.total_energy, (-f_move).ravel()

    with timer("optimize"):
        x0 = current.positions[moving].ravel()
        # `ftol` is an L-BFGS-B option; CG does not take it and scipy warns and
        # ignores it, so the energy tolerance was silently dropped on that
        # branch.  `maxiter` also counts differently between the two.
        method = SCIPY_METHOD[opt_cfg.method]
        options = {"maxiter": opt_cfg.max_steps, "gtol": opt_cfg.f_max}
        if method == "L-BFGS-B":
            options["ftol"] = 1e-12
        try:
            minimize(energy_and_gradient, x0, jac=True, method=method, options=options)
        except _Converged:
            pass

    energy, forces, positions, state["scf"], residual = state["best"]
    current.positions = positions
    f_max = float(np.abs(forces[moving]).max())
    converged = f_max < opt_cfg.f_max
    if verbose:
        mpi_print("  " + "-" * 52)
        status = "CONVERGED" if converged else "NOT CONVERGED"
        mpi_print(f"  [{status}] max|F| = {f_max:.3e} Ha/Bohr after {state['n']} "
                  f"energy/gradient evaluations")
        n_bad = sum(not t["scf_converged"] for t in state["traj"])
        if n_bad:
            # their energies and forces steered the optimizer (ADR 0012 P0)
            mpi_print(f"  [warning] the SCF did not converge in {n_bad} of {state['n']} "
                      f"evaluations; raise scf.max_iter and check the result")
        if traj_path:
            mpi_print(f"  trajectory: {traj_path}")
        _report_geometry(current, verbose)

    return OptimizationResult(converged=converged, molecule=current, energy=energy,
                              forces=forces, n_steps=state["n"],
                              trajectory=state["traj"], scf=state["scf"],
                              trajectory_path=traj_path,
                              restarted_from=begin and begin["step"],
                              raw_force_residual=residual)


def _report_geometry(molecule, verbose: int) -> None:
    """Print the bonded distances (and angles for a triatomic) after relaxing."""
    n = len(molecule)
    if n < 2:
        return
    D = molecule.distance_matrix() * BOHR_TO_ANG
    mpi_print("")
    mpi_print("  Final geometry (Angstrom)")
    for atom in molecule:
        x, y, z = atom.pos_angstrom
        mpi_print(f"    {atom.symbol:<6s} {x:>12.6f} {y:>12.6f} {z:>12.6f}")
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if D[i, j] < 3.0]
    if pairs:
        mpi_print("  Bond lengths")
        for i, j in pairs:
            mpi_print(f"    {molecule[i].symbol}{i + 1}-{molecule[j].symbol}{j + 1}: "
                      f"{D[i, j]:.4f} A")
    if n == 3:
        v1 = molecule[0].pos - molecule[1].pos
        v2 = molecule[2].pos - molecule[1].pos
        cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        mpi_print(f"  Angle {molecule[0].symbol}1-{molecule[1].symbol}2-"
                  f"{molecule[2].symbol}3: {np.degrees(np.arccos(np.clip(cos, -1, 1))):.2f} deg")
