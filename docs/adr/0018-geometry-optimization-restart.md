# 0018. Geometry-optimization restart

- Status: Accepted; implemented 2026-12-24
- Date: 2026-11-17
- Decisions: Q98
- Roadmap item: N4 (ADR 0016)

## Context

`pyxany opt --restart` restarts the SCF of the *first* energy/gradient
evaluation from a checkpoint (ADR 0004) and nothing else. The optimization
runs inside `scipy.optimize.minimize` (L-BFGS-B or CG), whose internal state
cannot be saved. `optimize_geometry` truncates `<prefix>_traj.xyz` when it
starts (`forces/optimize.py`), so rerunning an interrupted job also deletes
the record of where it had got to. For a passivated cluster of 100+ atoms an
optimization is hours of SCFs, and an interruption loses all of them unless
the user recovers the last frame from the trajectory by hand before
rerunning.

Options considered:

- (a) record every evaluation in an append-only ledger and restart from the
  best recorded geometry with a fresh optimizer;
- (b) replace SciPy's L-BFGS-B by an own implementation whose curvature
  history is rebuilt from the ledger, so that a restart continues exactly.

## Decision

**(a).** (b) would change the path of every optimization and need
re-validation of all of them, to save the few steps a fresh L-BFGS needs to
rebuild its curvature.

- Every energy/gradient evaluation appends one line to
  `<prefix>_opt.jsonl`: evaluation number, positions (Bohr), total energy,
  forces, max abs force on the free atoms, whether its SCF converged. The
  line is written and flushed on rank 0 before the optimizer is given the
  values, so an interruption loses at most the evaluation in progress.
- `pyxany opt in.yaml --restart` (and `pyxany.optimize(config, restart=True)`)
  reads the ledger, checks that elements, charges and the frozen set match
  the input, and starts a new minimization from the **lowest-energy
  evaluation whose SCF converged**. That is the same rule `optimize_geometry`
  uses for the geometry it reports. The SCF checkpoint, if present, seeds the
  density (ADR 0004: a geometry mismatch downgrades it to an initial guess).
- On a restart the ledger and `<prefix>_traj.xyz` are appended to, with
  evaluation numbers continuing. Without `--restart` both are started afresh
  as today.
- `optimize.max_steps` counts the evaluations of the current invocation.
- A ledger whose last line is incomplete (killed mid-write) is read up to
  the last complete line.

The optimizer, its options and the convergence criterion are unchanged, so an
uninterrupted optimization gives the same result as before.

## Implementation steps

1. Tests first: an optimization stopped after k evaluations (by
   `max_steps`) and restarted reaches the same final energy and geometry as
   the uninterrupted run within the optimizer's tolerance (H2O, coarse grid);
   the restart begins at the lowest-energy recorded geometry; ledger and
   trajectory grow instead of being truncated; a ledger for another molecule
   is an input error (exit 1); a truncated last line is tolerated.
2. Ledger writer and reader next to `optimize_geometry`; the `open(..., "w")`
   of the trajectory becomes conditional on not restarting.
3. `--restart` on `opt` takes an optional path as now; with no checkpoint
   file but a ledger present, the restart uses the ledger alone.
4. `docs/input_format.md` (output table), `docs/hpc.md` (long jobs).

## As implemented

Details the decision left open, settled while writing the code
(`pyxany/forces/ledger.py`):

- **Several invocations in one ledger.** Each adds a `start` line. The restart
  point is searched only in the last invocation that has a converged SCF: it
  began at the best point of the earlier ones, and those may have used another
  grid or alpha, whose energies cannot be compared.
- **A finished optimization** restarts from the evaluation that met the force
  criterion, so running it again costs one evaluation.
- **The starting structure is checked too** (1e-4 Bohr), besides elements,
  charges and frozen atoms: with an edited `.xyz` of the same composition the
  ledger's geometry would silently have replaced it.
- **The trajectory is rebuilt from the ledger** on a restart, then appended to,
  since a kill can leave half a frame in it. The incomplete last ledger line is
  cut from the file, or the next line would be glued to it.
- `--restart FILE` names the SCF checkpoint; the ledger is used as well if it
  is there. A bare `--restart` with neither file is an input error.
- **Python:** nothing is recorded unless `resumable=True`; `restart=True`
  implies it. `restart=FILE` without it only seeds the density.
- `_results.json` describes the invocation that wrote it, with
  `optimization.restarted_from` added after a restart.

Checked by killing (SIGKILL) a water optimization (dz, n_r = 40, n_a = 12)
after 4 evaluations: the restart converged 7 evaluations later to an energy
2e-7 Ha and bond lengths 6e-4 Angstrom from the uninterrupted run (8
evaluations). The first step of the fresh L-BFGS overshot, as it does in any
new optimization; two of the 7 evaluations went into recovering from it.

## Consequences

- A restarted optimization takes a few more evaluations than an
  uninterrupted one, because the L-BFGS memory starts empty.
- One more output file per optimization. For 300 atoms a line is about
  30 kB, so a 200-evaluation run adds about 6 MB.
- The ledger is also what a later tool would read to plot or analyze an
  optimization; its fields are part of the output format from then on.
