# 0017. Python API

- Status: Accepted; implemented 2026-12-24
- Date: 2026-11-17
- Decisions: Q93, Q95, Q103
- Roadmap item: A1 (ADR 0016)

## Context

The only public names are `Config`, `Molecule` and `Atom`. A calculation can
be started from Python only by building an argparse namespace: `pyxany run`
is `cli/run.py::execute(args)`, which reads the input, runs the SCF, computes
forces and the dipole, formats the report, writes every output file and
returns an exit code. `cli/opt.py` and `cli/scan.py` are built the same way.
Parameter sweeps (the A4 study), notebooks and the post-processing commands
planned next (ADRs 0018, 0019, 0022) all need the calculation without the
command line around it.

## Decision

Three functions, exported from `pyxany`:

```python
result = pyxany.run(config)        # single point: SCF, forces, properties
result = pyxany.optimize(config)   # geometry optimization
result = pyxany.scan(config, coord="bond:0,1", start=1.0, stop=1.6, steps=13)
```

- **Functions, not a calculator object** (Q95). `config` is a `Config`, a
  path to a YAML file, or a mapping with the same keys as the file; a path
  resolves `molecule.structure` relative to itself as the CLI does.
  Keyword `overrides={"scf.alpha": 0.75}` is `--set`.
- **No `pyxany.forces` function** (Q103): `pyxany/forces/` is already a
  subpackage and a function of that name would shadow it. Forces come with
  `run` (`forces.enabled`, on by default) as `result.forces`. `pyxany forces
  --compare` is a diagnostic and stays a CLI command.
- **Quiet and without files by default.** The functions print nothing
  (`runtime.verbosity` is taken as 0 unless given) and write nothing;
  `result.write(outdir)` writes what the CLI writes. A checkpoint is written
  only if `checkpoint=` names a path.
- **Not converged is a result, not an exception.** `result.converged` is
  false and the stalled state is returned, since it is what one inspects.
  Input errors raise `ConfigError`; nothing calls `sys.exit`.
- `RunResult` holds the `SCFResult` (`result.scf`), `forces`, `dipole`,
  the populations, and `energy`, `converged`, `gap_ev`.
  `result.to_dict()` is the content of `<prefix>_results.json`, from the
  same function, so the two cannot drift apart.
- Under MPI the functions behave as the CLI does: every rank runs them, and
  `result.write` writes on rank 0 only.
- **Provisional.** While the package is alpha the API may change between
  releases; the README says so. Its freeze is part of the beta/PyPI decision
  (ADR 0016, G2).

The CLI commands `run`, `opt` and `scan` become: parse arguments, call the
function, write, map the outcome to an exit code. Their output and exit
codes do not change.

Out of scope: an ASE calculator adapter (backlog; it adds a dependency).

## Implementation steps

1. Tests first: `pyxany.run("examples/h2o.yaml")` equals the CLI's JSON
   (`to_dict()` against the file `pyxany run` writes, same keys and values);
   it creates no file in an empty working directory and prints nothing;
   a mapping and a path give the same energy; an unconverged SCF returns
   `converged == False`; a bad key raises `ConfigError`.
2. Move the bodies of `execute` in `cli/run.py`, `cli/opt.py`, `cli/scan.py`
   into `pyxany/api.py`; the `prepare(args)` step is split into "resolve a
   `Config`" (API) and "apply CLI flags" (CLI).
3. `RunResult.write` takes over the file writing of `cli/run.py`, including
   the figures and the rank-0 guard.
4. The existing CLI tests must pass unchanged; they are the regression test
   of the thin layer.
5. README section "From Python", marked provisional.

## As implemented

Details the decision left open, settled while writing the code:

- `pyxany/api.py` holds both layers: the public functions, and the bodies
  (`single_point`, `relax`, `scan_points`) that the commands call with their
  own resolved configuration.
- **Verbosity.** The functions take `verbosity=` (default 0). A
  `runtime.verbosity` in the input is for the commands and is ignored here,
  because a `Config` cannot tell a given 1 from the default 1; in `overrides`
  it counts.
- **Process-wide state.** The numba mode and the timing registry are restored
  after each call, also inside a caller's own `timer` block. A result keeps its
  own timings and raw force residual; both used to be read from globals when
  the JSON was written, so a second run would have changed the first result.
- **The caller's input is never modified**; `result.config` is the resolved copy.
- **Trajectory.** `pyxany opt` still streams `_traj.xyz` step by step;
  `optimize` keeps the frames in memory and `write` writes them.
- `restart=` is available next to `checkpoint=`. `OptimizeResult.converged`
  needs both the forces and the final SCF to have converged.
- `import pyxany` stays at about 0.06 s: the functions are loaded on first use
  (scipy and numba take about 1.5 s).

Checked against the previous commit on 21 command lines (run, opt, scan,
forces, gridcheck, validate; converged, unconverged and failing): same exit
codes, files, reports and JSON values to 1e-9, timings apart.

## Consequences

- N4, A2 and A5 are written against these functions rather than against
  `execute(args)`.
- `import pyxany` exposes three more names; `pyxany.forces` remains the
  subpackage.
- Anything the CLI did only as a side effect of `execute` (timing registry
  reset, log file) has to be placed on one side of the split explicitly.
