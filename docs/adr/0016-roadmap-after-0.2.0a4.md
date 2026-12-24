# 0016. Roadmap after 0.2.0a4

- Status: Accepted (roadmap); each item below carries its own status
- Date: 2026-11-17
- Decisions: Q87-Q107
- Supersedes: ADR 0012 (its open items are carried over below)

## Context

ADR 0012 is complete as far as fixes go: P0 and F1-F18 are done, and
0.2.0a4 was released on 2026-11-16 with all ten CI jobs green. What is left
of it are the run-time relativity warnings (R0), the features A1-A8 and A10,
PyPI (G2), and two leftovers (the Bragg-Slater attribution, the
dipole-compensated embedding of polar cells). An inventory on 2026-11-17
added seven candidates (N1-N7 below). ADR 0012 had grown to hold the whole
fix history, so the open work moves here.

State on 2026-11-17: version 0.2.0a4, clean tree at 81eb8de, public
repository `ysknoda/pyxany`, ADRs 0001-0015.

## Direction (Q87, Q88, Q102)

- The package **stays alpha** (`0.2.0aN`) and features come first. Moving to
  beta and publishing on PyPI (G2) are reconsidered after A1, A2 and N3 have
  been used in the A4 study; there is no date.
- Intended use is unchanged from Q65: first the electronic structure of
  semiconductor and ionic cluster models (gaps, frontier character, bonding),
  second core-level spectroscopy on the Slater transition state.
- Heavy elements (fifth period on) get the R0 warning only; ZORA (A8) comes
  after the performance work (A3).
- Size target: a cluster of 200-300 atoms, SCF + forces, within a few hours
  on one node (ADR 0021 fixes the node and the acceptance test).
- Pushes, tags and releases are still confirmed one by one.

## Inventory of 2026-11-17 (Q89)

| id | finding | decision |
|---|---|---|
| N1 | The American-spelling sweep (6f731d2) left `centerd` in 19 places (comments and docstrings in eight files under `pyxany/`, docs, ADRs 0008 and 0010, `examples/mgo_crystal.yaml`, CHANGELOG) and `Parallelizm` in `docs/hpc.md` | Adopted (T0) |
| N2 | ADR index drift: 0013 listed as "not implemented" although implemented; G1 and F6 in ADR 0012 still open although done | Done with this ADR |
| N3 | Nothing cuts a cluster out of a crystal: `embed` takes a hand-written lattice/sites YAML and there is no POSCAR or CIF reader | Adopted (T2; ADR 0020) |
| N4 | `pyxany opt` restarts only the first SCF from a checkpoint; the optimization itself cannot be resumed, and a rerun truncates `<prefix>_traj.xyz` | Adopted (T1; ADR 0018) |
| N5 | Basis coverage is uneven: `tz` stops at Xe (54 elements), f polarization covers B-Ar (14), the Gaussian sets 14-19 elements, angular momentum l <= 3; `sz`, `dz` and `nao` cover H-Rn | Document the coverage (T0); new tables stay in the backlog because each needs its source paper |
| N6 | CI runs on Ubuntu only, although the ADR 0014 defect showed up as a macOS/Linux difference; `pytest-cov` is installed but unused | One macOS job adopted (T0); coverage reporting in the backlog |
| N7 | No tutorial or manual, reference pages only | Not planned (the maintainer does not want one now) |

## Items

Size: S <= 1 day, M a few days, L a week or more. An item moves from
`Proposed` to `Accepted` when it is scheduled and to `Done` (with the commit)
when it lands.

### T0 -- clean-up, released together as 0.2.0a5

| id | item | size | status |
|---|---|---|---|
| N1 | Replace `centerd` -> `centered` (19) and `Parallelizm` -> `Parallelism` (1). Check each hit by eye; no blind substitution | S | Done 2026-12-24 |
| R0 | Run-time relativity warnings, as decided in Q79 (ADR 0012): once per run when an element with Z > 36 is present; for a core-ionization transition state an unconditional note and, for a 1s hole, the hydrogen-like estimate (Z alpha)^2/4 x abs(E) of the missing correction. Tests: the warning appears once for a Cd-containing input and not for H2O; the 1s estimate matches the closed form | S | Done 2026-12-24 (`pyxany/relativity.py`, `tests/test_relativity.py`) |
| B1 | Bragg-Slater radii (`pyxany/data/elements.py`): the values are kept (the radial-grid table of ADR 0015 was measured with them) and their attribution to Slater, J. Chem. Phys. 41, 3199 (1964) is replaced by "source unverified": the paper is not accessible to the maintainer, so the table cannot be checked (Q91). Same wording wherever the radii are cited in the docs | S | Done 2026-12-24 |
| N5 | A table of the elements each basis key covers in `docs/input_format.md`, generated from `pyxany basis` output rather than typed | S | Done 2026-12-24. Taken from the data tables, not from `pyxany basis`: that command counts the `tz` exponents derived for Cs-Rn as covered (86 elements, 54 tabulated). A test compares the table with the data. Follow-up the same day: `pyxany basis` lists the derived elements apart, commands print a note where a set falls short, and an uncovered Gaussian element exits 1 |
| N6 | CI: one more job, `macos-latest` (arm64), Python 3.12, numba, fast suite, on push and pull request | S | Done 2026-12-24 (first green run on 847222f, 405 tests passed on macOS arm64) |

### T1

| id | item | size | depends on | status |
|---|---|---|---|---|
| A1 | Python API `pyxany.run`, `pyxany.optimize`, `pyxany.scan`; the CLI becomes a thin layer (ADR 0017) | M | T0 | Done 2026-12-24 |
| N4 | Resumable geometry optimization: per-step ledger and `opt --restart` (ADR 0018) | S-M | A1 | Done 2026-12-24 |
| A2 | Gaussian cube output of orbitals, densities and the electrostatic potential, in-run and from a checkpoint (ADR 0019) | M | A1 | Done 2026-12-24 |

### T2

| id | item | size | depends on | status |
|---|---|---|---|---|
| N3 | `pyxany cut`: a cluster, its passivation reference and its embedding input from a POSCAR or crystal YAML (ADR 0020) | M | -- | Done 2026-12-24 |
| A3 | SCF performance to the 200-300 atom target, chosen by profiling (ADR 0021) | L | N3 (test cluster) | Done 2026-12-25 |
| A4 | Cluster-size convergence of the example gaps (Si, GaAs, CdSe at 17/29/47/87 core atoms). A study, not code; its ADR is written when it starts | L | A3 (cost), A1 (scripting), N3 (clusters) | Proposed |

### T3

| id | item | size | depends on | status |
|---|---|---|---|---|
| A5 | Initial spin guesses: per-atom moments, an automatic trial of up to four guesses, and <S^2> in the report (ADR 0022) | M | A1 | Proposed |
| A6 | Irreducible-representation labels for MOs: point-group detection and projection of the converged orbitals, without a symmetry-adapted basis. ADR when scheduled | M | -- | Proposed |
| A10 | Project the Pulay DIIS error vector onto the retained space (ADR 0014). Changes every SCF trajectory, so measure first. ADR when scheduled | S-M | -- | Proposed |

### T4

| id | item | size | depends on | status |
|---|---|---|---|---|
| A7 | XANES / XES from transition-state dipole intensities (ADR 0006 (d)). ADR when scheduled | M-L | R0; A8 for heavy absorbers | Proposed |
| A8 | Scalar-relativistic ZORA (atomic solver, molecular Hamiltonian, force terms); variant and gauge treatment decided in its own ADR when scheduled. Spin-orbit coupling stays out of scope | L | R0, A3 | Proposed |

### Release

| id | item | status |
|---|---|---|
| G2 | PyPI. Reconsidered, together with a beta, after A1, A2 and N3 have been used in A4 (Q102) | Proposed |

Versions: T0 is released as `0.2.0a5`; after that one alpha per item or pair
of items.

### Design ADRs (Q94, Q106)

Written now, status `Proposed` until implemented: 0017 (A1), 0018 (N4), 0019 (A2), 0020 (N3),
0021 (A3), 0022 (A5). A4, A6, A7, A8 and A10 get theirs when they are
scheduled, because the outcome of A3 and of using the earlier items changes
their premises.

### Backlog

From ADR 0012, unchanged (Q90: none promoted):

- Effective core potentials on boundary cations of embedded clusters.
- A correlation functional (e.g. VWN5): changes what the code is.
- Full point-group symmetry in the SCF (A6 takes the labeling part).
- Vibrational frequencies (finite-difference Hessian of the analytic forces).

Added here:

- Dipole-compensated embedding of polar (wurtzite) cells (Q101): wurtzite
  semiconductors are meant to be terminated with pseudo-hydrogen, `embed` is
  for ionic crystals, and a block with a dipole is already refused (F16).
- CIF input for `pyxany cut` (ADR 0020).
- An ASE calculator adapter on top of the Python API (ADR 0017).
- Coverage reporting in CI (N6).
- More basis tables (N5): TZ beyond Xe, f polarization beyond Ar, Gaussian
  sets for more elements. Each needs its source paper at hand.

### Rejected or not planned

- The rejections of ADR 0012 stand: system-tuned alpha, `properties.bde`,
  Molden output.
- N7, a tutorial or manual: not planned.

## Implementation plan

Every item is done the same way, and none is started before the maintainer
says so:

1. Tests first where the item has a checkable statement (the tables above and
   the design ADRs name them); for anything that is a derivative, a
   finite-difference check on a small case and a translation-invariance check.
2. The change, with comments, messages and help text in English.
3. The full fast suite and `ruff check pyxany tests tools` after every edit;
   the slow and MPI suites before a release.
4. CHANGELOG entry; `docs/input_format.md` for any new or removed key (a key
   either does something or is an error, ADR 0013); the item's status here
   and in its ADR.

Order within T0: N1 and B1 first (text only), then R0 and N5, then N6, whose
first run shows whether the suite passes on macOS arm64 as it stands; then
0.2.0a5.

Order within T1: A1 before the other two, because N4's ledger and A2's
post-processing command are both written against the functions A1 extracts
from `cli/run.py`, `cli/opt.py` and `cli/scan.py`.

Order within T2: N3 before A3, because the acceptance test of A3 needs a
cluster above 200 atoms and N3 is what builds one reproducibly.

## Consequences

- ADR 0012 is superseded. Its fix tables (F1-F18, P0 findings) remain the
  record of what was fixed and why; nothing in them is open.
- ADR 0013's decision to keep `properties.esp` is replaced by ADR 0019.
- The roadmap no longer has a release as its goal; G2 has a condition
  instead of a place in the order.
