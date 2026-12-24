# 0021. SCF performance: constraints and acceptance

- Status: Proposed
- Date: 2026-11-17
- Decisions: Q88, Q99, Q105
- Roadmap item: A3 (ADR 0016)

## Context

After step 8 (ADR 0007) and the grid work (ADR 0009) the 107-atom Si47H60
cluster (966 basis functions) takes 1189 s for SCF (18 iterations) + forces
at the defaults of that time, about two-thirds of it in the SCF: the density
and exchange builds recompute chi every iteration, because the cached chi
(8 GB) exceeds the memory budget. The clusters the A4 study needs, and the
stated size target (ADR 0016), are 200-300 atoms.

What to change is not decided here. Step 8 showed that guesses about the hot
spot are unreliable (adaptive multipole order was implemented and removed);
the method is chosen from a profile. This ADR fixes the rules the choice has
to obey and the test it has to pass.

## Decision

**Procedure.** Profile first, on Si47H60 and on one cluster above 200 atoms,
at the current defaults (n_r 45, ADR 0015). Candidates are listed with their
measured share of the time before any is implemented, as in ADR 0007.

**Constraints.**

1. A change that moves the total energy of any Tier C example by more than
   1e-6 Ha at the default settings is not made a default; it becomes an
   opt-in key, documented with its measured error.
2. No new required dependency. numba and mpi4py stay optional, and the
   numpy path keeps giving the same numbers as the compiled one.
3. No GPU code.

**Reference node (Q105).** The maintainer's machine: Apple M4, 10 cores
(4 performance + 6 efficiency), 24 GB. Its memory is the binding constraint
that the 8 GB chi already runs into, and measurements on it can be repeated.
Timings from an HPC node are recorded as additional information with the
node named.

**Acceptance.** On the reference node, SCF + forces of

- Si47H60 (107 atoms), and
- one cluster above 200 atoms, cut from diamond Si with `pyxany cut`
  (ADR 0020) and hydrogen-terminated,

are measured before and after and recorded here; the second completes
within a few hours (Q88), with peak memory inside the 24 GB. Energies and
forces agree with the pre-change values within constraint 1 and
1e-5 Ha/Bohr.

## Implementation steps

1. Baseline: both clusters at today's code, timing table and peak RSS from
   `<prefix>_timing.json`, run detached with a log file (they exceed five
   minutes). This is the first entry of the results section below.
2. Candidate list with measured shares; the maintainer chooses.
3. For each chosen candidate: the numba and numpy backends agree
   (`tests/test_backends.py`), serial and MPI agree (`tests/test_mpi.py`),
   Tier C energies within constraint 1, forces against finite differences
   unchanged.
4. Record the result here and in `docs/hpc.md`.

## Results

(to be filled in by step 1 and after each change)

## Consequences

- The size of A3 (L) is an estimate until the profile exists.
- The 1e-6 Ha rule excludes making approximations such as a fitted density
  or single-precision chi the default, whatever they gain; they remain
  possible as options.
- A4 and A8 wait for this item.
