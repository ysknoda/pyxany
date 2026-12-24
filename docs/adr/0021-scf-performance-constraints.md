# 0021. SCF performance: constraints and acceptance

- Status: Accepted (implemented 2026-12-25)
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

### Baseline (step 1, 2026-12-24, code of 12dd9fe)

Reference node, default settings, numba, 10 threads. Si123H100 is
`pyxany cut --center Si1 --radius 8.1` + `passivate`. Both converged in 17
iterations.

| | Si47H60 | Si123H100 |
|---|---|---|
| atoms / basis functions / grid points | 107 / 966 / 1.08 M | 223 / 2414 / 2.23 M |
| E_total (Ha) | -13542.049598 | -35411.114789 |
| max force (Ha/Bohr) | 0.045365 | 0.084118 |
| wall time | 861 s | 6267 s (1 h 44 min) |
| one SCF iteration, median | 29.0 s | 211 s |
| peak RSS | 7.1 GB | 6.9 GB |

The machine was not idle: other processes used a median of 23 % of one core
during the Si47H60 SCF, 130 % during its forces, and 174-241 % during the
Si123H100 run, whose iterations spread over 195-246 s. The shares below are
firmer than the absolute times of the larger run.

| share of the wall time | Si47H60 | Si123H100 |
|---|---|---|
| block passes: density and potential matrices | 386 s, 45 % | 2945 s, 47 % |
| of which evaluating chi | 61 s, 7 % | 251 s, 4 % |
| Hartree summation (values and gradient) | 195 s, 23 % | 1190 s, 19 % |
| force contractions over the dense chi and its gradient | 110 s, 13 % | 1100 s, 18 % |
| S and T, and their gradient | 117 s, 14 % | 575 s, 9 % |
| Becke weight gradient (forces) | 33 s, 4 % | 250 s, 4 % |
| diagonalization, DIIS, commutator | 4 s, 0.5 % | 78 s, 1 % |

The force row also holds the density pass that the forces repeat; the block row
holds those of the final energy and the dipole.

Recomputing chi, which the Context section blames, is a small part: the
matrix products on the blocks, and moving their sub-matrices in and out of P
and F, cost far more.

### Candidates (step 2)

Measured outside the package on the converged densities, on sampled grid
blocks, points or pairs unless noted, and scaled to the full system
(Si123H100, seconds per pass).

| | change | present | candidate | effect on results |
|---|---|---|---|---|
| C1 | block screening with one reach per basis function instead of per atom, `basis_cutoff` 1e-7 (whole grid) | density 51.5, matrix 65.2 | 13.5, 17.3 | see below |
| C2 | forces: reuse X = chi P for the Pulay term and grad rho, on the same blocks | 721 | 57 | identical algebra; 1.3e-13 (Pulay), 1.2e-10 of 5.6e4 (grad rho) |
| C3 | Hartree kernel: tabulated recursion coefficients instead of a sqrt per harmonic | 46.2 | 21.8 | 4.5e-12 Ha/e |
| C4 | S/T and gradient: parallel over atom pairs, not inside one pair (1000 pairs, 10 processes) | 210, 298 | 74, 132 | none expected |
| C5 | compute the final density and V_H once, not again for forces and dipole | 2 density + 1 Hartree pass | 0 | none expected |

C1, energy at a fixed density matrix, relative to a per-atom cutoff of 1e-10:

| | per atom 1e-6 (present) | per function 1e-6 | per function 1e-7 |
|---|---|---|---|
| Si47H60 | +9.8e-7 Ha | -4.7e-6 Ha | +5.9e-8 Ha |
| Si123H100 | +2.3e-7 Ha | not measured | +4.2e-7 Ha |

At 1e-6 the per-function rule breaks constraint 1 on Si47H60. At 1e-7 the
change from the present value is -9.2e-7 Ha (Si47H60) and +1.9e-7 Ha
(Si123H100): inside the 1e-6 Ha limit, the first one barely.

Tried and dropped: truncating the multipole order by distance (at 1e-9 Ha/e,
99 % of the harmonics are still needed; same finding as step 8), smaller
blocks (512 or 1024 points; no gain), and leaving the Becke gradient loop early
once a cell factor is negligible (slower in the form tried).

### Implementation (step 3, 2026-12-25)

C1 to C5 are in, C1 with the default `basis_cutoff` 1e-7. Same node, inputs
and settings as the baseline; both runs again converge in 17 iterations.

| | Si47H60 before | after | Si123H100 before | after |
|---|---|---|---|---|
| wall time | 861 s | 250 s | 6267 s | 1381 s (23 min) |
| one SCF iteration, median | 29.0 s | 9.95 s | 211 s | 53.0 s |
| peak RSS | 7.1 GB | 1.4 GB | 6.9 GB | 3.7 GB |
| density matrix passes (SCF) | 151 s | 42 s | 1203 s | 230 s |
| potential matrix passes (SCF) | 189 s | 50 s | 1470 s | 293 s |
| Hartree potential (SCF) | 150 s | 73 s | 968 s | 317 s |
| S and T | 38 s | 5 s | 219 s | 26 s |
| forces, all terms | 268 s | 58 s | 1951 s | 353 s |

Other processes used on average 0.7 (before) and 0.9 (after) of a core in the
Si47H60 runs, but 2.0 and 0.35 in the Si123H100 runs: part of the factor 4.5
of the larger cluster is the quieter machine. The factor 3.5 of the smaller
one is not.

Acceptance, converged SCF against the baseline:

| | limit | Si47H60 | Si123H100 |
|---|---|---|---|
| change of E_total (Ha) | 1e-6 | -9.5e-7 | -3.2e-7 |
| largest change of a force component (Ha/Bohr) | 1e-5 | 4.3e-7 | 4.5e-7 |

Both pass, Si47H60 barely. By the fixed-density table above, that change is
mostly the error of the old per-atom screening, not of the new one. The largest
change among the bundled examples is +5.1e-8 Ha and 3.4e-8 Ha/Bohr
(Mg19O6, embedded).

Notes:

- The reach of a shell comes from its radial part and the addition theorem, so
  it does not depend on the orientation of the molecule.
- C4 covers Slater bases with numba. Numerical and Gaussian bases, and runs
  without numba, keep the serial pair loop.
- The new pair kernels add a one-off compilation of about 4.5 s each, cached
  afterwards.
- The code for the Hessian of the basis functions, used only by the old
  kinetic-energy gradient, is removed.
- An input that sets `basis_cutoff: 1e-6` explicitly is now less accurate than
  before (table above).

What is left on Si123H100: Hartree sums 28 % (values and gradient), density and
potential matrices 38 %, the Becke weight gradient 14 %, diagonalization 3 %.

## Consequences

- The size of A3 (L) is an estimate until the profile exists.
- The 1e-6 Ha rule excludes making approximations such as a fitted density
  or single-precision chi the default, whatever they gain; they remain
  possible as options.
- A4 and A8 wait for this item.
