# 0022. Initial spin guesses and <S^2>

- Status: Proposed
- Date: 2026-11-17
- Decisions: Q100, Q107
- Roadmap item: A5 (ADR 0016)

## Context

An unrestricted run starts from one spin guess: the closed-shell SAD density
is split in half and the 2S surplus is put on the valence functions of the
heaviest atom (`scf/guess.py::spin_split`). For a cluster with a defect, a
transition-metal dopant or several magnetic centers, the SCF then converges
to whichever solution lies nearest to that start, and there is no way to ask
for another one. The README lists this as a limitation, and the 2026-08-27
review rated it Medium.

The report gives Mulliken and Loewdin spin populations but not <S^2>, so a
broken-symmetry solution cannot be told from a pure spin state.

## Decision

**Per-atom initial moments (Q100.1).**

```yaml
scf:
  initial_moments: {3: 5, 7: -5}   # atom (1-based, as in the .xyz): n_alpha - n_beta
```

Each listed atom receives a spin density of that trace on its valence
functions in the initial P_alpha - P_beta; unlisted atoms get none. The
moments must be consistent with the multiplicity: their sum equals
`mult - 1`, otherwise it is an input error that states both numbers. Atom
indices are 1-based like those of `transition_state` (ADR 0006).

**Automatic trial (Q100.2, Q107).**

```yaml
scf:
  spin_guess: single      # single (default) | auto
  spin_guess_max: 4
```

`auto` runs the SCF from up to `spin_guess_max` different initial spin
densities, one after the other, and reports the one with the lowest energy,
with a table of all of them (energy, <S^2>, iterations, converged or not).
Candidates, in order, duplicates dropped:

1. the present guess (surplus on the heaviest atom);
2. the surplus spread over all atoms in proportion to their free-atom
   moments (ferromagnetic);
3. free-atom moments with signs alternating between bonded neighbors
   (a two-coloring of the bond graph), rescaled to the required 2S;
4. as 2, with the atom of the largest free-atom moment reversed.

Free-atom moments are the multiplicities already derived from
`data/tables/elements.json`. A candidate that cannot be built for the system
(no second magnetic atom, 2S too large for a reversed atom) is skipped. An
unconverged candidate is listed but cannot be reported as the lowest.

The default stays `single`: `auto` multiplies the cost of every open-shell
run by up to four and could change existing results. `initial_moments` and
`spin_guess: auto` together are an input error.

**Multiplicity is not scanned (Q100.3).** A different multiplicity is a
different state, not a different guess for the same one; comparing them is a
sweep over `molecule.mult` through the API (ADR 0017).

**<S^2> (Q100.4).** Every unrestricted report and JSON gains

`<S^2> = S_z (S_z + 1) + N_beta - Tr(P_alpha S P_beta S)`, with
`S_z = (N_alpha - N_beta)/2`,

next to the exact value S(S + 1) for the multiplicity. This is the
expectation value for the Kohn-Sham determinant, a diagnostic of spin
contamination rather than a property of the interacting system. The formula
holds for integer occupations; with smearing or a transition-state
occupation the line is omitted and a note says why.

## Implementation steps

1. Tests first:
   - <S^2>: H atom 0.75 and a closed-shell molecule run unrestricted 0, both
     to round-off; O2 triplet and CH3 above the exact value by a small
     positive amount; the formula against a direct sum over
     `|<i_alpha|j_beta>|^2` on a small case;
   - `initial_moments`: Tr(P_alpha S) and Tr(P_beta S) of the guess equal
     N_alpha and N_beta; an inconsistent sum is an input error;
   - stretched H2 as an unrestricted singlet: `initial_moments: {1: 1, 2: -1}`
     converges to the broken-symmetry solution, below the restricted energy,
     with <S^2> near 1, while the default guess stays on the symmetric one;
   - `auto` on that case reports the broken-symmetry solution, and on H2O+
     returns the same energy as `single`.
2. `scf/guess.py`: a function from per-atom moments to (P_alpha, P_beta);
   `spin_split` becomes its special case.
3. The trial loop sits above `run_scf` (in the API layer), so each candidate
   is an ordinary SCF with its own history; checkpoints are written for the
   reported one only.
4. Report, JSON (`spin.s_squared`, `spin.s_squared_exact`,
   `spin_guess.candidates`), `docs/input_format.md`, and the README
   limitation reworded.

## Consequences

- The lowest of four starts is still not guaranteed to be the ground state;
  the report says how many were tried.
- Candidate 3 needs a bond graph, taken from the same covalent-radius rule
  the passivation code uses.
- Which candidates are worth their cost is an assumption until measured on
  real cases (a transition-metal dimer or a doped cluster); the list may
  change before the item is accepted.
