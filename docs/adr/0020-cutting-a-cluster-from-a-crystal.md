# 0020. Cutting a cluster from a crystal

- Status: Proposed
- Date: 2026-11-17
- Decisions: Q97
- Roadmap item: N3 (ADR 0016)

## Context

Every cluster calculation starts from a cluster cut out of a crystal, and
the package does everything after that step but not the step itself:

- `pyxany passivate cluster.xyz --reference crystal_block.xyz` needs the
  cluster and, to find the dangling bonds reliably, a block of the
  surrounding crystal, both as `.xyz`;
- `pyxany embed crystal.yaml` needs the lattice, the sites with formal
  charges, the cluster file and the `origin` relating the two, typed by hand.

The cluster, the reference block and the `origin` come from an external tool
or from hand editing, and the three have to agree. The size series of the A4
study (17/29/47/87 core atoms for three materials) and the test cluster of A3
need this to be reproducible.

## Decision

A command `pyxany cut`:

```bash
pyxany cut POSCAR --center Si1 --shells 3 -o si29.xyz
pyxany cut mgo_crystal.yaml --center 0,0,0 --shells 2 -o mg19o6.xyz
pyxany cut POSCAR --center Mg1 --radius 3.2 -o mg13o6.xyz --charge Mg=+2,O=-2
```

**Input (Q97.1).** A VASP POSCAR/CONTCAR (VASP 5 format with the element
line; direct or Cartesian coordinates; a negative scaling factor is a target
volume) or the crystal YAML that `embed` already reads. Both parsers are
part of the package; no dependency is added. **No CIF**: partial
occupancies and the many ways symmetry operations are written make an own
parser a source of silently wrong structures; a CIF is converted to POSCAR
with VESTA or a similar tool first. CIF input is in the backlog.

**What is kept (Q97.2).** Two rules, one of which must be given:

- `--radius R` (Angstrom): every atom within R of the center;
- `--shells N`: the center atom and its first N shells of neighbors over
  the bond graph, bonds being the distances `passivate` would accept
  (covalent-radius sum times `--tolerance`, same default 1.20).

`--center` is a site (`Si1`: first Si in the file, 1-based as in the
structure file) or a fractional coordinate. Completing coordination
polyhedra as a third rule is left out until a case needs it.

**Output (Q97.3).**

- the cluster, `-o cluster.xyz`, with the center at the Cartesian origin;
- `<stem>_reference.xyz`: the crystal block around it, large enough that
  every cluster atom has its full coordination, for `passivate --reference`;
- `<stem>_crystal.yaml`: an `embed` input with `lattice`, `sites`, `origin`
  and `cluster` filled in. Written only when `--charge EL=q,...` gives a
  formal charge for every element (a POSCAR has none; a crystal YAML input
  already carries them). The charges must make the cell neutral.

The command prints the composition of the cluster, its number of dangling
bonds, and the next command to run.

## Implementation steps

1. Tests first, on structures whose numbers are known from the lattice
   itself:
   - diamond Si at the lattice constant of the shipped `si5h12.xyz`: shells
     1, 2, 3 around an atom give 5, 17, 29 atoms (4, 12, 12 neighbors), all
     first-shell distances equal a sqrt(3)/4;
   - rock-salt MgO from `examples/mgo_crystal.yaml`: `--shells 2` around Mg
     gives the shipped `mg19o6.xyz` (6 O at 2.105 A, then the 12 + 6 Mg
     bonded to them at 2.977 and 4.210 A) atom for atom after sorting, and
     the written `<stem>_crystal.yaml` gives the same point charges from
     `embed` as the hand-written file;
   - the POSCAR reader: direct equals Cartesian for the same cell, the
     negative scaling factor gives the stated volume, a VASP 4 file without
     the element line is an input error;
   - `cut` -> `passivate --reference` -> the terminator count equals the
     number of dangling bonds `cut` printed.
2. `pyxany/io/poscar.py` (reader only), the crystal YAML reader shared with
   `embed`, `pyxany/cli/cut.py`.
3. The neighbor search reuses the one `passivation/detect.py` builds once
   (ADR 0012, F17).
4. `docs/passivation.md` and `docs/embedding.md` start from `cut`.

## Consequences

- `cut` -> `passivate` -> `embed` is one chain with no hand-typed geometry
  between its steps.
- A cluster cut by `--radius` from a compound is in general not
  stoichiometric; the command reports the composition and leaves the choice
  to the user.
- Lattice constants are whatever the input file holds; the command
  introduces none.
