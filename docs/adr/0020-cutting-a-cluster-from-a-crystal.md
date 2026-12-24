# 0020. Cutting a cluster from a crystal

- Status: Accepted; implemented 2026-12-24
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
pyxany cut POSCAR --center Si1 --radius 4.6 -o si29.xyz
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

## As implemented

Two statements above were wrong, found before the code was written:

- **`--shells 3` in Si gives 41 atoms, not 29.** The first example and step 1
  mixed up two definitions. Shells of the bond graph hold 4, 12, 24 atoms;
  29 (47, 87) is the count by distance, `--radius 4.6` (6.0, 7.1). The
  definition of `--shells` stands, since Mg19O6 needs it; the example above is
  corrected.
- **The bond rule of `passivate` joined cations.** Mg-Mg in MgO is at 2.977 A,
  inside 1.20 x 2 x 1.41 = 3.384 A, so `--shells 2` could not give Mg19O6, and
  `passivate` already took Mg there for 18-coordinate. The shared rule now
  drops a pair of metal atoms that both bond to nonmetals and are further apart
  than 1.1 times that bond. Nearest cations are at least 2/sqrt(3) = 1.15 bond
  lengths apart in CsCl, 1.41 in rock salt and 1.63 in zinc blende; the Ga-Ga
  pair of GaSe, a real bond, is as long as its Ga-Se bond and stays.

Settled while writing the code (`pyxany/crystal.py`, `pyxany/io/poscar.py`,
`pyxany/cli/cut.py`):

- The neighbor search is periodic, on the sites of the cell, rather than
  `neighbor_lists` on a finite block; the rule is the same function.
- `<stem>_reference.xyz` is the cluster plus every atom bonded to it, which is
  the smallest block with full coordination for every cluster atom.
- `passivate --reference` also takes the coordination numbers from the
  reference; in MgO6 no O shows its bulk coordination.
- `<stem>_crystal.yaml` has `origin` (0, 0, 0) and shifted sites, because
  `embed` centers its block on fractional (0, 0, 0); any other origin would put
  the cluster off the middle of the block. `cells` grows with the cluster.
- Atoms closer than half the sum of their covalent radii are an input error.
  An output that would overwrite the input is refused.
- `cut` warns about a polar cell, which `embed` refuses, and about an element
  with several coordination numbers, for which `passivate` has only one charge.

Checked against ASE for rutile, wurtzite, zinc blende, CsCl, rock salt,
fluorite, perovskite, GaSe and fcc: coordination numbers and the number of atoms
within 6.3 A agree. `cut` and `passivate` reproduce the shipped `mgo6h.xyz`.

## Consequences

- `cut` -> `passivate` -> `embed` is one chain with no hand-typed geometry
  between its steps.
- A cluster cut by `--radius` from a compound is in general not
  stoichiometric; the command reports the composition and leaves the choice
  to the user.
- Lattice constants are whatever the input file holds; the command
  introduces none.
