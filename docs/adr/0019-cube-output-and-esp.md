# 0019. Cube output and electrostatic potential

- Status: Accepted; implemented 2026-12-24
- Date: 2026-11-17
- Decisions: Q96, Q104
- Roadmap item: A2 (ADR 0016)
- Changes: ADR 0013 (the `properties.esp` key)

## Context

The primary use of the code is to judge gap and frontier states of cluster
models, in particular whether an orbital belongs to the material or to the
terminators. Today that is read from Loewdin weights; nothing can be looked
at. Molden output was rejected (ADR 0012) because it cannot hold the
numerical basis; a Gaussian cube file is a grid of values and does not care
about the basis.

ADR 0013 kept the inert key `properties.esp: {enabled, n_pts, margin}` to be
implemented with the cube output; until then `enabled: true` is an error.

An SCF checkpoint (`<prefix>_scf.npz`, ADR 0004) holds P, C, the eigenvalues
and the occupations, and the basis is rebuilt from the input, so a cube can
be written from a finished run without repeating its SCF.

## Decision

**Where (Q96.1).** Both in the run and afterwards, from one function:

- in `pyxany run`, from the `output.cube` block;
- `pyxany cube in.yaml --restart <prefix>_scf.npz [--orbital homo,lumo]
  [--density] [--spin-density] [--difference-density] [--esp]`, which reads
  the checkpoint (system fingerprint checked as for a restart) and runs no
  SCF. On a large cluster, choosing another orbital must not cost an SCF.

**What (Q96.2).**

| quantity | file | unit |
|---|---|---|
| molecular orbital(s): index (1-based by energy, as in `transition_state`), `homo`, `lumo`, `homo-1`, `lumo+2`; for UKS with a spin | `<prefix>_mo_<n>[_a\|_b].cube` | Bohr^-3/2 |
| total electron density | `<prefix>_density.cube` | e/Bohr^3 |
| spin density rho_alpha - rho_beta (UKS only) | `<prefix>_spin.cube` | e/Bohr^3 |
| difference density against the SAD guess | `<prefix>_diffdens.cube` | e/Bohr^3 |
| electrostatic potential | `<prefix>_esp.cube` | Hartree/e |

The electrostatic potential is that of the nuclei (terminators with their
fractional charge), the electrons, and the embedding charges with their
Gaussian width if there are any:
`V(r) = sum_A Z_A/|r - R_A| - int rho(r')/|r - r'| dr' + V_emb(r)`,
positive where a positive test charge is repelled. Points closer to a nucleus
than the grid spacing are written as computed; viewers clip them.

**Keys (Q96.3).** One block, replacing `properties.esp`:

```yaml
output:
  cube:
    orbitals: []            # e.g. [homo, lumo, 12]; empty: none
    density: false
    spin_density: false
    difference_density: false
    esp: false
    spacing: 0.3            # Bohr
    margin: 3.0             # Angstrom, around the nuclei
```

`properties.esp` becomes a removed key with a message pointing to
`output.cube.esp`, like the other keys ADR 0013 removed. This replaces
ADR 0013's decision to keep it: the potential is one of five volumetric
outputs sharing a grid, not a property with its own grid settings.

**Grid (Q96.4, Q104).** A box around the nuclei, extended by `margin`, with
points `spacing` apart. Spacing rather than a point count, so that resolution
does not depend on cluster size. Defaults `spacing: 0.3` Bohr and
`margin: 3.0` A (the value the old `properties.esp.margin` had). The margin is
in Angstrom like every length in the input; the spacing is in Bohr because it
is a property of the cube file, whose header is in Bohr. File size is the
point count times about 13 bytes per value:

| system | 0.2 Bohr | 0.25 | 0.3 | 0.4 |
|---|---|---|---|---|
| H2O | 4 MB | 2 MB | 1 MB | < 1 MB |
| Si5H12 | 18 MB | 9 MB | 5 MB | 2 MB |
| Mg19O6 | 34 MB | 17 MB | 10 MB | 4 MB |
| Si47H60 (26 Bohr across) | 86 MB | 45 MB | 26 MB | 11 MB |

(computed 2026-11-17 from the example geometries, margin 3.0 A.) The default
is a viewing resolution for valence orbitals and has no effect on any
computed number; core regions need a smaller spacing.

## Implementation steps

1. Tests first:
   - the cube of the total density, summed times the voxel volume, gives the
     electron count to the accuracy a 0.3 Bohr grid allows for H2 (a
     tolerance measured and stated in the test, tightening at 0.15 Bohr);
   - an orbital cube integrates to 1 under the same rule and reproduces
     `chi @ C` at chosen points exactly;
   - the electrostatic potential of a spherical Gaussian charge equals
     `erf(sqrt(a) r)/r` (the anchor of `tests/test_coulomb.py`), and that of
     H2O far from the molecule approaches the dipole potential of the
     computed dipole;
   - `pyxany cube` from a checkpoint writes the same file as the in-run
     output, byte for byte;
   - `properties.esp` is rejected with its message.
2. Evaluation in blocks of points through the existing basis evaluator
   (`basis/evaluate.py`), so memory is bounded by `grid.chunk_size`.
3. The Hartree part of the potential needs the multipole solver's potential
   at points off the DV grid; if `integrals/coulomb.py` cannot do that
   without change, extending it is part of this item.
4. Under MPI the cube points are distributed like the DV grid and gathered
   to rank 0, which writes.
5. `docs/input_format.md`: the block, the output files, the removed key.

## As implemented

Corrections and details settled while writing the code
(`pyxany/properties/volumetric.py`, `pyxany/io/cube.py`):

- **The checkpoint lacked two things the context above assumed.** For an open
  shell it held the alpha orbitals only, and it had a digest of the geometry
  but no positions. Both were added (`C_b`, `eps_b`, `occ_b`, `positions`); the
  format version is unchanged because older files remain readable. Positions
  are compared to 1e-4 Bohr, so the 8-decimal `_final.xyz` of an optimization
  is accepted.
- **Spin** is the suffix `_a` or `_b` (`homo_b`, `12_a`), as in the file names.
  Without it both spins are written, each with its own homo and lumo.
- **Impossible requests** (a spin density of a closed shell, an orbital beyond
  the basis) are refused before the SCF.
- `pyxany cube --restart` defaults to `<outdir>/<prefix>_scf.npz`; its options
  replace the `output.cube` block.
- `integrals/coulomb.py` could already evaluate off the DV grid; it was split
  into projection and evaluation, so that blocks of points share one projection.
- `RunResult.write` must now be called by every MPI rank when cubes are asked
  for (they are evaluated by all ranks and written by rank 0).
- `pyxany opt` writes no cubes, like the figures; use `pyxany cube` on its
  checkpoint.

Measured: H2 in sz integrates to 2.0006 electrons at 0.3 Bohr and 1.99995 at
0.15. The potential of a nucleus with a Gaussian charge is exact to 6e-6
Hartree/e with 100 radial points and converges to 7e-8 with 160. Five
quantities for Si5H12 (75^3 points) take 9 s from the checkpoint.

## Consequences

- Input files with `properties.esp` stop loading, with a message naming the
  new key. `pyxany init` templates and the examples do not write it.
- A cube per quantity can be tens of MB for a 100-atom cluster; all outputs
  are off by default.
- The difference density needs the SAD density on the cube points, i.e. the
  atomic solutions the guess already computes.
