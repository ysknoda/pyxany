# pyxany

> **Alpha release.** This project is under active development.
> Interfaces, behavior, and output formats may change without notice
> between releases, and it has not yet been broadly tested. Do not
> rely on it for production use.

All-electron **DV-Xα** (Discrete Variational Xα) molecular orbital calculations,
with a command-line interface aimed at semiconductor cluster models.

Slater-type, contracted-Gaussian and numerical atomic orbital basis sets;
restricted and unrestricted Kohn-Sham SCF; analytic nuclear forces; geometry
optimization; and **pseudo-hydrogen passivation** of dangling bonds using the
electron-counting rule.

## Features

- Restricted and unrestricted X-alpha SCF with DIIS/EDIIS, Fermi smearing, a
  superposition-of-atomic-densities guess, and checkpoint/restart
  (`--restart`, also for an interrupted geometry optimization).
- Analytic nuclear forces (including the grid-weight terms), geometry
  optimization, coordinate scans.
- Clusters cut out of a crystal, from a POSCAR or a crystal YAML (`pyxany cut`).
- Pseudo-hydrogen passivation (`pyxany passivate`) and point-charge (Madelung)
  embedding of ionic clusters (`pyxany embed`, [docs/embedding.md](docs/embedding.md)).
- Element-specific X-alpha parameters: Schwarz's alpha_HF table or a
  spin-polarized recomputation, H-Rn (`scf.alpha: alpha_hf`).
- Slater transition state for valence and core ionization and excitation
  energies (`transition_state:`).
- Mulliken, Loewdin and Mayer analyses, bond overlap populations with
  COOP-type and partial-DOS figures, dipole moments.
- Gaussian cube files of orbitals, densities and the electrostatic potential,
  from a run or later from its checkpoint (`pyxany cube`).
- A Python API (`pyxany.run`, `pyxany.optimize`, `pyxany.scan`).
- Optional numba kernels and MPI domain decomposition for clusters of a few
  hundred atoms.

## Installation

```bash
pip install "pyxany @ git+https://github.com/ysknoda/pyxany.git"
```

or, from a clone, `pip install -e .`. Required: Python ≥ 3.10, NumPy ≥ 2.0,
SciPy ≥ 1.15 (for `scipy.integrate.lebedev_rule`), PyYAML. Optional extras:

```bash
pip install -e ".[fast]"    # numba: compiled kernels; without it the numpy path gives the same numbers, slower
pip install -e ".[mpi]"     # mpi4py: grid decomposition under mpirun; without it runs are serial
pip install -e ".[plot]"    # matplotlib: summary and bonding figures; without it they are skipped
pip install -e ".[all]"     # all three
```

## Quick start

```bash
pyxany init water                  # writes water.yaml + water.xyz
pyxany run water.yaml              # energy, forces, populations, dipole
```

A calculation is described by exactly two files: an **`.xyz`** structure and a
**`.yaml`** holding every setting.

```yaml
molecule:
  name:      water
  structure: water.xyz
  charge:    0
  mult:      1
basis:
  set: dz
grid:
  n_r: 45
  n_a: 12
scf:
  alpha: 0.7
forces:
  enabled: true
```

## Commands

| command | purpose |
|---|---|
| `pyxany run in.yaml` | single-point SCF: energy, forces, populations, dipole |
| `pyxany opt in.yaml` | geometry optimization (L-BFGS-B on analytic forces) |
| `pyxany forces in.yaml --compare` | analytic forces, checked against finite differences |
| `pyxany scan in.yaml --coord bond:0,1 --range 1.0 1.6 --steps 13` | energy scan → CSV |
| `pyxany cube in.yaml --orbital homo,lumo --esp` | cube files from the checkpoint of a finished run |
| `pyxany cut POSCAR --center Si1 --radius 4.6 -o si29.xyz` | cut a cluster out of a crystal, with its `passivate` reference and `embed` input |
| `pyxany passivate cluster.xyz` | add hydrogen / pseudo-hydrogen terminators |
| `pyxany embed crystal.yaml -o charges.xyz` | point charges of the surrounding crystal (Evjen block) |
| `pyxany gridcheck in.yaml` | integration-grid quality diagnostic |
| `pyxany validate in.yaml` | check the input and print the resolved settings |
| `pyxany basis dz --element Se` | basis-set coverage |
| `pyxany info` | versions, active backend, MPI ranks |

Any setting can be overridden without editing the file:

```bash
pyxany run water.yaml --set scf.alpha=0.75 --set grid.n_r=40 --basis dzp
```

`--dry-run` reports grid size, memory and screening before committing to a job.
Exit codes let batch scripts branch on the outcome: `0` success, `1` input
error, `2` SCF not converged, `3` runtime error, `4` optimization not converged.

### From Python

```python
import pyxany

result = pyxany.run("water.yaml", overrides={"scf.alpha": 0.75})
print(result.converged, result.energy, result.gap_ev)   # Hartree, eV
print(result.forces)                                    # Hartree/Bohr
result.write("results")                                 # the files 'pyxany run' writes

opt = pyxany.optimize("water.yaml")
curve = pyxany.scan("water.yaml", coord="bond:0,1", start=0.8, stop=1.2, steps=9)
print(opt.converged, curve.minimum)
```

The input is a YAML path, a mapping with the same keys, or a `Config`. The
functions print nothing (`verbosity=1` prints what the command does) and write
nothing until `write()` is called; `checkpoint="file.npz"` and `restart=` keep
and reuse the SCF state, and `optimize(..., resumable=True)` followed by
`optimize(..., restart=True)` continues an interrupted optimization. An unconverged calculation is returned with
`converged == False`, so check it; a bad input raises
`pyxany.config.ConfigError`. `result.scf` holds the matrices and orbitals, and
`result.to_dict()` is the content of `<prefix>_results.json`.

**Provisional:** while the package is alpha, this API may change between
releases.

### Parallel and long runs

```bash
mpirun -n 8 pyxany run cluster.yaml
nohup setsid mpirun -n 128 pyxany run big.yaml --log run.log &
```

The DV grid is domain-decomposed across ranks; output and file writes happen on
rank 0 only.

## Pseudo-hydrogen passivation

A cluster cut from a crystal has dangling bonds that put spurious states in the
gap. Terminating them with hydrogens of *fractional* nuclear charge satisfies the
electron-counting rule and removes those states.

Following Deng, Li, Li & Wei, *Phys. Rev. B* **85**, 195328 (2012):

```
anion  terminator:  α = (8 − Z) / N
cation terminator:  α = (2M − Z) / M
```

with `Z` the valence-electron count and `N`, `M` the coordination numbers.
**The charge depends on the coordination number, not just on the element** — in
rock salt (N = M = 6) an oxygen terminator carries 1/3 and a magnesium
terminator 5/3, while the tetrahedral values would be 1/2 and 3/2.

```bash
pyxany cut POSCAR --center Cd1 --shells 2 -o cdse.xyz
pyxany passivate cdse.xyz --reference cdse_reference.xyz \
     -o cdse_h.xyz --emit-yaml cdse_h.yaml
pyxany opt cdse_h.yaml --freeze-core      # relax only the terminators
```

| material | structure | anion → α | cation → α |
|---|---|---|---|
| Si, Ge, C | diamond | 1 | 1 |
| GaAs, InP, GaN | zinc blende / wurtzite | 3/4 | 5/4 |
| ZnO, ZnS, CdSe | wurtzite / zinc blende | 1/2 | 3/2 |
| MgO | rock salt | 1/3 | 5/3 |
| TiO₂ | rutile | 2/3 | 4/3 |
| CuCl | zinc blende | 1/4 | 7/4 |

All of these coincide with the pseudo-hydrogen charges distributed with VASP.

Because `pyxany` is an all-electron code there is **no pseudopotential to
parameterize**: a terminator is fully specified by its charge, and its basis
function is obtained by solving the spherical Kohn-Sham problem for that charge
rather than being fitted. The X–H\* distance starts from a covalent-radius
estimate and is then relaxed with the code's own forces.

Setting `--scheme hydrogen` uses ordinary hydrogen everywhere instead, which is
the comparison the reference paper is about.

## When the SCF will not converge

A cluster with a crowded frontier often has two orbitals a fraction of a
millihartree apart. The occupation then swaps between them from iteration to
iteration and the density never settles, even though the energy is already
stable to five digits. `pyxany` recognizes this and says so:

```
  [NOT CONVERGED] after 150 iterations
  [diagnosis] the energy is stable to 3.2e-04 Ha but the density is
  not settling, and the HOMO-LUMO gap is only 0.0099 eV (3.63e-04 Ha).
  Near-degenerate frontier orbitals let the occupation swap between
  iterations. Fermi smearing removes the ambiguity:

      pyxany run <input.yaml> --set scf.smearing=0.002
```

On the Cd₄Se₄H₁₂ example that takes it from 150 iterations without converging to
17 iterations converged, at a *lower* total energy. Report `E_free` rather than
`E_total` when smearing is on, and check the result against a second width.

## Accuracy

Every physical ingredient is validated against an independent reference rather
than against itself; `tests/` runs these as assertions.

| quantity | check | result |
|---|---|---|
| grid | ∫ρ dV vs electron count, 1–5 atoms | exact to < 1e-5 |
| Becke weights | Σ_A w_A(r) = 1 | machine precision |
| real harmonics | orthonormality, l ≤ 3 | 1e-15 |
| Xα coefficient | α = 2/3 reproduces Dirac exchange | machine precision |
| kinetic energy | H 1s, T = ζ²/2 | 10 digits |
| two-center overlap | H₂ 1s–1s vs closed form | 1e-9 … 1e-11 |
| Hartree potential | Gaussian charges vs erf(r)/r | 3e-5 relative on E_H, converging at order 4 |
| atomic solver | hydrogenic 1s/2s/2p/3d | ε exact, R to 1e-11 |
| analytic forces | vs central finite differences (incl. grid-motion terms) | 2.5e-5 Ha/Bohr (H2, coarse grid) |
| force sum rule | \|Σ_A F_A\| | 1e-15 |
| numba vs numpy | total energy | 1e-16 |
| whole SCF | vs PySCF, same X-alpha functional and Gaussian basis, 12 molecules incl. UKS (dev-only, skipped without PySCF) | E 1.2 mHa at the test grid → 0.2 mHa converged; Mulliken q 1e-4 e; dipole 8e-4 D |

Physically, Xα/DZ lands ~1 % above Hartree-Fock for closed-shell molecules
(CO −111.69 vs −112.79 Ha; H₂O −75.29 vs −76.07 Ha), which is the expected
behavior of the functional rather than a numerical error.

## Limitations

- **Non-relativistic.** Neither scalar-relativistic nor spin-orbit effects are
  included. Valence properties of compounds with heavy elements (fifth period
  and beyond) and absolute core-level energies (several eV already for Si 1s)
  carry that error; core-level chemical shifts largely cancel it. The commands
  warn when an element beyond Kr is present, and the report of a 1s core hole
  estimates the missing shift.
- Exchange only (X-alpha); no correlation functional.
- One initial spin guess, so an open-shell or transition-metal result should
  be checked against alternatives by hand.

The planned work is in [docs/adr/0016-roadmap-after-0.2.0a4.md](docs/adr/0016-roadmap-after-0.2.0a4.md);
input keys are documented in [docs/input_format.md](docs/input_format.md).

## References

- Ellis & Painter, *Phys. Rev. B* **2**, 2887 (1970) — DV method
- Adachi & Tsukada, *J. Phys. Soc. Jpn* **45**, 875 (1978) — DV-Xα
- Becke, *J. Chem. Phys.* **88**, 2547 (1988) — fuzzy-cell partitioning
- Treutler & Ahlrichs, *J. Chem. Phys.* **102**, 346 (1995) — M4 radial grid
- Pulay, *Chem. Phys. Lett.* **73**, 393 (1980) — DIIS
- Kudin, Scuseria & Cancès, *J. Chem. Phys.* **116**, 8255 (2002) — EDIIS
- Clementi & Raimondi, *J. Chem. Phys.* **38**, 2686 (1963) — single-zeta STO
- Clementi & Roetti, *At. Data Nucl. Data Tables* **14**, 177 (1974) — double/triple-zeta STO
- Cordero *et al.*, *Dalton Trans.* 2832 (2008) — covalent radii
- Deng, Li, Li & Wei, *Phys. Rev. B* **85**, 195328 (2012) — pseudo-hydrogen passivation

## Testing

```bash
pip install -e ".[dev,fast,plot]"
pytest -m "not slow and not mpi"     # fast suite, a few minutes
pytest -m slow                       # validation on real molecules and clusters (~15 min;
                                     # on GitHub only when CI is started by hand)
pytest -m mpi                        # serial/parallel agreement (needs the mpi extra and mpirun)
ruff check pyxany tests tools
```

The cross-validation against PySCF (`tests/test_tier_a_pyscf.py`) runs only
where PySCF is installed; it is a development tool, not a dependency.

## License

MIT -- see [LICENSE](LICENSE).
