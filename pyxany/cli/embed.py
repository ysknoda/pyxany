"""``pyxany embed`` -- point charges of the surrounding crystal (ADR 0010).

Reads a small YAML description of the crystal::

    lattice:            # conventional cell vectors, Angstrom (rows)
      - [4.21, 0, 0]
      - [0, 4.21, 0]
      - [0, 0, 4.21]
    sites:              # [label, fractional x, y, z, formal charge]
      - [Mg, 0.0, 0.0, 0.0, +2]
      - [O,  0.5, 0.0, 0.0, -2]
      ...
    origin: [0, 0, 0]   # Cartesian position (Angstrom) of fractional (0, 0, 0)
    cells: 3            # block 2 cells + 1 wide, centered on the origin
    cluster: mgo6.xyz   # quantum atoms; lattice sites on them are left out

and writes ``label x y z q`` lines for ``embedding.charges``. The block is
neutral by Evjen's construction (Phys. Rev. 39, 675 (1932)): sites on a face
of the block carry 1/2 of their charge, on an edge 1/4, on a corner 1/8, so a
neutral conventional cell gives a neutral block whose Madelung potential
converges quickly with ``cells``.

The block is dipole-free only when the cell is: rock salt and zinc blende are,
a polar cell such as wurtzite is not (ZnO: 0.058 e/A^2 at every block size, a
spurious ~1.7 V/A field on the cluster; ADR 0012, F16). The block dipole is
therefore computed and a dipolar block is refused unless ``--allow-dipole``.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import yaml

from ..config import ConfigError
from ..embedding import write_charges
from ..io.xyz import read_xyz
from ..parallel import is_root, mpi_print
from . import EXIT_INPUT, EXIT_OK


def evjen_charges(lattice, sites, cells: int, origin=(0.0, 0.0, 0.0), tol: float = 1e-6):
    """``(positions_ang, charges, labels)`` of an Evjen-weighted block of cells."""
    L = np.asarray(lattice, dtype=float)
    # 2 cells + 1 cells wide, centered on fractional (0, 0, 0): the cluster sees a
    # symmetric surrounding, and any integer width keeps Evjen's neutrality
    lo, hi = -cells - 0.5, cells + 0.5
    pos, q, lab = [], [], []
    rng = range(-cells - 1, cells + 2)
    for i in rng:
        for j in rng:
            for k in rng:
                for label, fx, fy, fz, charge in sites:
                    u = np.array([i + fx, j + fy, k + fz], dtype=float)
                    if np.any(u < lo - tol) or np.any(u > hi + tol):
                        continue
                    on_face = (np.abs(u - lo) < tol) | (np.abs(u - hi) < tol)
                    weight = 0.5 ** int(on_face.sum())
                    pos.append(u @ L + np.asarray(origin, dtype=float))
                    q.append(weight * float(charge))
                    lab.append(str(label))
    return np.asarray(pos), np.asarray(q), lab


#: |block dipole| (e A) above which the block is refused. Rock salt and zinc
#: blende give ~1e-11; wurtzite ZnO 74 at cells = 1.
DIPOLE_TOL = 1e-3


def block_dipole(positions, charges) -> np.ndarray:
    """Dipole of the point charges, e A (origin-independent for a neutral block)."""
    return np.asarray(charges, dtype=float) @ np.asarray(positions, dtype=float)


def remove_cluster_sites(positions, charges, labels, cluster, tol: float = 0.1,
                         check_elements: bool = True):
    """Drop lattice sites occupied by (non-terminator) cluster atoms.

    Returns the remaining charges and the formal charge of the removed sites,
    which the cluster must carry for the whole system to stay neutral.

    A site's label must name the element of the cluster atom on it: with the
    origin shifted by a/2 the MgO example put its central Mg on an O site, was
    surrounded by +2 charges and was told to carry -26 instead of +26
    (ADR 0012 P0). ``check_elements=False`` allows intended substitutions.
    """
    keep = np.ones(len(charges), dtype=bool)
    removed = 0.0
    for atom in cluster:
        if atom.is_pseudo:
            continue
        d = np.linalg.norm(positions - atom.pos_angstrom, axis=1)
        hit = np.where(keep & (d < tol))[0]
        if len(hit) == 0:
            raise ConfigError(
                f"cluster atom {atom.symbol} at {atom.pos_angstrom} is not on a "
                f"lattice site (within {tol} A); check origin and lattice"
            )
        if check_elements:
            wrong = [labels[h] for h in hit if _label_element(labels[h]) != atom.element]
            if wrong:
                raise ConfigError(
                    f"cluster atom {atom.symbol} at {np.round(atom.pos_angstrom, 4)} sits "
                    f"on a lattice site labelled {wrong[0]!r}: check origin and sites, or "
                    f"pass --allow-substitution for an intended substitution"
                )
        keep[hit] = False
        removed += float(charges[hit].sum())
    kept_labels = [lab for lab, k in zip(labels, keep, strict=True) if k]
    return positions[keep], charges[keep], kept_labels, removed


def _label_element(label: str) -> str:
    """Element symbol at the start of a site label ('O', 'O1', 'Zn_2', 'MG' -> 'Mg')."""
    from ..data import elements as elem

    letters = ""
    for ch in str(label):
        if not ch.isalpha() or len(letters) == 2:
            break
        letters += ch
    two = letters[:1].upper() + letters[1:2].lower()
    if len(letters) == 2 and elem.is_supported(two):
        return two
    return letters[:1].upper()


def execute(args) -> int:
    try:
        spec = yaml.safe_load(Path(args.input).read_text())
        base = Path(args.input).resolve().parent
        lattice, sites = spec["lattice"], spec["sites"]
        cells = int(spec.get("cells", 3))
        origin = spec.get("origin", [0.0, 0.0, 0.0])
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        mpi_print(f"  [error] {args.input}: {exc}")
        return EXIT_INPUT

    pos, q, lab = evjen_charges(lattice, sites, cells, origin)
    cell_charge = sum(float(s[4]) for s in sites)
    dip = block_dipole(pos, q)
    if np.linalg.norm(dip) > DIPOLE_TOL:
        message = (
            f"the Evjen block has a dipole of {np.linalg.norm(dip):.3g} e A "
            f"({dip[0]:+.3g}, {dip[1]:+.3g}, {dip[2]:+.3g}): the cell is polar (e.g. "
            f"wurtzite), so the block puts a spurious uniform field on the cluster "
            f"that does not vanish with more cells. Use a dipole-free cell"
        )
        if not getattr(args, "allow_dipole", False):
            mpi_print(f"  [error] {message}, or pass --allow-dipole to write it anyway.")
            return EXIT_INPUT
        mpi_print(f"  [warning] {message}; written anyway (--allow-dipole).")
    removed = 0.0
    if spec.get("cluster"):
        path = Path(spec["cluster"])
        cluster = read_xyz(path if path.is_absolute() else base / path)
        try:
            pos, q, lab, removed = remove_cluster_sites(
                pos, q, lab, cluster,
                check_elements=not getattr(args, "allow_substitution", False))
        except ValueError as exc:
            mpi_print(f"  [error] {exc}")
            return EXIT_INPUT

    header = (
        f"Evjen block of {2 * cells + 1}^3 cells (+ faces) from {args.input}; "
        f"cluster sites removed carry {removed:+g}"
    )
    if is_root():   # every rank used to write the same file under mpirun
        write_charges(args.output, pos, q, lab, header)
    mpi_print(f"  {len(q)} point charges written to {args.output}")
    mpi_print(
        f"  net charge of the point charges {q.sum():+.6f}; "
        f"of the conventional cell {cell_charge:+g}"
    )
    if spec.get("cluster"):
        mpi_print(
            f"  the lattice sites replaced by the cluster carry {removed:+g}: give the "
            f"cluster molecule.charge = {removed:+g} for overall neutrality"
        )
    # embedding.charges is resolved relative to the *input file*, not to the
    # directory pyxany runs in: give the path both ways (ADR 0012 P0)
    out = Path(args.output).resolve()
    rel = os.path.relpath(out, base)
    mpi_print(f"  in an input file next to {Path(args.input).name}:")
    mpi_print(f"    embedding: {{charges: {rel}, units: angstrom}}")
    mpi_print("  (embedding.charges is relative to the input file's directory;")
    mpi_print(f"   from anywhere else use the absolute path {out})")
    return EXIT_OK
