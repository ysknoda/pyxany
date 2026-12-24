"""``pyxany cut`` -- a cluster, its reference block and its ``embed`` input from a crystal."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from ..config import ConfigError
from ..crystal import cut_cluster, embedding_input, find_center, formula, read_crystal
from ..data.radii import bond_cutoff
from ..io.xyz import write_xyz
from ..parallel import is_root, mpi_print
from . import EXIT_OK
from .embed import DIPOLE_TOL, block_dipole, evjen_charges


def execute(args) -> int:
    if args.radius is not None and not args.radius > 0:
        raise ConfigError("--radius must be positive")
    if args.shells is not None and args.shells < 0:
        raise ConfigError("--shells must not be negative")
    crystal = read_crystal(args.input)
    if args.charge:
        if crystal.charges is not None:
            raise ConfigError(f"{args.input} already gives the charge of every site; "
                              f"--charge is for a POSCAR")
        crystal.charges = _formal_charges(args.charge, crystal.elements)
    if crystal.charges is not None and abs(sum(crystal.charges)) > 1e-6:
        raise ConfigError(f"the formal charges must make the cell neutral; they add up to "
                          f"{sum(crystal.charges):+g}")

    out = Path(args.output)
    reference = out.with_name(f"{out.stem}_reference.xyz")
    embed = out.with_name(f"{out.stem}_crystal.yaml") if crystal.charges is not None else None
    for path in (out, reference, embed):
        if path and path.resolve() == Path(args.input).resolve():
            raise ConfigError(f"this would overwrite the input {args.input} with {path}; "
                              f"choose another -o")

    center = find_center(crystal, args.center)
    cut = cut_cluster(crystal, center, args.radius, args.shells, args.tolerance, out.stem)
    rule = f"radius {args.radius:g} A" if args.radius is not None else f"{args.shells} shells"
    comment = f"{formula(cut.cluster)} cut from {Path(args.input).name}, {args.center}, {rule}"
    spec = embedding_input(crystal, cut, out.name) if embed else None
    if is_root():
        write_xyz(out, cut.cluster, comment)
        write_xyz(reference, cut.reference, f"{comment}, with every atom bonded to it")
        if embed:
            embed.write_text(f"# Written by 'pyxany cut' from {Path(args.input).name}: {comment}.\n"
                             "# The sites are shifted so that the cluster center is (0, 0, 0).\n"
                             + yaml.safe_dump(spec, sort_keys=False, default_flow_style=None))
    if not args.quiet:
        _report(args, crystal, cut, out, reference, embed, spec)
    return EXIT_OK


def _report(args, crystal, cut, out, reference, embed, spec) -> None:
    mpi_print(f"  cluster: {formula(cut.cluster)} ({len(cut.cluster)} atoms)")
    mpi_print(f"  dangling bonds: {cut.n_dangling}")
    mpi_print("  shortest distance of each pair in the crystal (A), and what counts as a bond:")
    for pair, d in cut.graph.shortest.items():
        longest = cut.graph.longest.get(pair)
        verdict = f"bonds up to {longest:.4f}" if longest else "not bonded"
        mpi_print(f"    {'-'.join(pair):>6} {d:8.4f}   cutoff "
                  f"{bond_cutoff(*pair, args.tolerance):.4f}   {verdict}")
    for el, numbers in cut.graph.coordinations().items():
        mpi_print(f"  coordination of {el} in the crystal: {', '.join(map(str, numbers))}")
        if len(numbers) > 1:
            mpi_print(f"  [warning] {el} has several coordination numbers; 'pyxany passivate' "
                      f"uses one per element, so check its terminators")
    if cut.n_isolated and len(cut.cluster) > 1:
        mpi_print(f"  [warning] {cut.n_isolated} atoms have no bond inside the cluster")
    mpi_print(f"  written: {out} (center at the origin)")
    mpi_print(f"           {reference} ({len(cut.reference)} atoms)")
    if embed:
        mpi_print(f"           {embed}")
    if cut.n_dangling:
        tolerance = "" if args.tolerance == 1.20 else f" --tolerance {args.tolerance:g}"
        mpi_print("  next, to terminate the dangling bonds:")
        mpi_print(f"    pyxany passivate {out} --reference {reference}{tolerance}")
    if embed:
        formal = sum(crystal.charges[site] for site, _ in cut.atoms)
        mpi_print(f"  or, to embed the cluster (formal charge {formal:+g}) in point charges:")
        mpi_print(f"    pyxany embed {embed} -o {out.with_name(out.stem + '_charges.xyz')}")
        dipole = block_dipole(*evjen_charges(spec["lattice"], spec["sites"], 1)[:2])
        if np.linalg.norm(dipole) > DIPOLE_TOL:
            mpi_print("  [warning] this cell is polar around the chosen center: 'pyxany embed' "
                      "will refuse it unless --allow-dipole is given. A conventional cell may "
                      "be free of the dipole; a wurtzite cell is not")


def _formal_charges(items, elements) -> list[float]:
    """``--charge Mg=+2,O=-2`` as one charge per site."""
    charges = {}
    for item in ",".join(items).split(","):
        el, _, value = item.partition("=")
        try:
            charges[el.strip()] = float(value)
        except ValueError:
            raise ConfigError(f"--charge {item!r}: expected ELEMENT=CHARGE, "
                              f"e.g. Mg=+2,O=-2") from None
    wrong = set(charges) ^ set(elements)
    if wrong:
        raise ConfigError(f"--charge must name every element of the crystal and no other; "
                          f"check {', '.join(sorted(wrong))}")
    return [charges[el] for el in elements]
