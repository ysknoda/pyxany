"""A periodic crystal, and clusters cut out of it (ADR 0020).

Lengths are in Angstrom throughout this module; lattice vectors are rows.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .config import ConfigError
from .constants import ANG_TO_BOHR
from .data import elements as elem
from .data.radii import bond_cutoff, covalent_radius
from .molecule import Atom, Molecule
from .passivation.detect import is_metal_contact, shortest_metal_bonds

#: Atoms closer than this fraction of the summed covalent radii are an error in
#: the file: 0.66 A for O-O, 1.41 A for Mg-Mg. The triple bond of N2 is at 0.77.
OVERLAP = 0.5

#: A site counts as lying at the requested center within this distance (Angstrom).
ON_SITE = 0.05


@dataclass
class Crystal:
    lattice: np.ndarray          #: (3, 3), Angstrom, vectors as rows
    elements: list[str]
    fractional: np.ndarray       #: (n, 3)
    charges: list[float] | None = None   #: formal charge per site
    labels: list[str] | None = None      #: site labels, default the element
    cells: int = 3               #: size of the Evjen block of ``pyxany embed``
    source: str = "crystal"

    def __post_init__(self) -> None:
        if not np.linalg.norm(self.lattice, axis=1).all() or self.volume < 1e-6 * np.prod(
                np.linalg.norm(self.lattice, axis=1)):
            raise ConfigError(f"{self.source}: the lattice vectors span no volume")
        for el in self.elements:
            if not elem.is_supported(el):
                raise ConfigError(f"{self.source}: {el!r} is not a supported element")
        if not self.elements:
            raise ConfigError(f"{self.source}: the cell holds no atoms")
        self.labels = self.labels or list(self.elements)

    @property
    def volume(self) -> float:
        return float(abs(np.linalg.det(self.lattice)))

    def images_within(self, point, radius: float):
        """``(site, cell, vector from point, distance)`` of all atoms within ``radius``.

        ``point`` is fractional. ``cell`` holds the integer translations.
        """
        # lattice planes along vector k are 1 / |reciprocal vector k| apart
        reach = radius * np.linalg.norm(np.linalg.inv(self.lattice), axis=0)
        delta = self.fractional - np.asarray(point, dtype=float)
        lo = np.floor(-reach - delta.max(axis=0)).astype(int)
        hi = np.ceil(reach - delta.min(axis=0)).astype(int)
        cells = np.stack(np.meshgrid(*[np.arange(a, b + 1) for a, b in zip(lo, hi, strict=True)],
                                     indexing="ij"), axis=-1).reshape(-1, 3)
        vectors = (delta[None, :, :] + cells[:, None, :]) @ self.lattice
        d = np.linalg.norm(vectors, axis=2)
        c, s = np.nonzero(d <= radius)
        return s, cells[c], vectors[c, s], d[c, s]


def read_crystal(path) -> Crystal:
    """A crystal YAML (``.yaml``/``.yml``) or a VASP POSCAR/CONTCAR (anything else)."""
    suffix = Path(path).suffix.lower()
    if suffix in (".yaml", ".yml"):
        return read_crystal_yaml(path)[0]
    if suffix == ".cif":
        raise ConfigError(f"{path}: CIF is not supported; convert it to a POSCAR, e.g. with VESTA")
    from .io.poscar import read_poscar

    return read_poscar(path)


def read_crystal_yaml(path) -> tuple[Crystal, dict]:
    """The input of ``pyxany embed``: the crystal and the whole file as a dict."""
    try:
        spec = yaml.safe_load(Path(path).read_text())
        lattice = np.array(spec["lattice"], dtype=float)
        sites = [(str(s[0]), [float(x) for x in s[1:4]], float(s[4])) for s in spec["sites"]]
        cells = int(spec.get("cells", 3))
    except KeyError as exc:
        raise ConfigError(f"{path}: missing key {exc}") from None
    except (IndexError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise ConfigError(f"{path}: {exc}; expected lattice (3 vectors) and sites "
                          f"([label, x, y, z, charge])") from None
    if lattice.shape != (3, 3):
        raise ConfigError(f"{path}: lattice must be three vectors of three numbers")
    labels = [s[0] for s in sites]
    return Crystal(lattice, [element_of_label(s) for s in labels],
                   np.array([s[1] for s in sites]).reshape(-1, 3), [s[2] for s in sites],
                   labels, cells, str(path)), spec


def element_of_label(label: str) -> str:
    """Element symbol at the start of a site label ('O', 'O1', 'Zn_2', 'MG' -> 'Mg')."""
    letters = ""
    for ch in str(label):
        if not ch.isalpha() or len(letters) == 2:
            break
        letters += ch
    two = letters[:1].upper() + letters[1:2].lower()
    if len(letters) == 2 and elem.is_supported(two):
        return two
    return letters[:1].upper()


class BondGraph:
    """Bonded neighbors of every site, by the rule ``pyxany passivate`` uses."""

    def __init__(self, crystal: Crystal, tolerance: float = 1.20) -> None:
        self.crystal = crystal
        els = crystal.elements
        reach = tolerance * 2.0 * max(covalent_radius(el) for el in els)
        found, self.shortest = [], {}
        for i, el in enumerate(els):
            near = [(int(s), tuple(int(x) for x in c), float(d)) for s, c, _, d in
                    zip(*crystal.images_within(crystal.fractional[i], reach), strict=True)
                    if (s != i or np.any(c))]
            for s, _, d in near:
                pair = _pair(el, els[s])
                if d < OVERLAP * (covalent_radius(el) + covalent_radius(els[s])):
                    raise ConfigError(
                        f"{crystal.source}: {el} (atom {i + 1}) and {els[s]} (atom {s + 1}) are "
                        f"{d:.3f} A apart. Check the lattice, Direct against Cartesian "
                        f"coordinates, and partially occupied sites")
                self.shortest[pair] = min(d, self.shortest.get(pair, np.inf))
            found.append([(s, c, d) for s, c, d in near if d < bond_cutoff(el, els[s], tolerance)])
        limits = shortest_metal_bonds((els[i], els[s], d) for i, row in enumerate(found)
                                      for s, _, d in row)
        #: site -> [(site, cell translation)]
        self.neighbors = [[(s, c) for s, c, d in row
                           if not is_metal_contact(els[i], els[s], d, limits)]
                          for i, row in enumerate(found)]
        #: element pair -> longest bond
        self.longest: dict[tuple[str, str], float] = {}
        for i, row in enumerate(found):
            for s, c, d in row:
                if (s, c) in self.neighbors[i]:
                    pair = _pair(els[i], els[s])
                    self.longest[pair] = max(d, self.longest.get(pair, 0.0))

    def around(self, atom) -> list:
        site, cell = atom
        return [(s, (cell[0] + c[0], cell[1] + c[1], cell[2] + c[2]))
                for s, c in self.neighbors[site]]

    def coordinations(self) -> dict[str, list[int]]:
        """The coordination numbers each element has in the crystal."""
        out: dict[str, set] = {}
        for el, row in zip(self.crystal.elements, self.neighbors, strict=True):
            out.setdefault(el, set()).add(len(row))
        return {el: sorted(out[el]) for el in sorted(out, key=elem.atomic_number)}


def _pair(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((a, b), key=elem.atomic_number))


@dataclass
class Cut:
    cluster: Molecule
    reference: Molecule          #: the cluster plus every atom bonded to it
    atoms: list                  #: (site, cell) of the cluster atoms
    center: np.ndarray           #: fractional
    n_dangling: int
    n_isolated: int              #: atoms without a bond inside the cluster
    graph: BondGraph


def find_center(crystal: Crystal, text: str) -> np.ndarray:
    """``Si1`` (first Si of the file) or ``x,y,z`` (fractional) as fractional coordinates."""
    if "," in text:
        try:
            point = np.array([float(x) for x in text.split(",")])
        except ValueError:
            point = np.empty(0)
        if len(point) == 3 and np.all(np.isfinite(point)):
            return point
    else:
        el = text.rstrip("0123456789")
        number = text[len(el):]
        sites = [i for i, e in enumerate(crystal.elements) if e == el]
        if number and 1 <= int(number) <= len(sites):
            return crystal.fractional[sites[int(number) - 1]]
        if number and el:
            raise ConfigError(f"--center {text}: {crystal.source} has {len(sites)} {el} atoms")
    raise ConfigError(f"--center {text!r}: expected a site such as Si1, or three fractional "
                      f"coordinates such as 0,0,0.5")


def cut_cluster(crystal: Crystal, center, radius: float | None = None,
                shells: int | None = None, tolerance: float = 1.20,
                name: str = "cluster") -> Cut:
    """Atoms within ``radius`` of ``center``, or its first ``shells`` shells of neighbors."""
    graph = BondGraph(crystal, tolerance)
    center = np.asarray(center, dtype=float)
    if radius is not None:
        # an atom exactly at the radius is in, whatever its last digit
        s, cells, _, _ = crystal.images_within(center, radius + 1e-6)
        chosen = {(int(i), tuple(int(x) for x in c)) for i, c in zip(s, cells, strict=True)}
        if not chosen:
            raise ConfigError(f"there is no atom within {radius:g} A of the center")
    else:
        s, cells, _, d = crystal.images_within(center, ON_SITE)
        if len(s) == 0:
            raise ConfigError("--shells counts from an atom, and there is none at the center; "
                              "use --radius for a cluster around another point")
        k = int(np.argmin(d))
        front = {(int(s[k]), tuple(int(x) for x in cells[k]))}
        center = crystal.fractional[s[k]] + cells[k]
        chosen = set(front)
        for _ in range(shells):
            front = {n for a in front for n in graph.around(a)} - chosen
            chosen |= front

    def place(atoms):
        site = [a[0] for a in atoms]
        cell = np.array([a[1] for a in atoms], dtype=float).reshape(-1, 3)
        # rounding removes 1e-16 noise, adding 0.0 the sign of a negative zero
        pos = np.round((crystal.fractional[site] + cell - center) @ crystal.lattice, 10) + 0.0
        order = sorted(range(len(atoms)), key=lambda i: (
            round(float(np.linalg.norm(pos[i])), 4),
            elem.atomic_number(crystal.elements[site[i]]), *pos[i]))
        return ([atoms[i] for i in order],
                [Atom.from_element(crystal.elements[site[i]], pos[i] * ANG_TO_BOHR)
                 for i in order])

    bonded = {a: graph.around(a) for a in chosen}
    missing = {n for row in bonded.values() for n in row} - chosen
    atoms, inside = place(list(chosen))
    outside = place(list(missing))[1]
    return Cut(Molecule(inside, name=name), Molecule(inside + outside, name=f"{name} reference"),
               atoms, center, sum(n not in chosen for row in bonded.values() for n in row),
               sum(not any(n in chosen for n in row) for row in bonded.values()), graph)


def formula(molecule: Molecule) -> str:
    counts = Counter(molecule.symbols)
    return " ".join(f"{el}{counts[el]}" for el in sorted(counts, key=elem.atomic_number))


def embedding_input(crystal: Crystal, cut: Cut, cluster_file: str) -> dict:
    """The input of ``pyxany embed`` for the cluster.

    The sites are shifted so that the cluster center is fractional (0, 0, 0):
    ``embed`` centers its block there, so the block surrounds the cluster evenly.
    """
    shifted = np.round((crystal.fractional - cut.center) % 1.0, 10) % 1.0
    extent = np.linalg.solve(crystal.lattice.T, cut.cluster.positions.T / ANG_TO_BOHR).T
    # at least one whole cell between the cluster and the surface of the block
    cells = max(crystal.cells, int(np.ceil(np.abs(extent).max() + 0.5)))
    return {
        "lattice": [[float(x) for x in v] for v in crystal.lattice],
        "sites": [[label, *map(float, f), float(q)] for label, f, q in
                  zip(crystal.labels, shifted, crystal.charges, strict=True)],
        "origin": [0.0, 0.0, 0.0],
        "cells": cells,
        "cluster": cluster_file,
    }
