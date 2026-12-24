"""VASP POSCAR/CONTCAR files (reading only; VASP 5 format with the element line)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..config import ConfigError
from ..crystal import Crystal


def read_poscar(path) -> Crystal:
    """Lattice, elements and fractional coordinates of a POSCAR.

    Line 2 is a common scaling factor, a target cell volume if negative, or
    three factors for x, y, z. It applies to the lattice vectors and to
    Cartesian coordinates. Selective-dynamics flags and everything after the
    coordinates (velocities) are ignored.
    """
    path = Path(path)
    try:
        lines = path.read_text().splitlines()
    except UnicodeDecodeError:
        raise ConfigError(f"{path}: not a text file") from None

    def line(k: int) -> list[str]:
        if k >= len(lines):
            raise ConfigError(f"{path}: the file ends early (expected a line {k + 1})")
        return lines[k].split()

    def numbers(k: int, count: int) -> np.ndarray:
        try:
            values = np.array([float(x) for x in line(k)[:count]])
        except ValueError:
            values = np.empty(0)
        if len(values) != count or not np.all(np.isfinite(values)):
            raise ConfigError(f"{path}:{k + 1}: expected {count} numbers, got {lines[k]!r}")
        return values

    scale = numbers(1, 3 if len(line(1)) >= 3 else 1)
    if np.any(scale == 0) or (len(scale) == 3 and np.any(scale < 0)):
        raise ConfigError(f"{path}:2: invalid scaling factor {lines[1]!r}")
    lattice = np.array([numbers(k, 3) for k in (2, 3, 4)])
    if len(scale) == 1 and scale[0] < 0:
        scale = np.cbrt(-scale / max(abs(np.linalg.det(lattice)), 1e-300))
    lattice = lattice * scale

    names = line(5)
    if not names or all(re.fullmatch(r"\d+", n) for n in names):
        raise ConfigError(f"{path}:6: no element line (VASP 4 format); insert one, e.g. 'Mg O', "
                          f"before the atom counts")
    counts = line(6)
    if len(counts) != len(names) or not all(re.fullmatch(r"\d+", n) for n in counts):
        raise ConfigError(f"{path}:7: expected {len(names)} atom counts, one per element of "
                          f"line 6, got {lines[6]!r}")
    # "Ga_d" and "As/1a2b" are POTCAR names, which VASP copies into CONTCAR
    elements = [re.split(r"[_/]", name)[0] for name, n in zip(names, counts, strict=True)
                for _ in range(int(n))]

    k = 7
    if line(k) and line(k)[0][0] in "sS":
        k += 1
    if not line(k):
        raise ConfigError(f"{path}:{k + 1}: expected 'Direct' or 'Cartesian'")
    cartesian = line(k)[0][0] in "cCkK"
    first = k + 1
    if first + len(elements) > len(lines):
        raise ConfigError(f"{path}: {len(elements)} atoms announced, but the file ends after "
                          f"{len(lines) - first} coordinate lines")
    coords = np.array([numbers(first + i, 3) for i in range(len(elements))]).reshape(-1, 3)
    crystal = Crystal(lattice, elements, coords, source=str(path))
    if cartesian:
        crystal.fractional = np.linalg.solve(lattice.T, (coords * scale).T).T
    return crystal
