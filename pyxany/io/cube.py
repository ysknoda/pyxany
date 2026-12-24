"""Gaussian cube files: a rectangular grid of values around a molecule (ADR 0019)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..constants import ANG_TO_BOHR

#: characters per value in the file
BYTES_PER_VALUE = 13


@dataclass(frozen=True)
class Box:
    """Points ``origin + spacing * (i, j, k)``, z running fastest (all Bohr)."""

    origin: np.ndarray
    spacing: float
    shape: tuple[int, int, int]

    @classmethod
    def around(cls, molecule, spacing: float, margin_angstrom: float) -> Box:
        """The nuclei plus a margin; the far side is rounded up to a whole step."""
        margin = margin_angstrom * ANG_TO_BOHR
        low, high = molecule.positions.min(axis=0), molecule.positions.max(axis=0)
        shape = np.ceil((high - low + 2.0 * margin) / spacing - 1e-9).astype(int) + 1
        return cls(low - margin, float(spacing), tuple(int(n) for n in shape))

    def __len__(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64))

    def points(self, part: slice = slice(None)) -> np.ndarray:
        """(n, 3) coordinates of the points in ``part``, a range of the flat index."""
        index = np.arange(*part.indices(len(self)))
        return self.origin + self.spacing * np.column_stack(np.unravel_index(index, self.shape))

    def summary(self) -> str:
        return (f"{' x '.join(map(str, self.shape))} points, {self.spacing:g} Bohr apart, "
                f"about {len(self) * BYTES_PER_VALUE / 1e6:.0f} MB per file")


def write_cube(path, molecule, box: Box, values: np.ndarray, title: str) -> None:
    """Write one volumetric quantity, given in the order of :meth:`Box.points`."""
    from .. import __version__

    def row(first, *rest) -> str:
        return f"{first:5d}" + "".join(f"{x:12.6f}" for x in rest)

    lines = [f"{molecule.name}: {title}", f"pyxany {__version__}; lengths in Bohr",
             row(len(molecule), *box.origin)]
    lines += [row(n, *(box.spacing * np.eye(3)[i])) for i, n in enumerate(box.shape)]
    # viewers want an integer element; a terminator's fractional charge goes in
    # the second column, which is meant for the nuclear charge
    lines += [row(1 if a.is_pseudo else round(float(a.Z)), float(a.Z), *a.pos)
              for a in molecule]
    n_z = box.shape[2]
    template = "".join("%13.5E" * min(6, n_z - k) + "\n" for k in range(0, n_z, 6))
    # a three-digit exponent would fill the column and touch its neighbor
    values = np.where(np.abs(values) < 1e-99, 0.0, values)
    with Path(path).open("w") as fh:
        fh.write("\n".join(lines) + "\n")
        for run in values.reshape(-1, n_z):
            fh.write(template % tuple(run))
