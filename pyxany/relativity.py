"""What the non-relativistic Hamiltonian leaves out (roadmap item R0).

The code solves the non-relativistic Kohn-Sham equations. These helpers say
when that matters and, for a 1s level, by roughly how much; nothing here
corrects a result.
"""

from __future__ import annotations

from .constants import FINE_STRUCTURE

#: Valence properties of elements beyond Kr are flagged. This is the usual rule
#: of thumb (Pyykko, Chem. Rev. 88, 563 (1988)), not a threshold measured for
#: this code (ADR 0012, R0).
HEAVY_Z = 36


def heavy_elements(molecule) -> list[tuple[str, int]]:
    """``(symbol, Z)`` of the elements with Z > HEAVY_Z, in order of Z."""
    found = {(a.element, int(round(a.Z))) for a in molecule
             if not a.is_pseudo and a.Z > HEAVY_Z}
    return sorted(found, key=lambda t: t[1])


def heavy_element_warning(molecule) -> list[str]:
    """Lines to print once per run, empty when no element is heavy."""
    heavy = heavy_elements(molecule)
    if not heavy:
        return []
    names = ", ".join(f"{s} (Z = {z})" for s, z in heavy)
    return [
        f"  [warning] pyxany is non-relativistic, and this system contains {names}.",
        "            Scalar-relativistic and spin-orbit effects are missing from the",
        "            valence levels and the gap as well, not only from the core.",
    ]


def one_s_correction(Z: float, energy: float) -> float:
    """Missing relativistic binding of a 1s level, hydrogen-like estimate.

    The Dirac 1s energy of a one-electron atom is
    ``-Z^2/2 [1 + (Z a)^2/4 + O((Z a)^4)]`` with ``a`` the fine-structure
    constant, so the leading correction is ``(Z a)^2/4 * |E|``. Screening is
    ignored. The result is positive and in the units of ``energy``.
    """
    return (Z * FINE_STRUCTURE) ** 2 / 4.0 * abs(energy)
