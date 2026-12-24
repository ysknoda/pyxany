"""pyxany -- DV-Xalpha all-electron molecular orbital calculations."""

__version__ = "0.2.0a6"

from typing import TYPE_CHECKING

from .config import Config
from .molecule import Atom, Molecule

if TYPE_CHECKING:
    from .api import optimize, run, scan

__all__ = ["Atom", "Config", "Molecule", "__version__", "optimize", "run", "scan"]


def __getattr__(name: str):
    # loaded on first use: pyxany.api pulls in scipy and numba (1.5 s), which
    # 'pyxany --version' and 'import pyxany' should not wait for
    if name in ("optimize", "run", "scan"):
        from . import api

        return getattr(api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
