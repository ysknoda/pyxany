"""Append-only record of a geometry optimization, ``<prefix>_opt.jsonl`` (ADR 0018).

One JSON object per line. Every invocation adds a ``start`` line (what is being
optimized, from which recorded step) and then one ``evaluation`` line per
energy/gradient evaluation, on disk before the optimizer sees the values: an
interruption loses at most the evaluation in progress. Lengths are Bohr,
energies Hartree; floats are written in full, so a restart begins at exactly
the recorded geometry.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import ConfigError
from ..io.results import json_safe
from ..parallel import bcast_object, is_root

FORMAT_VERSION = 1
#: Bohr; a structure re-read from the same file agrees far better than this
_SAME_POSITION = 1e-4


@dataclass
class Ledger:
    """What a ledger file holds, up to its last complete line."""

    start: dict                              #: the first ``start`` line
    #: evaluations of each invocation, in order
    sessions: list[list[dict]] = field(default_factory=list)

    @property
    def evaluations(self) -> list[dict]:
        return [e for s in self.sessions for e in s]

    def restart_point(self, f_max: float) -> dict | None:
        """The evaluation to continue from, or None if no SCF ever converged.

        The rule by which ``optimize_geometry`` picks the geometry it reports:
        the one that met the force criterion, else the lowest energy. Only the
        last invocation with a converged SCF is searched. It began at the best
        point of those before it, and they may have used another grid or alpha,
        whose energies cannot be compared with its own.
        """
        for session in reversed(self.sessions):
            good = [e for e in session if e["scf_converged"]]
            if good:
                done = [e for e in good if e["max_force"] < f_max]
                return done[-1] if done else min(good, key=lambda e: e["energy_hartree"])
        return None


def start_record(molecule, frozen, started_from: int | None) -> dict:
    from .. import __version__

    return {
        "type": "start", "format": FORMAT_VERSION, "version": __version__,
        "symbols": list(molecule.symbols),
        "nuclear_charges": [float(z) for z in molecule.charges],
        "charge": molecule.charge, "multiplicity": molecule.multiplicity,
        "frozen": [int(i) for i in np.flatnonzero(frozen)],
        "input_positions_bohr": molecule.positions.tolist(),
        "started_from": started_from,
    }


def evaluation_record(step: int, positions, energy: float, forces, max_force: float,
                      scf_converged: bool) -> dict:
    return {
        "type": "evaluation", "step": step, "energy_hartree": float(energy),
        "max_force": float(max_force), "scf_converged": bool(scf_converged),
        "positions_bohr": np.asarray(positions).tolist(),
        "forces_hartree_per_bohr": np.asarray(forces).tolist(),
    }


def append(path, record: dict, *, fresh: bool = False) -> None:
    """Add one line and force it to disk (rank 0 only)."""
    if not is_root():
        return
    with open(path, "w" if fresh else "a") as fh:
        fh.write(json.dumps(json_safe(record), allow_nan=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def load(path) -> Ledger | None:
    """Read a ledger, dropping (also from the file) a last line cut by a kill.

    None if there is no file or no complete line in it. Rank 0 reads; the
    outcome, an error included, reaches every rank.
    """
    outcome = None
    if is_root():
        try:
            outcome = _read(Path(path))
        except ConfigError as exc:
            outcome = exc
    outcome = bcast_object(outcome)
    if isinstance(outcome, ConfigError):
        raise outcome
    return outcome


def _read(path: Path) -> Ledger | None:
    if not path.is_file():
        return None
    data = path.read_bytes()
    complete = data.rfind(b"\n") + 1         # a line without its newline is incomplete
    if complete < len(data):
        os.truncate(path, complete)          # or the next line would be glued to it
    ledger = None
    for number, line in enumerate(data[:complete].splitlines(), 1):
        try:
            record = json.loads(line)
            if record["type"] == "start":
                if record["format"] != FORMAT_VERSION:
                    raise ConfigError(f"{path}: ledger format {record['format']}, "
                                      f"expected {FORMAT_VERSION}")
                ledger = ledger or Ledger(record)
                ledger.sessions.append([])
            else:
                ledger.sessions[-1].append({
                    "step": int(record["step"]),
                    "energy_hartree": _float(record["energy_hartree"]),
                    "max_force": _float(record["max_force"]),
                    "scf_converged": bool(record["scf_converged"]),
                    "positions": np.array(record["positions_bohr"], dtype=float),
                })
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            if isinstance(exc, ConfigError):
                raise
            raise ConfigError(f"{path}: line {number} is not a ledger entry; delete or "
                              f"rename the file to start afresh") from None
    return ledger


def _float(value) -> float:
    return float("nan") if value is None else float(value)   # null: not finite


def check(ledger: Ledger, path, molecule, frozen) -> None:
    """Refuse a ledger that does not belong to this input."""
    then, now = ledger.start, start_record(molecule, frozen, None)

    def refuse(what: str) -> None:
        raise ConfigError(f"{path}: {what}; refusing to restart from it. Run without "
                          f"--restart to begin a new optimization (this replaces the file)")

    if then["symbols"] != now["symbols"] or not np.allclose(
            then["nuclear_charges"], now["nuclear_charges"], rtol=0, atol=1e-8):
        refuse("written for other elements")
    if (then["charge"], then["multiplicity"]) != (now["charge"], now["multiplicity"]):
        refuse("written for another charge or multiplicity")
    if then["frozen"] != now["frozen"]:
        refuse("written with another set of frozen atoms")
    if not np.allclose(then["input_positions_bohr"], now["input_positions_bohr"],
                       rtol=0, atol=_SAME_POSITION):
        refuse("the optimization it records began from another structure than the input's")
