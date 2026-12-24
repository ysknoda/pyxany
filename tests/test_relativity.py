"""Run-time notes about the missing relativistic effects (roadmap item R0)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import make_config, make_molecule
from pyxany.cli import EXIT_OK, main
from pyxany.constants import FINE_STRUCTURE, HARTREE_TO_EV
from pyxany.io.report import _transition_state_lines
from pyxany.molecule import Atom, Molecule
from pyxany.relativity import heavy_elements, one_s_correction

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
WATER = [("O", 0, 0, 0.1173), ("H", 0, 0.7572, -0.4692), ("H", 0, -0.7572, -0.4692)]


@pytest.mark.parametrize("Z", [1, 8, 14])
def test_one_s_correction_is_the_leading_term_of_the_dirac_energy(Z):
    """Against the exact one-electron Dirac 1s energy; the next term is (Za)^4/8."""
    za = Z * FINE_STRUCTURE
    # c^2 (sqrt(1 - za^2) - 1), written without the cancellation
    dirac = -(Z**2) / (1.0 + (1.0 - za**2) ** 0.5)
    schroedinger = -(Z**2) / 2.0
    exact = schroedinger - dirac
    assert one_s_correction(Z, schroedinger) == pytest.approx(exact, rel=za**2)


def test_one_s_correction_numbers_of_the_roadmap():
    """ADR 0012, R0: ~5 eV for Si 1s, ~130 eV for Ga 1s (1839 and 10367 eV levels)."""
    assert one_s_correction(14, -1839.0) == pytest.approx(4.8, abs=0.1)
    assert one_s_correction(31, -10367.0) == pytest.approx(132.6, abs=0.5)


def test_heavy_elements_start_after_krypton_and_are_ordered_by_z():
    mol = make_molecule("m", [("Pb", 0, 0, 0), ("Kr", 0, 0, 5), ("Cd", 0, 0, 10),
                              ("Rb", 0, 0, 15), ("Cd", 0, 0, 20)])
    assert heavy_elements(mol) == [("Rb", 37), ("Cd", 48), ("Pb", 82)]
    assert heavy_elements(Molecule([Atom.pseudo_hydrogen("HCd", 1.5, [0, 0, 0])])) == []


def test_a_command_warns_once_and_only_for_a_heavy_element(capsys):
    assert main(["validate", str(EXAMPLES / "cdse4h.yaml")]) == EXIT_OK
    out = capsys.readouterr().out
    assert out.count("pyxany is non-relativistic") == 1
    assert "Cd (Z = 48)" in out and "Se" not in out.split("contains")[1].splitlines()[0]
    assert main(["validate", str(EXAMPLES / "h2o.yaml")]) == EXIT_OK
    assert "non-relativistic" not in capsys.readouterr().out
    # -q stays quiet, so that -q --json is still valid JSON
    assert main(["validate", str(EXAMPLES / "cdse4h.yaml"), "-q"]) == EXIT_OK
    assert "pyxany is non-relativistic" not in capsys.readouterr().out


def _report(ts, **state):
    last = {"source": 0, "eps_source": -19.0, "spin": "alpha", "electrons": 0.5,
            "mode": "remove", **state}
    result = SimpleNamespace(transition_state=last, molecule=make_molecule("w", WATER))
    return "\n".join(_transition_state_lines(result, make_config(transition_state=ts)))


def test_core_hole_report_states_the_missing_shift():
    text = _report({"remove": {"atom": 1, "shell": "1s"}})
    shift = (8 * FINE_STRUCTURE) ** 2 / 4 * 19.0 * HARTREE_TO_EV
    assert "[note] non-relativistic" in text
    assert "for O 1s" in text and f"about {shift:.2g} eV" in text
    # the note without the 1s estimate for another shell
    text = _report({"remove": {"atom": 1, "shell": "2s"}})
    assert "[note] non-relativistic" in text and "estimate" not in text
    # a core excitation carries it too
    text = _report({"excite": {"from": {"atom": 1, "shell": "1s"}, "to": "lumo"}},
                   mode="excite", dest=5, eps_dest=0.1)
    assert "for O 1s" in text


def test_valence_transition_state_report_has_no_core_note():
    assert "non-relativistic" not in _report({"remove": "homo"})
