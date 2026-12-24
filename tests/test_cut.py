"""Cutting a cluster from a crystal (ADR 0020)."""

from __future__ import annotations

import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml

from pyxany.cli import EXIT_INPUT, EXIT_OK, main
from pyxany.config import ConfigError
from pyxany.constants import BOHR_TO_ANG
from pyxany.embedding import read_charges
from pyxany.io.poscar import read_poscar
from pyxany.io.xyz import read_xyz

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
A_SI = 4 * 1.35792783                       # lattice constant of examples/si5h12.xyz

FCC = [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0)]
ZB = [(x + .25, y + .25, z + .25) for x, y, z in FCC]


def poscar(lattice, species, coords, scale="1.0", mode="Direct", names=True):
    rows = [" ".join(f"{x:.10f}" for x in v) for v in lattice]
    out = ["test", scale, *rows]
    if names:
        out.append(" ".join(el for el, _ in species))
    out += [" ".join(str(n) for _, n in species), mode]
    return "\n".join(out + [" ".join(f"{x:.10f}" for x in c) for c in coords]) + "\n"


def diamond(a=A_SI):
    return poscar(a * np.eye(3), [("Si", 8)], FCC + ZB)


@pytest.fixture
def here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def cut(*args):
    return main(["cut", *args])


def xyz(path):
    mol = read_xyz(path)
    return mol, mol.positions * BOHR_TO_ANG


def printed_dangling(text):
    return int(re.search(r"dangling bonds:\s+(\d+)", text).group(1))


# -- the crystal files ---------------------------------------------------------
def test_poscar_variants_describe_the_same_crystal(here):
    lattice = np.array([[0, 2.0, 2.1], [2.0, 0.1, 2.0], [2.2, 2.0, 0]])
    frac = np.array([[0, 0, 0], [.25, .3, .25]])
    species = [("Ga", 1), ("As", 1)]
    volume = abs(np.linalg.det(lattice))
    texts = {
        "direct": poscar(lattice, species, frac),
        "cartesian": poscar(lattice, species, frac @ lattice, mode="Cartesian"),
        "scaled": poscar(lattice / 2.0, species, frac @ lattice / 2.0, "2.0", "kartesian"),
        "volume": poscar(lattice / 3.0, species, frac, f"{-volume:.10f}"),
        "three": poscar(lattice / [1, 2, 4], species, frac, "1 2 4"),
        "selective": poscar(lattice, species, frac).replace(
            "Direct\n", "Selective dynamics\nDirect\n").replace("0.2500000000\n",
                                                                "0.2500000000 T F T\n"),
        "potcar names": poscar(lattice, [("Ga_d", 1), ("As/1a2b", 1)], frac),
        "velocities": poscar(lattice, species, frac) + "\n0 0 0\n0 0 0\n",
    }
    for name, text in texts.items():
        Path("P").write_text(text)
        c = read_poscar("P")
        assert c.elements == ["Ga", "As"], name
        assert np.allclose(c.lattice, lattice, atol=1e-8), name
        assert np.allclose(c.fractional, frac, atol=1e-8), name
        assert c.charges is None


def test_negative_scale_is_the_volume(here):
    Path("P").write_text(diamond().replace("\n1.0\n", "\n-160.0\n", 1))
    assert abs(np.linalg.det(read_poscar("P").lattice)) == pytest.approx(160.0)


@pytest.mark.parametrize("change, match", [
    (lambda t: poscar(np.eye(3) * 5, [("Si", 8)], FCC + ZB, names=False), "element line"),
    (lambda t: t.replace("Si", "Xx"), "Xx"),
    (lambda t: "\n".join(t.splitlines()[:12]), "8 atoms"),
    (lambda t: t.replace("\n1.0\n", "\n0.0\n", 1), "scaling"),
    (lambda t: t.replace("Si\n8", "Si O\n8"), "counts"),
    (lambda t: t.replace(f"{A_SI:.10f}", "0.0"), "volume"),
    (lambda t: t.replace("0.2500000000 0.2500000000 0.2500000000", "0.25 x 0.25"), "POSCAR:17|P:"),
    (lambda t: "", "ends early"),
])
def test_bad_poscars_are_input_errors(here, change, match):
    Path("P").write_text(change(diamond()))
    with pytest.raises(ConfigError, match=match):
        read_poscar("P")


def test_overlapping_atoms_are_refused(here, capsys):
    """Cartesian coordinates labelled Direct, or partial occupancies."""
    Path("P").write_text(poscar(4.2 * np.eye(3), [("Mg", 1), ("Zn", 1)], [(0, 0, 0), (0, 0, .01)]))
    assert cut("P", "--center", "Mg1", "--radius", "3") == EXIT_INPUT
    assert "apart" in capsys.readouterr().err


# -- silicon ---------------------------------------------------------------------
@pytest.mark.parametrize("rule, atoms, dangling", [
    (["--shells", "1"], 5, 12), (["--shells", "2"], 17, 36), (["--shells", "3"], 41, 60),
    # the distance series of the A4 study: Si29H36, Si47H60, Si87H76
    (["--radius", "4.6"], 29, 36), (["--radius", "6.0"], 47, 60), (["--radius", "7.1"], 87, 76),
])
def test_silicon_series(here, capsys, rule, atoms, dangling):
    Path("POSCAR").write_text(diamond())
    assert cut("POSCAR", "--center", "Si1", *rule, "-o", "si.xyz") == EXIT_OK
    out = capsys.readouterr().out
    mol, pos = xyz("si.xyz")
    assert len(mol) == atoms and f"Si{atoms}" in out
    assert np.array_equal(pos[0], [0, 0, 0])
    d = np.linalg.norm(pos, axis=1)
    assert np.all(np.diff(d) > -1e-6)                          # nearest first
    assert np.allclose(d[1:5], A_SI * np.sqrt(3) / 4, atol=1e-7)
    assert printed_dangling(out) == dangling
    assert not Path("si_crystal.yaml").exists()                # no charges given

    assert main(["passivate", "si.xyz", "--reference", "si_reference.xyz", "-o", "h.xyz",
                 "--emit-yaml", "h.yaml"]) == EXIT_OK
    assert Counter(line.split()[0] for line in Path("h.xyz").read_text().splitlines()[2:]) == {
        "Si": atoms, "HSi": dangling}


def test_silicon_bonds_match_the_shipped_cluster(here):
    Path("POSCAR").write_text(diamond())
    assert cut("POSCAR", "--center", "Si1", "--shells", "1", "-o", "si.xyz") == EXIT_OK
    text = (EXAMPLES / "si5h12.xyz").read_text().splitlines()[2:7]
    want = sorted(tuple(round(float(x), 6) for x in ln.split()[1:]) for ln in text)
    assert sorted(map(tuple, np.round(xyz("si.xyz")[1], 6).tolist())) == want


def test_a_primitive_cell_gives_the_same_cluster(here):
    """The cell is a description of the crystal, not of the cluster."""
    Path("conv").write_text(diamond())
    Path("prim").write_text(poscar(A_SI / 2 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
                                   [("Si", 2)], [(0, 0, 0), (-.75, .25, 1.25)]))
    found = []
    for name in ("conv", "prim"):
        assert cut(name, "--center", "Si1", "--radius", "6", "-o", f"{name}.xyz") == EXIT_OK
        found.append(sorted(map(tuple, (np.round(xyz(f"{name}.xyz")[1], 5) + 0.0).tolist())))
    assert found[0] == found[1] and len(found[0]) == 47


# -- magnesium oxide ----------------------------------------------------------------
def test_magnesium_oxide_reproduces_the_shipped_example(here, capsys):
    for n in ("mgo_crystal.yaml", "mg19o6.xyz"):
        shutil.copy(EXAMPLES / n, here / n)
    assert cut("mgo_crystal.yaml", "--center", "0,0,0", "--shells", "2", "-o", "new.xyz") == EXIT_OK
    out = capsys.readouterr().out
    assert "Mg19O6" in out or "O6 Mg19" in out

    def rows(path):
        mol, pos = xyz(path)
        return sorted((a.symbol, *p) for a, p in zip(mol, (np.round(pos, 5) + 0.0).tolist(),
                                                     strict=True))
    assert rows("new.xyz") == rows("mg19o6.xyz")

    assert main(["embed", "mgo_crystal.yaml", "-o", "old_q.xyz"]) == EXIT_OK
    assert main(["embed", "new_crystal.yaml", "-o", "new_q.xyz"]) == EXIT_OK
    old, new = (np.column_stack(read_charges(p)) for p in ("old_q.xyz", "new_q.xyz"))
    order = [np.lexsort(np.round(q, 6).T) for q in (old, new)]
    assert np.allclose(old[order[0]], new[order[1]], atol=1e-7)
    assert "molecule.charge = +26" in capsys.readouterr().out


@pytest.mark.parametrize("center, counts, formal", [
    ("Mg1", {"O": 6, "Mg": 13}, 14),
    ("O1", {"O": 13, "Mg": 6}, -14),
    ("O4", {"O": 13, "Mg": 6}, -14),
])
def test_chain_from_any_site(here, capsys, center, counts, formal):
    """cut -> passivate and cut -> embed work wherever the center is in the cell."""
    d = yaml.safe_load((EXAMPLES / "mgo_crystal.yaml").read_text())
    coords = [s[1:4] for s in d["sites"]]
    Path("POSCAR").write_text(poscar(d["lattice"], [("Mg", 4), ("O", 4)], coords))
    assert cut("POSCAR", "--center", center, "--radius", "3.2", "-o", "c.xyz",
               "--charge", "Mg=+2,O=-2") == EXIT_OK
    n = printed_dangling(capsys.readouterr().out)
    mol, _ = xyz("c.xyz")
    assert Counter(mol.symbols) == counts
    spec = yaml.safe_load(Path("c_crystal.yaml").read_text())
    assert spec["origin"] == [0.0, 0.0, 0.0] and spec["cluster"] == "c.xyz"
    assert main(["embed", "c_crystal.yaml", "-o", "q.xyz"]) == EXIT_OK
    assert f"molecule.charge = {formal:+d}" in capsys.readouterr().out
    # the block is centered on the cluster, so its extent is symmetric
    pos, _ = read_charges("q.xyz")
    assert np.allclose(pos.max(axis=0), -pos.min(axis=0), atol=1e-6)
    assert main(["passivate", "c.xyz", "--reference", "c_reference.xyz", "-o", "h.xyz"]) == EXIT_OK
    labels = [ln.split()[0] for ln in Path("h.xyz").read_text().splitlines()[2:]]
    assert sum(s.startswith("H") for s in labels) == n
    assert "alpha = 1/3" in (text := capsys.readouterr().out) or "0.333333" in text


@pytest.mark.parametrize("shells", ["1", "2"])
def test_terminators_use_the_coordination_of_the_reference(here, capsys, shells):
    """In CdSe4 and MgO6 no surface atom shows its bulk coordination."""
    Path("P").write_text(poscar(4.21 * np.eye(3), [("Mg", 4), ("O", 4)],
                                FCC + [(.5, 0, 0), (0, .5, 0), (0, 0, .5), (.5, .5, .5)]))
    assert cut("P", "--center", "Mg1", "--shells", shells, "-o", "c.xyz") == EXIT_OK
    n = printed_dangling(capsys.readouterr().out)
    assert n == {"1": 30, "2": 12 * 4 + 6 * 5}[shells]
    assert main(["passivate", "c.xyz", "--reference", "c_reference.xyz", "-o", "h.xyz"]) == EXIT_OK
    out = capsys.readouterr().out
    assert f"added {n} terminators" in out and "closer than" not in out
    assert "coordination=6" in out


# -- what counts as a bond --------------------------------------------------------------
def test_cations_of_a_compound_are_not_bonded_to_each_other(here, capsys):
    """Mg-Mg in MgO, 2.977 A, is within 1.20 x 2 x 1.41 A = 3.384 A."""
    assert main(["passivate", str(EXAMPLES / "mg19o6.xyz"), "-o", "h.xyz"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "coordination=6" in out and "added 78 terminators" in out


def _neighbors(atoms):
    from pyxany.molecule import Atom, Molecule
    from pyxany.passivation import neighbor_lists

    return neighbor_lists(Molecule([Atom.from_element(s, np.array(p) / BOHR_TO_ANG)
                                    for s, p in atoms]))


def test_metal_metal_bonds_that_are_bonds_stay():
    # a metal alone
    assert _neighbors([("Al", (0, 0, 0)), ("Al", (0, 0, 2.86))])[0] == [1]
    # the metal pair of a GaSe layer: as long as its Ga-Se bond, not sqrt(2) times it
    layer = [("Ga", (0, 0, 0)), ("Ga", (0, 0, 2.44)), ("Se", (2.2, 0, -1.0)),
             ("Se", (2.2, 0, 3.44))]
    assert _neighbors(layer)[0] == [1, 2]
    # C-C next to shorter C-H bonds
    assert 1 in _neighbors([("C", (0, 0, 0)), ("C", (0, 0, 1.53)), ("H", (1.0, 0, -.4))])[0]


# -- errors and safety -------------------------------------------------------------------
def test_errors(here, capsys):
    Path("P").write_text(diamond())
    shutil.copy(EXAMPLES / "mgo_crystal.yaml", "mgo_crystal.yaml")

    def fails(*args, match):
        assert cut(*args) == EXIT_INPUT
        assert re.search(match, capsys.readouterr().err), match

    fails("P", "--center", "Si9", "--shells", "1", match="Si9")
    fails("P", "--center", "Ge1", "--shells", "1", match="Ge")
    fails("P", "--center", "0,0", "--shells", "1", match="center")
    fails("P", "--center", "0.125,0.125,0.125", "--shells", "1", match="--radius")
    fails("P", "--center", "Si1", "--radius", "-1", match="radius")
    fails("P", "--center", "Si1", "--shells", "-1", match="shells")
    fails("P", "--center", "0.5,0.5,0.5", "--radius", "0.5", match="no atom")
    fails("P", "--center", "Si1", "--shells", "1", "--charge", "Si=1", match="neutral")
    fails("P", "--center", "Si1", "--shells", "1", "--charge", "Ge=0", match="Ge|Si")
    fails("P", "--center", "Si1", "--shells", "1", "--charge", "Si:0", match="--charge")
    fails("x.cif", "--center", "Si1", "--shells", "1", match="POSCAR")
    fails("none", "--center", "Si1", "--shells", "1", match="none")
    for args in ([], ["--shells", "1", "--radius", "2"]):
        with pytest.raises(SystemExit):
            cut("P", "--center", "Si1", *args)


def test_the_input_is_never_overwritten(here, capsys):
    """-o mgo.xyz would write mgo_crystal.yaml, which may be the input itself."""
    shutil.copy(EXAMPLES / "mgo_crystal.yaml", "mgo_crystal.yaml")
    before = Path("mgo_crystal.yaml").read_bytes()
    assert cut("mgo_crystal.yaml", "--center", "Mg1", "--shells", "1",
               "-o", "mgo.xyz") == EXIT_INPUT
    assert "overwrite" in capsys.readouterr().err
    assert Path("mgo_crystal.yaml").read_bytes() == before
    assert not Path("mgo.xyz").exists()


def test_bond_center_and_large_cluster(here, capsys):
    """--radius takes any point; the Evjen block grows with the cluster."""
    Path("P").write_text(diamond())
    assert cut("P", "--center", "0.125,0.125,0.125", "--radius", "1.3", "-o", "b.xyz") == EXIT_OK
    assert len(read_xyz("b.xyz")) == 2
    small = poscar(4.21 / 2 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
                   [("Mg", 1), ("O", 1)], [(0, 0, 0), (.5, .5, .5)])
    Path("Q").write_text(small)
    assert cut("Q", "--center", "Mg1", "--radius", "9.5", "-o", "big.xyz",
               "--charge", "Mg=2,O=-2") == EXIT_OK
    assert yaml.safe_load(Path("big_crystal.yaml").read_text())["cells"] > 3
    assert main(["embed", "big_crystal.yaml", "-o", "q.xyz"]) == EXIT_OK


def test_a_polar_cell_is_announced(here, capsys):
    """embed refuses the block of a wurtzite cell; cut says so beforehand."""
    a, c, u = 3.25, 5.207, 0.382
    lattice = [[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, c]]
    sites = [(1 / 3, 2 / 3, 0), (2 / 3, 1 / 3, .5), (1 / 3, 2 / 3, u), (2 / 3, 1 / 3, .5 + u)]
    Path("P").write_text(poscar(lattice, [("Zn", 2), ("O", 2)], sites))
    assert cut("P", "--center", "Zn1", "--shells", "2", "-o", "z.xyz",
               "--charge", "Zn=2,O=-2") == EXIT_OK
    assert "polar" in capsys.readouterr().out
    assert Counter(read_xyz("z.xyz").symbols) == {"Zn": 13, "O": 4}


def test_several_coordinations_of_one_element_are_announced(here, capsys):
    """passivate has one coordination number, hence one charge, per element."""
    # a square net of Cu with O on half the bridges: Cu with 2 and with 4 neighbors
    Path("P").write_text(poscar(np.diag([3.8, 3.8, 9.0]), [("Cu", 2), ("O", 3)],
                                [(0, 0, 0), (.5, .5, .5), (.5, 0, 0), (0, .5, 0), (0, .5, .5)]))
    assert cut("P", "--center", "Cu1", "--shells", "1", "-o", "c.xyz") == EXIT_OK
    assert re.search(r"Cu.*2, 4", capsys.readouterr().out)
