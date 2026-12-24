"""Cube files and the electrostatic potential (ADR 0019)."""

from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import erf

import pyxany
from conftest import make_config, make_molecule
from pyxany.basis.evaluate import chi_matrix
from pyxany.cli import EXIT_INPUT, EXIT_OK, main
from pyxany.config import Config, ConfigError
from pyxany.constants import ANG_TO_BOHR
from pyxany.grid import build_molecular_grid
from pyxany.io.cube import Box, write_cube
from pyxany.properties import volumetric

DEBYE = 2.541746473  # Debye per e*Bohr

H2O = "3\nh2o\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n"
CH3 = ("4\nch3\nC 0 0 0\nH 1.079 0 0\nH -0.5395 0.9345 0\nH -0.5395 -0.9345 0\n")
H2 = "2\nh2\nH 0 0 0\nH 0 0 0.741\n"
BASE = {
    "basis": {"set": "sz"},
    "grid": {"n_r": 25, "n_a": 10, "poisson_l_max": 4},
    "scf": {"max_iter": 60},
    "forces": {"enabled": False},
    "output": {"figure": False, "timing": False},
}


def read_cube(path):
    """(box origin, spacing, atoms (n, 5), values[x, y, z]) of a cube file."""
    lines = Path(path).read_text().splitlines()
    n_atoms, *origin = lines[2].split()
    axes = [lines[3 + i].split() for i in range(3)]
    shape = [int(a[0]) for a in axes]
    step = np.array([[float(x) for x in a[1:]] for a in axes])
    assert np.count_nonzero(step - np.diag(np.diag(step))) == 0
    atoms = np.array([[float(x) for x in ln.split()] for ln in lines[6:6 + int(n_atoms)]])
    body = lines[6 + int(n_atoms):]
    assert all(len(ln) <= 78 and len(ln) % 13 == 0 for ln in body)
    values = np.array([float(x) for ln in body for x in ln.split()]).reshape(shape)
    # every z run starts on its own line, six values per line
    assert len(body) == shape[0] * shape[1] * -(-shape[2] // 6)
    return np.array(origin, float), np.diag(step), atoms, values


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def make(xyz, cube, mult=1, **sections):
        name = xyz.split("\n")[1]
        (tmp_path / f"{name}.xyz").write_text(xyz)
        raw = copy.deepcopy(BASE)
        raw["molecule"] = {"name": name, "structure": f"{name}.xyz", "mult": mult}
        for key, values in sections.items():
            raw.setdefault(key, {}).update(values)
        raw["output"]["cube"] = cube
        (tmp_path / "in.yaml").write_text(json.dumps(raw))          # JSON is YAML
        return raw
    return make


# -- the file ----------------------------------------------------------------
def test_file_layout(tmp_path):
    mol = make_molecule("m", [("O", 0, 0, 0), ("H", 0, 0.5, 1.0)])
    box = Box(np.array([-1.0, -2.0, -3.0]), 0.5, (2, 3, 7))
    values = np.arange(42.0) - 20.0
    values[5] = -1e-120                                   # would fill the column: no separator
    write_cube(tmp_path / "a.cube", mol, box, values, "title")
    origin, step, atoms, back = read_cube(tmp_path / "a.cube")
    values[5] = 0.0
    assert np.allclose(origin, box.origin) and np.allclose(step, 0.5)
    assert np.array_equal(back.ravel(), values)           # x slowest, z fastest
    assert np.array_equal(atoms[:, 0], [8, 1]) and np.array_equal(atoms[:, 1], [8, 1])
    assert np.allclose(atoms[:, 2:], mol.positions, atol=1e-6)
    assert np.allclose(box.points()[1] - box.points()[0], [0, 0, 0.5])
    assert np.allclose(box.points(slice(7, 8))[0], [-1.0, -1.5, -3.0])


def test_box_surrounds_the_nuclei():
    mol = make_molecule("m", [("O", 0, 0, 0), ("H", 0, 0.5, 1.0)])
    box = Box.around(mol, spacing=0.3, margin_angstrom=2.0)
    top = box.origin + 0.3 * (np.array(box.shape) - 1)
    pos, m = mol.positions, 2.0 * ANG_TO_BOHR
    assert np.allclose(box.origin, pos.min(axis=0) - m)
    assert np.all(top >= pos.max(axis=0) + m - 1e-9)
    assert np.all(top < pos.max(axis=0) + m + 0.3)


def test_pseudo_hydrogen_is_an_integer_element_with_its_own_charge(tmp_path):
    from pyxany.molecule import Atom, Molecule

    atoms = [Atom.from_element("Si", np.zeros(3)),
             Atom(symbol="HX", element="H", Z=1.25, pos=np.array([0, 0, 2.8]))]
    write_cube(tmp_path / "p.cube", Molecule(atoms, name="p"),
               Box(np.zeros(3), 1.0, (1, 1, 1)), np.zeros(1), "t")
    line = (tmp_path / "p.cube").read_text().splitlines()[7]
    assert line.split()[:2] == ["1", "1.250000"]


# -- the quantities ----------------------------------------------------------
@pytest.mark.parametrize("spacing, tolerance", [(0.3, 1e-3), (0.15, 1e-4)])
def test_density_integrates_to_the_electron_count(case, spacing, tolerance):
    raw = case(H2, {"density": True, "orbitals": ["homo"], "spacing": spacing, "margin": 4.0})
    pyxany.run(raw).write("o")
    _, step, _, rho = read_cube("o/h2_density.cube")
    n = rho.sum() * step.prod()
    _, _, _, psi = read_cube("o/h2_mo_1.cube")
    norm = (psi**2).sum() * step.prod()
    print(f"spacing {spacing}: N = {n:.6f}, <psi|psi> = {norm:.6f}")
    assert n == pytest.approx(2.0, abs=2 * tolerance)
    assert norm == pytest.approx(1.0, abs=tolerance)
    assert rho.min() >= 0.0


def test_orbital_cube_reproduces_chi_c(case):
    raw = case(H2O, {"orbitals": ["homo-1", "lumo", 1], "spacing": 0.7})
    result = pyxany.run(raw)
    names = {p.name for p in result.write("o") if p.suffix == ".cube"}
    assert names == {"h2o_mo_4.cube", "h2o_mo_6.cube", "h2o_mo_1.cube"}
    box = Box.around(result.molecule, 0.7, 3.0)
    chi = chi_matrix(result.scf.basis, result.molecule.positions, box.points())
    for n in (1, 4, 6):
        _, _, _, psi = read_cube(f"o/h2o_mo_{n}.cube")
        assert np.allclose(psi.ravel(), chi @ result.scf.C[:, n - 1], atol=1e-5, rtol=1e-5)


def test_spin_and_difference_density(case):
    raw = case(CH3, {"density": True, "spin_density": True, "difference_density": True,
                     "orbitals": ["homo", "lumo_b"], "spacing": 0.35, "margin": 4.0}, mult=2)
    result = pyxany.run(raw)
    names = {p.name for p in result.write("o") if p.suffix == ".cube"}
    assert names == {"ch3_density.cube", "ch3_spin.cube", "ch3_diffdens.cube",
                     "ch3_mo_5_a.cube", "ch3_mo_4_b.cube", "ch3_mo_5_b.cube"}
    _, step, atoms, spin = read_cube("o/ch3_spin.cube")
    assert spin.sum() * step.prod() == pytest.approx(1.0, abs=0.02)
    _, _, _, diff = read_cube("o/ch3_diffdens.cube")
    assert abs(diff.sum() * step.prod()) < 0.05            # both densities hold 9 electrons
    assert np.abs(diff).max() > 1e-2                       # and they are not the same


def test_potential_of_a_nucleus_and_a_gaussian_charge():
    """V = Z/r - erf(r/s)/r at points off the DV grid."""
    mol = make_molecule("h", [("H", 0.1, -0.2, 0.3)], multiplicity=2)
    grid = build_molecular_grid(mol, 100, 14)     # error 6e-5 at 60, 6e-6 at 100
    s = 0.8
    r = np.linalg.norm(grid.points - mol.positions[0], axis=1)
    rho = np.exp(-((r / s) ** 2)) / (np.pi**1.5 * s**3)
    pts = np.random.default_rng(0).uniform(-6, 6, (500, 3))
    d = np.linalg.norm(pts - mol.positions[0], axis=1)
    field = volumetric.Electrostatics(mol, grid, rho, l_max=4)
    assert np.allclose(field(pts), (1.0 - erf(d / s)) / d, atol=1e-5)


def test_far_potential_of_water_is_that_of_its_dipole(case):
    result = pyxany.run(case(H2O, {}))
    field = volumetric.State.from_scf(result.scf, result.config).electrostatics()
    center = result.molecule.positions.mean(axis=0)
    d = np.array([[0, 0, 1.0], [0, 0.6, 0.8], [0.6, 0, -0.8]]) * 40.0
    odd = 0.5 * (field(center + d) - field(center - d))    # drops charge and quadrupole
    expected = d @ (result.dipole / DEBYE) / 40.0**3
    assert np.allclose(odd, expected, rtol=0.02, atol=1e-6)
    assert odd[0] < 0 or result.dipole[2] > 0


def test_embedding_charges_are_part_of_the_potential(case, tmp_path):
    (tmp_path / "q.xyz").write_text("0 0 6 1.0\n0 0 -6 -1.0\n")
    raw = case(H2O, {}, embedding={"charges": "q.xyz", "sigma": 0.5})
    result = pyxany.run(raw)
    state = volumetric.State.from_scf(result.scf, result.config)
    p = np.array([[0.0, 0.0, 5.0 * ANG_TO_BOHR]])
    bare = volumetric.Electrostatics(state.molecule, state.grid, state.density_on_grid(),
                                     l_max=result.config.grid.l_max)
    R = np.array([1.0, 11.0]) * ANG_TO_BOHR
    assert state.electrostatics()(p)[0] - bare(p)[0] == pytest.approx(1 / R[0] - 1 / R[1],
                                                                      abs=1e-6)


def test_blocks_do_not_change_the_values(case):
    cube = {"density": True, "esp": True, "orbitals": [2], "spacing": 0.8}
    raw = case(H2O, cube)
    pyxany.run(raw).write("a")
    pyxany.run(raw, overrides={"grid.chunk_size": 500}).write("b")
    for p in Path("a").glob("*.cube"):
        x, y = read_cube(p)[3], read_cube(Path("b") / p.name)[3]
        assert np.allclose(x, y, rtol=1e-4, atol=1e-6), p.name


# -- the command -------------------------------------------------------------
@pytest.mark.parametrize("xyz, mult", [(H2O, 1), (CH3, 2)], ids=["restricted", "unrestricted"])
def test_command_writes_what_the_run_wrote(case, xyz, mult):
    cube = {"density": True, "difference_density": True, "esp": True,
            "spin_density": mult == 2, "orbitals": ["homo", "lumo"], "spacing": 0.8}
    raw = case(xyz, cube, mult=mult)
    name = raw["molecule"]["name"]
    assert main(["run", "in.yaml", "-q", "-o", "run"]) == EXIT_OK
    assert main(["cube", "in.yaml", "-q", "-o", "later",
                 "--restart", f"run/{name}_scf.npz"]) == EXIT_OK
    first = {p.name: p.read_bytes() for p in Path("run").glob("*.cube")}
    second = {p.name: p.read_bytes() for p in Path("later").iterdir()}
    assert len(first) == (8 if mult == 2 else 5)
    assert first.keys() == second.keys()
    assert all(first[k] == second[k] for k in first)


def test_command_options_replace_the_block(case, capsys):
    case(H2O, {"density": True, "spacing": 0.8})
    assert main(["run", "in.yaml", "-q", "--set", "output.cube.density=false"]) == EXIT_OK
    assert not list(Path().glob("*.cube"))
    assert main(["cube", "in.yaml", "--orbital", "homo,lumo", "--esp"]) == EXIT_OK
    out = capsys.readouterr().out
    assert {p.name for p in Path().glob("*.cube")} == {
        "h2o_mo_5.cube", "h2o_mo_6.cube", "h2o_esp.cube"}
    assert "h2o_mo_5.cube" in out and "it  " not in out             # no SCF
    assert main(["cube", "in.yaml", "--dry-run"]) == EXIT_OK
    assert re.search(r"\d+ x \d+ x \d+", capsys.readouterr().out)


def test_command_errors(case, capsys):
    case(H2O, {"spacing": 0.8})

    def fails(*args, match):
        assert main(["cube", "in.yaml", *args]) == EXIT_INPUT
        assert re.search(match, capsys.readouterr().err), match

    fails("--density", match="h2o_scf.npz")                         # no checkpoint yet
    assert main(["run", "in.yaml", "-q"]) == EXIT_OK
    fails(match="nothing to write")
    fails("--orbital", "homo-9", match="homo-9")
    fails("--orbital", "99", match="99")
    fails("--orbital", "somo", match="somo")
    fails("--spin-density", match="restricted")
    fails("--orbital", "homo_b", match="restricted")
    fails("--density", "--set", "scf.alpha=0.8", match="different system")
    Path("h2o.xyz").write_text(H2O.replace("0.1173", "0.2173"))
    fails("--density", match="geometry")


def test_after_an_optimization_the_final_structure_is_accepted(case):
    """_final.xyz carries 8 decimals, the checkpoint the exact positions."""
    case(H2O, {"spacing": 0.8}, optimize={"f_max": 5e-2})
    main(["opt", "in.yaml", "-q"])
    assert main(["cube", "in.yaml", "-q", "--density",
                 "--set", "molecule.structure=h2o_final.xyz"]) == EXIT_OK


def test_checkpoint_without_beta_orbitals_says_so(case, capsys):
    """Checkpoints up to 0.2.0a5 hold the alpha orbitals only."""
    case(CH3, {"spacing": 0.8}, mult=2)
    assert main(["run", "in.yaml", "-q"]) == EXIT_OK
    with np.load("ch3_scf.npz") as d:
        old = {k: d[k] for k in d.files if k not in ("C_b", "eps_b", "occ_b", "positions")}
    np.savez("ch3_scf.npz", **old)
    assert main(["cube", "in.yaml", "-q", "--orbital", "homo_a", "--density"]) == EXIT_OK
    assert main(["cube", "in.yaml", "--orbital", "homo_b"]) == EXIT_INPUT
    assert "beta orbitals" in capsys.readouterr().err


# -- the settings ------------------------------------------------------------
@pytest.mark.parametrize("cube, match", [
    ({"dens": True}, "unknown"), ({"density": "yes"}, "density"), ({"spacing": 0}, "spacing"),
    ({"margin": -1}, "margin"), ({"orbitals": "homo"}, "list"), ({"orbitals": [0]}, "orbital"),
    ({"orbitals": ["homo+1"]}, "orbital"), ({"orbitals": ["lumo-1"]}, "orbital"),
    ({"orbitals": [True]}, "orbital"), ([], "mapping"),
])
def test_bad_settings_are_input_errors(cube, match):
    with pytest.raises(ConfigError, match=match):
        Config.from_dict({"molecule": {"structure": "x.xyz"}, "output": {"cube": cube}})


def test_impossible_requests_stop_before_the_scf(case, monkeypatch):
    import pyxany.api as api

    monkeypatch.setattr(api, "run_scf", lambda *a, **k: pytest.fail("the SCF was started"))
    for cube in ({"spin_density": True}, {"orbitals": ["homo_a"]}, {"orbitals": [99]},
                 {"orbitals": ["homo-5"]}, {"orbitals": ["lumo+2"]}):
        with pytest.raises(ConfigError):
            pyxany.run(case(H2O, cube))


def test_a_partial_block_keeps_the_other_defaults():
    cfg = make_config(output={"cube": {"density": True}})
    assert cfg.output.cube == {"orbitals": [], "density": True, "spin_density": False,
                               "difference_density": False, "esp": False,
                               "spacing": 0.3, "margin": 3.0}
    cfg.apply_overrides({"output.cube.spacing": "0.2", "output.cube.orbitals": "[homo, 3_b]"})
    assert cfg.output.cube["spacing"] == 0.2
    assert cfg.output.cube["orbitals"] == ["homo", "3_b"]


@pytest.mark.mpi
def test_cubes_under_mpi(case):
    cube = {"density": True, "esp": True, "orbitals": ["homo"], "difference_density": True,
            "spacing": 0.8}
    case(H2O, cube)
    root = str(Path(pyxany.__file__).resolve().parent.parent)
    code = (f"import sys; sys.path.insert(0, {root!r}); from pyxany.cli import main; "
            "sys.exit(main())")
    for n, args in ((2, ["run", "in.yaml", "-q", "-o", "two"]),
                    (2, ["cube", "in.yaml", "-q", "-o", "later", "--restart",
                         "two/h2o_scf.npz"])):
        out = subprocess.run(["mpirun", "-n", str(n), sys.executable, "-c", code, *args],
                             capture_output=True, text=True, timeout=300)
        assert out.returncode == 0, out.stderr[-3000:]
    assert main(["run", "in.yaml", "-q", "-o", "one"]) == EXIT_OK
    files = sorted(p.name for p in Path("one").glob("*.cube"))
    assert len(files) == 4
    for name in files:
        one, two, later = (read_cube(Path(d) / name)[3] for d in ("one", "two", "later"))
        sign = np.sign((one * two).sum()) if "_mo_" in name else 1.0
        assert np.allclose(one, sign * two, atol=1e-5, rtol=1e-4), name
        assert np.allclose(two, later, atol=1e-7, rtol=1e-4), name
