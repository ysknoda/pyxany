"""The Python API (ADR 0017): same numbers as the CLI, silent, no files unless asked."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import pyxany
from pyxany.cli import EXIT_OK, main
from pyxany.config import Config, ConfigError
from pyxany.parallel import numba_enabled, set_numba_mode
from pyxany.timing import REGISTRY, timer

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
CO = {
    "molecule": {"name": "co", "structure": "co.xyz"},
    "basis": {"set": "sz"},
    "grid": {"n_r": 20, "n_a": 8, "poisson_l_max": 2},
    "scf": {"max_iter": 40},
    "output": {"figure": False},
}
#: a grid small enough for a test, applied to the shipped example
SMALL = {"grid.n_r": 20, "grid.n_a": 8, "grid.poisson_l_max": 2, "output.figure": False}


@pytest.fixture
def co(tmp_path, monkeypatch):
    """A mapping whose structure file sits in an otherwise empty working directory."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "co.xyz").write_text("2\nCO\nC 0 0 0\nO 0 0 1.128323\n")
    return copy.deepcopy(CO)


def assert_same(a, b, path="", skip=("timing",)):
    """Same keys, same types, same values (floats to 1e-9, below any printed digit)."""
    if isinstance(a, dict):
        assert list(a) == list(b), path
        for k in a:
            if k not in skip:
                assert_same(a[k], b[k], f"{path}.{k}", skip)
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            assert_same(x, y, f"{path}[{i}]", skip)
    elif isinstance(a, float) and isinstance(b, float):
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9), (path, a, b)
    else:
        assert a == b, path


def files(directory) -> set[str]:
    return {p.name for p in Path(directory).rglob("*") if p.is_file()}


# -- run ---------------------------------------------------------------------
def test_run_equals_the_json_of_the_command(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    sets = [t for k, v in SMALL.items() for t in ("--set", f"{k}={v}")]
    assert main(["run", str(EXAMPLES / "h2o.yaml"), "-q", *sets]) == EXIT_OK
    cli = json.loads(next(tmp_path.rglob("*_results.json")).read_text())
    capsys.readouterr()

    result = pyxany.run(EXAMPLES / "h2o.yaml", overrides=SMALL)
    assert capsys.readouterr().out == ""
    payload = result.to_dict()
    assert_same(cli, payload)
    assert set(cli["timing"]) == set(payload["timing"])
    json.dumps(payload, allow_nan=False)                 # already JSON-safe
    assert result.converged and result.energy == payload["energies_hartree"]["E_total"]
    assert result.gap_ev == pytest.approx(payload["orbitals"]["gap_ev"])
    assert np.allclose(result.forces, payload["forces_hartree_per_bohr"])
    assert np.allclose(result.dipole, payload["dipole_debye"])
    assert result.populations == payload["population"]


def test_run_prints_nothing_and_creates_no_file(co, tmp_path, capfd):
    pyxany.run(co)
    assert files(tmp_path) == {"co.xyz"}
    assert [p.name for p in tmp_path.iterdir()] == ["co.xyz"]
    assert capfd.readouterr() == ("", "")


def test_verbosity_is_the_keyword_or_an_override_never_the_default(co, capsys):
    co["runtime"] = {"verbosity": 1}                      # what the CLI would use
    pyxany.run(co)
    assert capsys.readouterr().out == ""
    pyxany.run(co, verbosity=1)
    assert "CONVERGED" in capsys.readouterr().out
    pyxany.run(co, overrides={"runtime.verbosity": 1})
    assert "CONVERGED" in capsys.readouterr().out


def test_mapping_path_and_config_object_agree(co, tmp_path):
    import yaml

    sub = tmp_path / "elsewhere"                          # the path resolves next to the file
    sub.mkdir()
    (sub / "in.yaml").write_text(yaml.safe_dump(co))
    (sub / "co.xyz").write_text((tmp_path / "co.xyz").read_text())
    (tmp_path / "co.xyz").rename(tmp_path / "moved.xyz")
    by_path = pyxany.run(str(sub / "in.yaml")).energy
    (tmp_path / "moved.xyz").rename(tmp_path / "co.xyz")
    assert pyxany.run(co).energy == pytest.approx(by_path, abs=1e-10)
    assert pyxany.run(Config.from_dict(co)).energy == pytest.approx(by_path, abs=1e-10)


def test_the_callers_input_is_not_modified(co):
    cfg = Config.from_dict(co)
    before_map, before = copy.deepcopy(co), cfg.to_dict()
    pyxany.run(co, overrides={"scf.alpha": 0.8})
    result = pyxany.run(cfg, overrides={"scf.alpha": 0.8})
    assert co == before_map and cfg.to_dict() == before
    assert result.config.scf.alpha == 0.8
    assert result.energy != pytest.approx(pyxany.run(cfg).energy, abs=1e-3)


def test_unconverged_scf_is_a_result(co):
    result = pyxany.run(co, overrides={"scf.max_iter": 3})
    assert result.converged is False
    assert np.isfinite(result.energy)
    assert result.to_dict()["scf"]["converged"] is False


@pytest.mark.parametrize("change", [
    lambda c: c["scf"].update(alfa=0.7),                  # unknown key
    lambda c: c.update(molecul={}),                       # unknown section
    lambda c: c["molecule"].update(structure="no.xyz"),   # missing structure
    lambda c: c.update(embedding={"charges": "no.xyz"}),  # missing charges
    lambda c: c["basis"].update(set="nonsense"),
])
def test_input_errors_raise_config_error(co, change):
    change(co)
    with pytest.raises(ConfigError):
        pyxany.run(co)


def test_other_input_errors(co, tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        pyxany.run(tmp_path / "nope.yaml")
    with pytest.raises(ConfigError, match="mapping"):
        pyxany.run(42)
    with pytest.raises(ConfigError):
        pyxany.run(co, overrides={"scf.nope": 1})
    with pytest.raises(ConfigError):
        pyxany.run(co, restart=tmp_path / "nope.npz")
    cfg = Config.from_dict(co)
    cfg.basis.set = "nonsense"                            # edited after validation
    with pytest.raises(ConfigError):
        pyxany.run(cfg)


def test_write_gives_the_files_of_the_command(co, tmp_path):
    import yaml

    co["output"] = {"figure": False, "npz": True}
    (tmp_path / "in.yaml").write_text(yaml.safe_dump(co))
    assert main(["run", "in.yaml", "-q", "-o", "cli"]) == EXIT_OK
    result = pyxany.run("in.yaml", overrides={"output.dir": "cli"})
    written = result.write("new/api")
    # the checkpoint is the one file the function writes only when asked
    assert files("new/api") == files("cli") - {"co_scf.npz"} == {p.name for p in written}
    assert Path("cli/co_results.txt").read_text() == Path("new/api/co_results.txt").read_text()
    assert Path("cli/co_final.xyz").read_text() == Path("new/api/co_final.xyz").read_text()
    assert_same(json.loads(Path("cli/co_results.json").read_text()),
                json.loads(Path("new/api/co_results.json").read_text()))


def test_checkpoint_is_written_on_request_and_restarts(co, tmp_path):
    first = pyxany.run(co, checkpoint="ck/state.npz")
    assert files(tmp_path) == {"co.xyz", "state.npz"}
    again = pyxany.run(co, restart="ck/state.npz")
    assert again.scf.n_iterations < first.scf.n_iterations
    assert again.energy == pytest.approx(first.energy, abs=1e-6)


def test_a_result_does_not_change_when_another_run_follows(co, tmp_path):
    """Timings and the raw force residual were read from globals at write time."""
    first = pyxany.run(co)
    before = first.to_dict()
    assert before["force_translation_residual_raw"] is not None
    other = pyxany.run(co, overrides={"molecule.charge": 2, "grid.n_r": 15})
    assert other.to_dict()["force_translation_residual_raw"] \
        != before["force_translation_residual_raw"]
    assert_same(before, first.to_dict(), skip=())
    fd = pyxany.run(co, overrides={"forces.method": "finite_difference"})
    assert fd.to_dict()["force_translation_residual_raw"] is None


def test_global_state_is_restored(co):
    """The numba mode and the timing registry belong to the caller."""
    REGISTRY.reset()
    set_numba_mode("off")
    try:
        with timer("mine"):                               # resetting here broke this block
            result = pyxany.run(co, overrides={"output.timing": False})
        assert "timing" not in result.to_dict()
        assert list(REGISTRY.sections) == ["mine"] and REGISTRY.enabled
        assert not numba_enabled()
        with pytest.raises(ConfigError):
            pyxany.run(co, overrides={"molecule.structure": "no.xyz"})
        assert not numba_enabled() and REGISTRY.enabled
    finally:
        set_numba_mode("auto")
        REGISTRY.reset()


def test_import_stays_light():
    """'pyxany --version' must not wait for scipy and numba (1.5 s)."""
    code = ("import sys, pyxany; assert 'scipy' not in sys.modules; "
            "assert {'run', 'optimize', 'scan'} <= set(dir(pyxany)); "
            "assert callable(pyxany.run) and 'scipy' in sys.modules; "
            "import pyxany.forces; assert pyxany.forces.__path__")
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)
    with pytest.raises(AttributeError, match="nonsense"):
        pyxany.nonsense  # noqa: B018


# -- optimize ----------------------------------------------------------------
def test_optimize_equals_the_command(co, tmp_path, capfd):
    import yaml

    co["optimize"] = {"max_steps": 2}
    co["molecule"]["structure"] = str(tmp_path / "co.xyz")
    (tmp_path / "in.yaml").write_text(yaml.safe_dump(co))
    main(["opt", "in.yaml", "-q", "-o", "cli"])
    before = files(tmp_path)
    capfd.readouterr()
    result = pyxany.optimize("in.yaml", overrides={"output.dir": "cli"})
    assert capfd.readouterr() == ("", "") and files(tmp_path) == before
    cli = json.loads(Path("cli/co_results.json").read_text())
    assert_same(cli, result.to_dict())
    assert result.converged is cli["optimization"]["converged"]
    assert len(result.trajectory) == cli["optimization"]["n_evaluations"]
    assert result.energy == pytest.approx(cli["energies_hartree"]["E_total"], abs=1e-9)
    result.write("api")
    # the checkpoint and the ledger are kept for a restart, not results
    assert files("api") == files("cli") - {"co_scf.npz", "co_opt.jsonl"}
    for name in ("co_traj.xyz", "co_final.xyz", "co_results.txt"):
        assert Path("cli", name).read_text() == Path("api", name).read_text(), name


def test_optimize_reports_a_stalled_scf_as_not_converged(co):
    result = pyxany.optimize(co, overrides={"scf.max_iter": 2, "optimize.f_max": 1e6})
    assert result.optimization.converged and not result.scf.converged
    assert result.converged is False


# -- scan --------------------------------------------------------------------
def test_scan_equals_the_command(co, tmp_path, capfd):
    import yaml

    (tmp_path / "in.yaml").write_text(yaml.safe_dump(co))
    argv = ["scan", "in.yaml", "--coord", "bond:0,1", "--range", "1.0", "1.3", "--steps", "3"]
    assert main([*argv, "-o", "cli"]) == EXIT_OK
    before = files(tmp_path)
    capfd.readouterr()
    result = pyxany.scan(co, coord="bond:0,1", start=1.0, stop=1.3, steps=3)
    assert capfd.readouterr() == ("", "") and files(tmp_path) == before
    assert result.converged and np.allclose(result.values, [1.0, 1.15, 1.3])
    assert result.minimum["energy_hartree"] == min(result.energies)
    result.write("api")
    assert Path("cli/co_scan.csv").read_text().split()[0] \
        == Path("api/co_scan.csv").read_text().split()[0]
    a, b = (np.genfromtxt(f"{d}/co_scan.csv", delimiter=",", skip_header=1)[:, :2]
            for d in ("cli", "api"))
    assert np.allclose(a, b, atol=1e-9, rtol=0)


def test_scan_minimum_ignores_unconverged_points(co):
    result = pyxany.scan(co, coord="bond:0,1", start=1.0, stop=1.2, steps=2,
                         overrides={"scf.max_iter": 2})
    assert not result.converged and result.minimum is None


@pytest.mark.parametrize("bad", [{"coord": "bond:0,5"}, {"coord": "torsion:0,1"},
                                 {"start": -1.0}, {"steps": 0}])
def test_scan_input_errors(co, bad):
    args = {"coord": "bond:0,1", "start": 1.0, "stop": 1.2, "steps": 2, **bad}
    with pytest.raises(ConfigError):
        pyxany.scan(co, **args)


# -- MPI ---------------------------------------------------------------------
@pytest.mark.mpi
def test_run_and_write_under_mpi(co, tmp_path):
    """Every rank runs and calls write(); rank 0 alone writes."""
    script = tmp_path / "probe.py"
    script.write_text(
        f"import sys; sys.path.insert(0, {str(EXAMPLES.parent)!r})\n"
        "import pyxany\n"
        "from pyxany.parallel import RANK\n"
        f"r = pyxany.run({co!r}, checkpoint='ck/s.npz')\n"
        "w = r.write('out')\n"
        "r.to_dict()\n"
        "print(f'RANK {RANK} {r.energy:.10f} {len(w)}|', flush=True)\n")
    out = subprocess.run(["mpirun", "-n", "2", sys.executable, str(script)],
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-3000:]
    ranks = {}
    for chunk in out.stdout.split("RANK ")[1:]:
        rank, energy, n = chunk.split("|")[0].split()
        ranks[int(rank)] = (float(energy), int(n))
    assert set(ranks) == {0, 1}
    assert ranks[0][0] == ranks[1][0] == pytest.approx(pyxany.run(co).energy, abs=1e-8)
    assert ranks[1][1] == 0 and ranks[0][1] == len(files("out")) > 0
