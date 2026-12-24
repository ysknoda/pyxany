"""Restarting a geometry optimization from its ledger (ADR 0018)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

import pyxany
import pyxany.forces.optimize as opt
from conftest import make_config, make_molecule
from pyxany.cli import EXIT_INPUT, EXIT_OK, EXIT_OPT, main
from pyxany.config import ConfigError
from pyxany.forces.optimize import optimize_geometry

R0 = 1.40  # Bohr, minimum of the harmonic stand-in


@pytest.fixture
def harmonic(monkeypatch):
    """Replace SCF and forces by a harmonic H2; ``calls`` records what the SCF was given."""
    ctl = SimpleNamespace(calls=[], fail_at=None, unconverged=(), shift=0.0)

    def scf(mol, basis, config, verbose=0, **kw):
        ctl.calls.append((mol.positions.copy(), kw))
        if len(ctl.calls) == ctl.fail_at:
            raise KeyboardInterrupt                       # the job is killed here
        r = float(np.linalg.norm(mol.positions[1] - mol.positions[0]))
        ok = len(ctl.calls) not in ctl.unconverged
        energy = 0.5 * (r - R0) ** 2 + ctl.shift - (0.0 if ok else 5.0)
        return SimpleNamespace(total_energy=energy, molecule=mol, converged=ok,
                               P=None, P_a=None, P_b=None)

    def forces(result, config, project=True):
        pos = result.molecule.positions
        d = pos[1] - pos[0]
        r = float(np.linalg.norm(d))
        return np.array([(r - R0) * d / r, -(r - R0) * d / r])

    monkeypatch.setattr(opt, "build_basis", lambda mol, cfg: None)
    monkeypatch.setattr(opt, "run_scf", scf)
    monkeypatch.setattr(opt, "compute_forces", forces)
    return ctl


def h2(r=0.95, **kw):
    return make_molecule("h2", [("H", 0, 0, 0), ("H", 0.1, 0.2, r)], **kw)


def config(tmp_path, **optimize):
    return make_config(optimize={"enabled": True, "f_max": 1e-6, "max_steps": 50, **optimize},
                       output={"dir": str(tmp_path), "prefix": "t"})


def ledger(tmp_path):
    lines = [json.loads(ln) for ln in (tmp_path / "t_opt.jsonl").read_text().splitlines()]
    return ([ln for ln in lines if ln["type"] == "start"],
            [ln for ln in lines if ln["type"] == "evaluation"])


def killed(ctl, tmp_path, at, **kw):
    ctl.fail_at = len(ctl.calls) + at
    with pytest.raises(KeyboardInterrupt):
        optimize_geometry(h2(), config(tmp_path), verbose=0, **kw)
    ctl.fail_at = None


def test_every_evaluation_is_recorded_before_the_next_one(harmonic, tmp_path):
    killed(harmonic, tmp_path, at=3)
    starts, evals = ledger(tmp_path)
    assert len(starts) == 1 and [e["step"] for e in evals] == [1, 2]
    for e, (pos, _) in zip(evals, harmonic.calls, strict=False):
        assert np.array_equal(e["positions_bohr"], pos)   # exact, not rounded
        r = np.linalg.norm(pos[1] - pos[0])
        assert e["energy_hartree"] == 0.5 * (r - R0) ** 2 and e["scf_converged"]
        assert e["max_force"] == np.abs(e["forces_hartree_per_bohr"]).max()
    assert starts[0]["symbols"] == ["H", "H"] and starts[0]["frozen"] == []


def test_restart_begins_at_the_lowest_energy_and_appends(harmonic, tmp_path):
    full = optimize_geometry(h2(), config(tmp_path / "full"), verbose=0)
    killed(harmonic, tmp_path, at=3)
    before = (tmp_path / "t_opt.jsonl").read_text()
    frames = (tmp_path / "t_traj.xyz").read_text()
    _, evals = ledger(tmp_path)
    best = min(evals, key=lambda e: e["energy_hartree"])
    n = len(harmonic.calls)
    res = optimize_geometry(h2(), config(tmp_path), verbose=0, restart=True)
    assert np.array_equal(harmonic.calls[n][0], best["positions_bohr"])
    assert (tmp_path / "t_opt.jsonl").read_text().startswith(before)
    assert (tmp_path / "t_traj.xyz").read_text().startswith(frames)
    starts, evals = ledger(tmp_path)
    assert [e["step"] for e in evals] == list(range(1, len(evals) + 1))
    assert starts[1]["started_from"] == best["step"]
    assert res.restarted_from == best["step"]
    assert res.n_steps == len(res.trajectory) == len(evals) - 2      # this invocation only
    assert res.trajectory[0]["step"] == 3
    assert (tmp_path / "t_traj.xyz").read_text().count("step ") == len(evals)
    assert res.converged and res.energy == pytest.approx(full.energy, abs=1e-12)


def test_without_restart_both_files_start_afresh(harmonic, tmp_path):
    optimize_geometry(h2(), config(tmp_path), verbose=0)
    optimize_geometry(h2(1.0), config(tmp_path), verbose=0)
    starts, evals = ledger(tmp_path)
    assert len(starts) == 1 and evals[0]["step"] == 1
    assert (tmp_path / "t_traj.xyz").read_text().count("step ") == len(evals)


def test_an_unconverged_scf_is_not_a_starting_point(harmonic, tmp_path):
    """Its energy may lie below the true surface."""
    harmonic.unconverged = (2,)
    killed(harmonic, tmp_path, at=3)
    _, evals = ledger(tmp_path)
    assert evals[1]["energy_hartree"] < evals[0]["energy_hartree"]
    res = optimize_geometry(h2(), config(tmp_path), verbose=0, restart=True)
    assert res.restarted_from == 1


def test_energies_of_other_settings_are_not_compared(harmonic, tmp_path):
    """After a restart with another alpha or grid the old energies mean nothing."""
    harmonic.shift = -10.0                                # first job: lower energies
    killed(harmonic, tmp_path, at=2)
    harmonic.shift = 0.0
    killed(harmonic, tmp_path, at=3, restart=True)
    _, evals = ledger(tmp_path)
    assert [e["step"] for e in evals] == [1, 2, 3]
    assert evals[0]["energy_hartree"] == min(e["energy_hartree"] for e in evals)
    res = optimize_geometry(h2(), config(tmp_path), verbose=0, restart=True)
    assert res.restarted_from == min(evals[1:], key=lambda e: e["energy_hartree"])["step"]


def test_restarting_a_finished_optimization_costs_one_evaluation(harmonic, tmp_path):
    first = optimize_geometry(h2(), config(tmp_path), verbose=0)
    again = optimize_geometry(h2(), config(tmp_path), verbose=0, restart=True)
    assert first.converged and again.converged and again.n_steps == 1
    assert np.array_equal(first.molecule.positions, again.molecule.positions)


@pytest.mark.parametrize("cut", [b'{"type": "evalu', b"\xe3", b'{"type": "evaluation"}'])
def test_a_line_cut_by_the_kill_is_dropped(harmonic, tmp_path, cut):
    killed(harmonic, tmp_path, at=3)
    whole = (tmp_path / "t_opt.jsonl").read_bytes()
    (tmp_path / "t_opt.jsonl").write_bytes(whole + cut)           # no newline: incomplete
    with open(tmp_path / "t_traj.xyz", "a") as fh:
        fh.write("2\nstep 3  E = -0.0")                           # and half a frame
    res = optimize_geometry(h2(), config(tmp_path), verbose=0, restart=True)
    assert res.converged
    assert (tmp_path / "t_opt.jsonl").read_bytes().startswith(whole)
    _, evals = ledger(tmp_path)                                   # every line parses
    from pyxany.io.xyz import n_frames
    assert n_frames(tmp_path / "t_traj.xyz") == len(evals)


def test_a_damaged_ledger_is_an_input_error(harmonic, tmp_path):
    killed(harmonic, tmp_path, at=3)
    path = tmp_path / "t_opt.jsonl"
    path.write_text("not json\n" + path.read_text())
    with pytest.raises(ConfigError, match="line 1"):
        optimize_geometry(h2(), config(tmp_path), verbose=0, restart=True)


@pytest.mark.parametrize("molecule, optimize, message", [
    (lambda: make_molecule("x", [("H", 0, 0, 0), ("Li", 0.1, 0.2, 0.95)]), {}, "elements"),
    (lambda: make_molecule("x", [("H", 0, 0, 0)], multiplicity=2), {}, "elements"),
    (lambda: h2(charge=1, multiplicity=2), {}, "charge"),
    (h2, {"freeze": [0]}, "frozen"),
    (lambda: h2(1.2), {}, "structure"),
])
def test_a_ledger_of_another_system_is_refused(harmonic, tmp_path, molecule, optimize, message):
    killed(harmonic, tmp_path, at=3)
    before = (tmp_path / "t_opt.jsonl").read_text(), (tmp_path / "t_traj.xyz").read_text()
    with pytest.raises(ConfigError, match=message):
        optimize_geometry(molecule(), config(tmp_path, **optimize), verbose=0, restart=True)
    assert before == ((tmp_path / "t_opt.jsonl").read_text(),
                      (tmp_path / "t_traj.xyz").read_text())


def test_checkpoint_and_ledger_are_each_optional(harmonic, tmp_path):
    cfg, ck = config(tmp_path), tmp_path / "t_scf.npz"
    with pytest.raises(ConfigError, match="nothing to restart"):
        optimize_geometry(h2(), cfg, verbose=0, restart=True, checkpoint_path=ck)
    killed(harmonic, tmp_path, at=3)

    def seed(**kw):
        n = len(harmonic.calls)
        optimize_geometry(h2(), cfg, verbose=0, checkpoint_path=ck, **kw)
        return [c[1]["restart"] for c in harmonic.calls[n:]]

    assert set(seed(restart=True)) == {None}                      # ledger alone
    ck.touch()
    first, *rest = seed(restart=True)                             # both
    assert first == ck and set(rest) <= {None}
    (tmp_path / "t_opt.jsonl").unlink()
    first, *rest = seed(restart=True)                             # checkpoint alone
    assert first == ck
    first, *_ = seed(restart=tmp_path / "other.npz")              # a named one, with the ledger
    assert first == tmp_path / "other.npz" and len(ledger(tmp_path)[0]) == 2


def test_the_reported_raw_residual_belongs_to_the_reported_geometry(harmonic, tmp_path,
                                                                    monkeypatch):
    """It was that of the last evaluation, even when an earlier one is reported."""
    inner, seen = opt.compute_forces, []

    def forces(result, config, project=True):
        seen.append((result.total_energy, 0.1 * (len(seen) + 1)))
        forces.last_translation_residual = seen[-1][1]
        return inner(result, config) + 1e-3                       # never converges

    monkeypatch.setattr(opt, "compute_forces", forces)
    res = optimize_geometry(h2(), config(tmp_path, max_steps=3), verbose=0)
    assert not res.converged
    assert res.raw_force_residual == dict(seen)[res.energy]
    assert res.energy != seen[-1][0], "the last evaluation must not be the reported one here"


# -- the real calculation, through the command and the API -------------------
WATER = """\
molecule: {name: w, structure: w.xyz}
basis: {set: sz}
grid: {n_r: 25, n_a: 10, poisson_l_max: 4}
scf: {max_iter: 60, e_tol: 1.0e-9, d_tol: 1.0e-8}
optimize: {f_max: 2.0e-3}
output: {dir: out, prefix: w, figure: false, timing: false}
"""


@pytest.fixture
def water(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "w.yaml").write_text(WATER)
    (tmp_path / "w.xyz").write_text(
        "3\nw\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n")
    return tmp_path


def test_interrupted_and_restarted_water_reaches_the_same_minimum(water, capsys):
    full = pyxany.optimize("w.yaml")
    assert full.converged and not (water / "out").exists()
    assert main(["opt", "w.yaml", "--max-steps", "1", "-q"]) == EXIT_OPT
    n = sum('"evaluation"' in ln for ln in open("out/w_opt.jsonl"))
    assert main(["opt", "w.yaml", "--restart"]) == EXIT_OK
    assert "[restart]" in capsys.readouterr().out
    payload = json.loads((water / "out/w_results.json").read_text())
    assert payload["optimization"]["restarted_from"] <= n
    assert payload["energies_hartree"]["E_total"] == pytest.approx(full.energy, abs=2e-5)

    def bonds(pos):
        return [np.linalg.norm(pos[i] - pos[0]) for i in (1, 2)]
    assert np.allclose(bonds(np.array(payload["molecule"]["positions_angstrom"])) ,
                       np.array(bonds(full.molecule.positions)) * 0.529177, atol=5e-3)


def test_the_api_keeps_the_restart_files_only_when_asked(water):
    first = pyxany.optimize("w.yaml", resumable=True, overrides={"optimize.max_steps": 1})
    assert not first.converged
    assert {p.name for p in (water / "out").iterdir()} == {"w_opt.jsonl", "w_scf.npz",
                                                           "w_traj.xyz"}
    second = pyxany.optimize("w.yaml", restart=True)
    assert second.converged and second.optimization.restarted_from is not None
    assert second.trajectory[0]["step"] == len(first.trajectory) + 1
    size = (water / "out/w_opt.jsonl").stat().st_size
    pyxany.optimize("w.yaml", restart="out/w_scf.npz")            # seeds the density only
    assert (water / "out/w_opt.jsonl").stat().st_size == size


@pytest.mark.mpi
def test_restart_under_mpi(water):
    """Rank 0 alone reads and repairs the ledger; every rank gets the same start."""
    import subprocess
    import sys
    from pathlib import Path

    root = str(Path(pyxany.__file__).resolve().parent.parent)
    base = ["mpirun", "-n", "2", sys.executable, "-c",
            f"import sys; sys.path.insert(0, {root!r}); from pyxany.cli import main; "
            "sys.exit(main())", "opt", "w.yaml"]

    def go(*args):
        return subprocess.run([*base, *args], capture_output=True, text=True, timeout=300)

    assert go("--max-steps", "1", "-q").returncode == EXIT_OPT
    with open("out/w_opt.jsonl", "a") as fh:
        fh.write('{"type": "eval')                                # killed while writing
    out = go("--restart")
    assert out.returncode == EXIT_OK, out.stderr[-3000:]
    lines = [json.loads(ln) for ln in open("out/w_opt.jsonl")]
    steps = [ln["step"] for ln in lines if ln["type"] == "evaluation"]
    assert steps == list(range(1, len(steps) + 1))
    assert sum(ln["type"] == "start" for ln in lines) == 2
    (water / "w.xyz").write_text("2\nother\nO 0 0 0\nC 0 0 1.13\n")
    assert go("--restart").returncode != 0                        # and does not hang


def test_restart_errors_exit_as_input_errors(water, capsys):
    assert main(["opt", "w.yaml", "--restart"]) == EXIT_INPUT
    assert "nothing to restart" in capsys.readouterr().err
    assert main(["opt", "w.yaml", "--max-steps", "1", "-q"]) == EXIT_OPT
    (water / "w.xyz").write_text("2\nother\nO 0 0 0\nC 0 0 1.13\n")
    assert main(["opt", "w.yaml", "--restart"]) == EXIT_INPUT
    assert "elements" in capsys.readouterr().err
