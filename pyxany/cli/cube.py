"""``pyxany cube`` -- cube files from the checkpoint of a finished run (no SCF)."""

from __future__ import annotations

from ..config import ConfigError
from ..io.cube import Box, write_cube
from ..parallel import is_root, mpi_print
from ..properties.volumetric import QUANTITIES, State, check_request, evaluate, requested
from ..timing import REGISTRY, timer
from . import EXIT_OK
from ._shared import build_molecule_basis, out_path, prepare, report_timing


def execute(args) -> int:
    REGISTRY.reset()
    with timer("total"):
        cfg, molecule = prepare(args)
        cube = cfg.output.cube
        chosen = {q: getattr(args, q) for q in QUANTITIES}
        orbitals = [s.strip() for item in args.orbital or [] for s in item.split(",") if s.strip()]
        if orbitals or any(chosen.values()):
            cube.update(chosen, orbitals=orbitals)       # the options replace the block
            cfg.validate("<cli>")
        if not requested(cube):
            raise ConfigError("nothing to write: give --orbital, --density, --spin-density, "
                              "--difference-density or --esp, or fill output.cube")
        basis = build_molecule_basis(cfg, molecule)
        check_request(cube, molecule, cfg, len(basis))
        if args.dry_run:
            box = Box.around(molecule, cube["spacing"], cube["margin"])
            mpi_print(f"  cube grid: {box.summary()}")
            return EXIT_OK

        path = args.restart or out_path(cfg, "_scf.npz")
        state, ckpt = State.from_checkpoint(path, cfg, molecule, basis)
        if cfg.runtime.verbosity and not ckpt.converged:
            mpi_print(f"  [warning] {path}: its SCF had not converged")
        box, fields, problems = evaluate(state, cube)
        if problems:
            raise ConfigError(problems[0])
        if cfg.runtime.verbosity:
            mpi_print(f"  cube grid: {box.summary()}")
        for f in fields:
            target = out_path(cfg, f"{f.suffix}.cube")
            if is_root():
                write_cube(target, molecule, box, f.values, f.title)
            if cfg.runtime.verbosity:
                mpi_print(f"  written to {target}  ({f.title})")
    report_timing(cfg)
    return EXIT_OK
