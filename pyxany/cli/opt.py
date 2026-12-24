"""``pyxany opt`` -- geometry optimization."""

from __future__ import annotations

from ..api import relax
from ..parallel import is_root, mpi_print
from ..timing import REGISTRY, timer
from . import EXIT_OK, EXIT_OPT, EXIT_SCF
from ._shared import (
    build_molecule_basis,
    out_path,
    prepare,
    report_timing,
    resource_estimate,
)


def execute(args) -> int:
    REGISTRY.reset()
    with timer("total"):
        cfg, molecule = prepare(args)
        if args.freeze_core:
            cfg.optimize.freeze = "core"
        if args.max_steps:
            cfg.optimize.max_steps = args.max_steps
        cfg.validate("<cli>")

        if args.dry_run:
            mpi_print(resource_estimate(cfg, molecule, build_molecule_basis(cfg, molecule)))
            return EXIT_OK

        result = relax(cfg, molecule, restart=args.restart,
                       checkpoint=out_path(cfg, "_scf.npz"), stream=True)
        result.write()

    report_timing(cfg)
    if is_root() and cfg.runtime.verbosity:
        mpi_print(f"\n  output written to {out_path(cfg, '')}*\n")
    # an unconverged final SCF is the more serious failure (ADR 0012 P0: it
    # exited 0 when the forces happened to be small)
    if not result.scf.converged:
        return EXIT_SCF
    return EXIT_OK if result.converged else EXIT_OPT
