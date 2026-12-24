"""``pyxany run`` -- single-point SCF with energy, forces and properties."""

from __future__ import annotations

import json

from ..api import single_point
from ..io.results import write_json
from ..parallel import is_root, mpi_print
from ..timing import REGISTRY, timer
from . import EXIT_OK, EXIT_SCF
from ._shared import (
    build_molecule_basis,
    out_path,
    prepare,
    print_forces,
    report_timing,
    resource_estimate,
)


def execute(args) -> int:
    REGISTRY.reset()
    with timer("total"):
        cfg, molecule = prepare(args)
        if args.dry_run:
            mpi_print(resource_estimate(cfg, molecule, build_molecule_basis(cfg, molecule)))
            return EXIT_OK

        result = single_point(cfg, molecule, restart=args.restart,
                              checkpoint=out_path(cfg, "_scf.npz"))
        if cfg.runtime.verbosity:
            if result.forces is not None:
                print_forces(molecule, result.forces)
            mpi_print("")
            mpi_print(result.report())
        result.write()
        if args.json and is_root():
            print(json.dumps(result.to_dict(), indent=2, allow_nan=False))

    report_timing(cfg)
    if is_root() and cfg.output.timing:
        write_json(out_path(cfg, "_timing.json"), REGISTRY.to_dict())
    if is_root() and cfg.runtime.verbosity:
        mpi_print(f"\n  output written to {out_path(cfg, '')}*\n")
    return EXIT_OK if result.converged else EXIT_SCF
