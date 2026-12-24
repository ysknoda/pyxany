"""``pyxany scan`` -- energy along a bond length or angle."""

from __future__ import annotations

from ..api import check_range as _check_range  # noqa: F401 - the tests' names for them
from ..api import scan_points
from ..api import set_coord as _apply  # noqa: F401
from ..parallel import mpi_print
from ..timing import REGISTRY, timer
from . import EXIT_OK, EXIT_SCF
from ._shared import out_path, prepare, report_timing


def execute(args) -> int:
    REGISTRY.reset()
    with timer("total"):
        cfg, molecule = prepare(args)
        result = scan_points(cfg, molecule, args.coord, *args.range, args.steps,
                             restart=args.restart, checkpoint=out_path(cfg, "_scf.npz"),
                             printing=True)
        for path in result.write():
            mpi_print(f"  written to {path}")
    report_timing(cfg)
    return EXIT_OK if result.converged else EXIT_SCF
