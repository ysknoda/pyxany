# Architecture Decision Records

Each file records one decision: its context, what was decided, and the
consequences. Status is one of `Proposed`, `Accepted`, `Superseded by NNNN`.

| ADR | Title | Status |
|---|---|---|
| [0001](0001-flat-layout-and-rename.md) | Flat layout and rename to `pyxany` | Accepted |
| [0002](0002-uniform-xalpha-parameter.md) | Uniform X-alpha parameter (alpha = 0.7) | Accepted |
| [0003](0003-validation-tiers.md) | Three-tier validation against real molecules | Accepted |
| [0004](0004-scf-checkpoint-restart.md) | SCF checkpoint and restart | Accepted |
| [0005](0005-bond-overlap-population.md) | Bond overlap population and its plots | Accepted |
| [0006](0006-slater-transition-state.md) | Slater transition-state method | Accepted |
| [0007](0007-implementation-order.md) | Implementation order | Accepted |
| [0008](0008-future-work.md) | Deferred work (backlog) | Superseded by 0012 |
| [0009](0009-grid-settings-pruning-sparsity.md) | All grids in the input; angular pruning; block-sparse basis | Accepted |
| [0010](0010-point-charge-embedding.md) | Point-charge (Madelung) embedding | Accepted |
| [0011](0011-element-specific-alpha.md) | Element-specific X-alpha parameter | Accepted (table open) |
| [0012](0012-roadmap-after-0.1.md) | Roadmap after 0.1: fixes, features, first GitHub release | Superseded by 0016 |
| [0013](0013-inert-configuration-keys.md) | Configuration keys that are validated but never read | Accepted (`properties.esp` superseded by 0019) |
| [0014](0014-scf-self-consistency-test.md) | SCF convergence requires self-consistency (commutator test) | Accepted |
| [0015](0015-default-radial-grid.md) | Default radial grid n_r = 45 | Accepted |
| [0016](0016-roadmap-after-0.2.0a4.md) | Roadmap after 0.2.0a4 | Accepted (items Proposed) |
| [0017](0017-python-api.md) | Python API | Proposed |
| [0018](0018-geometry-optimization-restart.md) | Geometry-optimization restart | Proposed |
| [0019](0019-cube-output-and-esp.md) | Cube output and electrostatic potential | Proposed |
| [0020](0020-cutting-a-cluster-from-a-crystal.md) | Cutting a cluster from a crystal | Proposed |
| [0021](0021-scf-performance-constraints.md) | SCF performance: constraints and acceptance | Proposed |
| [0022](0022-initial-spin-guesses.md) | Initial spin guesses and <S^2> | Proposed |
