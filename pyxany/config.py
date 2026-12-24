"""Calculation settings: one YAML file, validated into typed dataclasses.

Unknown keys are an error rather than being ignored, so a typo in an input file
is reported instead of silently leaving a default in place.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

_ANGSTROM = ("angstrom", "ang", "a")
_BOHR = ("bohr", "au", "a.u.")


def DEFAULT_PRUNING(n_a: int) -> list:
    """Angular sizes of the inner regions for ``grid.pruning.regions: auto``.

    Region bounds are fractions of the Bragg-Slater radius; see ADR 0009 for the
    measurements behind them.
    """
    return [[0.25, max(4, n_a // 3)], [0.5, max(4, (2 * n_a) // 3)]]


#: scf.max_iter when the input does not set it (ADR 0014)
DEFAULT_MAX_ITER = 100
DEFAULT_MAX_ITER_TS = 300


class ConfigError(ValueError):
    """Raised for anything wrong with an input file."""


@dataclass
class MoleculeConfig:
    name: str = "molecule"
    structure: str = ""  # path to an .xyz file
    charge: int = 0
    mult: int = 1
    units: str = "angstrom"

    def validate(self, ctx: str) -> None:
        if not self.structure:
            raise ConfigError(f"{ctx}: molecule.structure (an .xyz path) is required")
        if self.units.lower() in _ANGSTROM:
            self.units = "angstrom"
        elif self.units.lower() in _BOHR:
            self.units = "bohr"
        else:
            raise ConfigError(f"{ctx}: molecule.units must be angstrom or bohr, got {self.units!r}")
        if self.mult < 1:
            raise ConfigError(f"{ctx}: molecule.mult must be >= 1, got {self.mult}")


@dataclass
class PassivationConfig:
    #: pseudo-hydrogen species written by 'pyxany passivate --emit-yaml'
    species: dict = field(default_factory=dict)

    def validate(self, ctx: str) -> None:
        for label, spec in self.species.items():
            if "alpha" not in spec and "Z" not in spec:
                raise ConfigError(
                    f"{ctx}: passivation.species['{label}'] needs an "
                    f"'alpha' (fractional nuclear charge)"
                )
            a = spec.get("alpha", spec.get("Z"))
            if isinstance(a, bool) or not isinstance(a, (int, float)) or not a > 0:
                raise ConfigError(f"{ctx}: passivation.species['{label}'].alpha must be > 0; "
                                  f"got {a!r}")


@dataclass
class BasisConfig:
    set: str = "dz"

    def validate(self, ctx: str) -> None:
        from .basis.gto import GTO_KEYS
        from .basis.sto import STO_KEYS

        key = self.set.lower().strip()
        if key not in set(STO_KEYS) | set(GTO_KEYS) | {"nao"}:
            raise ConfigError(
                f"{ctx}: unknown basis.set {self.set!r}. "
                f"STO: {', '.join(STO_KEYS)}; GTO: {', '.join(sorted(GTO_KEYS))}; NAO: nao"
            )
        self.set = key


@dataclass
class GridConfig:
    #: radial points for C-F, scaled per element. 45 rather than 30 (ADR 0015):
    #: at 30 the H2O force error, 2.2e-3 Ha/Bohr, exceeds optimize.f_max (1e-3)
    n_r: int = 45
    n_a: int = 12
    partition: str = "becke"
    #: Angular rule of the molecular grid: "product" (n_a x 2 n_a Gauss-Legendre
    #: x uniform) or "lebedev" (the Lebedev rule of the same degree, ~2/3 the points).
    angular: str = "product"
    #: 'auto' resolves to n_a - 1, the highest multipole the angular grid can
    #: resolve; anything lower leaves a force error set by the truncation.
    poisson_l_max: Any = "auto"
    screening_tol: float = 1e-10
    #: Radial points per element, overriding the ratio table (e.g. {Si: 40}).
    n_r_by_element: dict = field(default_factory=dict)
    #: Two-center grids for the S and T matrices and their gradient.
    pair: dict = field(default_factory=lambda: {"n_r": 40, "n_a": 14})
    #: Logarithmic radial grid of the spherical atom solver (NAO basis, SAD
    #: initial guess, pseudo-hydrogen exponents).
    atom: dict = field(default_factory=lambda: {"n_points": 2000})
    #: One-atom DV grid on which the SAD guess is projected onto the basis.
    guess: dict = field(default_factory=lambda: {"n_r": 80, "n_a": 14})
    #: Radial quadrature for one-center integrals of non-Slater functions.
    one_center: dict = field(default_factory=lambda: {"n_r": 400})
    #: Fewer angular points on the inner shells of the molecular grid (ADR 0009).
    pruning: dict = field(default_factory=lambda: {"enabled": True, "regions": "auto"})
    #: A basis function below this magnitude on a whole block of grid points is
    #: dropped from that block's matrix products; 0 disables (ADR 0009, 0021).
    #: 1e-7 is within 6e-8 Ha of 1e-10 on Si47H60; 1e-6 is 4.7e-6 Ha off.
    basis_cutoff: float = 1e-7
    chunk_size: Any = "auto"
    memory_budget_mb: float = 4096.0
    #: Scale n_r per element (n_r is then the second-row size); see
    #: data/tables/radial_points.json and tools/radial_grid_sizes.py.
    radial_by_element: bool = True

    @property
    def l_max(self) -> int:
        """The multipole cut-off actually used ('auto' -> n_a - 1)."""
        return self.n_a - 1 if self.poisson_l_max == "auto" else int(self.poisson_l_max)

    def validate(self, ctx: str) -> None:
        if self.n_r < 5 or self.n_a < 4:
            raise ConfigError(f"{ctx}: grid.n_r >= 5 and grid.n_a >= 4 required")
        if self.partition not in ("becke", "none"):
            raise ConfigError(f"{ctx}: grid.partition must be 'becke' or 'none'")
        if self.partition == "none":
            raise ConfigError(
                f"{ctx}: grid.partition='none' omits the Becke cell functions, which "
                f"overcounts overlapping regions by roughly the number of atoms. "
                f"It exists only for the demonstration in tests/test_grid.py."
            )
        # The radial solver is stable at any l (ratio-damped Green's function),
        # so the limit is the angular grid: an n_a x 2n_a Gauss-Legendre product
        # projects onto Y_lm orthonormally only while 2 l <= 2 n_a - 1.
        # --set coerces against the current value, which may be the string "auto"
        if isinstance(self.poisson_l_max, str) and self.poisson_l_max.strip().isdigit():
            self.poisson_l_max = int(self.poisson_l_max)
        if self.poisson_l_max != "auto" and (
                isinstance(self.poisson_l_max, bool) or not isinstance(self.poisson_l_max, int)):
            raise ConfigError(f"{ctx}: grid.poisson_l_max must be 'auto' or an integer; "
                              f"got {self.poisson_l_max!r}")
        if not (0 <= self.l_max <= self.n_a - 1):
            raise ConfigError(
                f"{ctx}: grid.poisson_l_max must be between 0 and n_a - 1 = {self.n_a - 1} "
                f"(the angular grid cannot resolve higher multipoles); "
                f"got {self.poisson_l_max}"
            )
        if isinstance(self.chunk_size, str) and self.chunk_size != "auto":
            raise ConfigError(f"{ctx}: grid.chunk_size must be an integer or 'auto'")
        if not isinstance(self.chunk_size, str) and (
                isinstance(self.chunk_size, bool) or not isinstance(self.chunk_size, int)
                or self.chunk_size < 1):
            raise ConfigError(f"{ctx}: grid.chunk_size must be 'auto' or an integer >= 1")
        if not self.memory_budget_mb > 0:
            raise ConfigError(f"{ctx}: grid.memory_budget_mb must be > 0")
        if self.screening_tol < 0:
            raise ConfigError(f"{ctx}: grid.screening_tol must be >= 0")
        if self.angular not in ("product", "lebedev"):
            raise ConfigError(f"{ctx}: grid.angular must be 'product' or 'lebedev'; "
                              f"got {self.angular!r}")
        if self.angular == "lebedev" and self.n_a > 66:
            raise ConfigError(f"{ctx}: grid.angular: lebedev supports n_a <= 66 "
                              f"(Lebedev order 131); got n_a = {self.n_a}")
        self._validate_sub_grids(ctx)

    #: defaults and lower bounds of the nested grid blocks
    _SUBGRIDS = {
        "pair": ({"n_r": 40, "n_a": 14}, {"n_r": 5, "n_a": 4}),
        "atom": ({"n_points": 2000}, {"n_points": 500}),
        "guess": ({"n_r": 80, "n_a": 14}, {"n_r": 5, "n_a": 4}),
        "one_center": ({"n_r": 400}, {"n_r": 50}),
    }

    def _validate_sub_grids(self, ctx: str) -> None:
        from .data import elements as elem

        for name, (defaults, minima) in self._SUBGRIDS.items():
            block = getattr(self, name)
            if not isinstance(block, dict):
                raise ConfigError(f"{ctx}: grid.{name} must be a mapping")
            unknown = set(block) - set(defaults)
            if unknown:
                raise ConfigError(f"{ctx}: grid.{name} has unknown key(s) {sorted(unknown)}. "
                                  f"Valid keys: {sorted(defaults)}")
            merged = {**defaults, **block}
            for key, low in minima.items():
                value = merged[key]
                if isinstance(value, bool) or not isinstance(value, int) or value < low:
                    raise ConfigError(f"{ctx}: grid.{name}.{key} must be an integer >= {low}; "
                                      f"got {value!r}")
            setattr(self, name, merged)

        if not isinstance(self.n_r_by_element, dict):
            raise ConfigError(f"{ctx}: grid.n_r_by_element must be a mapping like {{Si: 40}}")
        for symbol, value in self.n_r_by_element.items():
            try:
                elem.atomic_number(str(symbol))
            except (KeyError, ValueError) as exc:
                raise ConfigError(
                    f"{ctx}: grid.n_r_by_element: unknown element {symbol!r}") from exc
            if isinstance(value, bool) or not isinstance(value, int) or value < 5:
                raise ConfigError(f"{ctx}: grid.n_r_by_element.{symbol} must be an integer "
                                  f">= 5; got {value!r}")

        if not isinstance(self.pruning, dict):
            raise ConfigError(f"{ctx}: grid.pruning must be a mapping")
        unknown = set(self.pruning) - {"enabled", "regions"}
        if unknown:
            raise ConfigError(f"{ctx}: grid.pruning has unknown key(s) {sorted(unknown)}. "
                              f"Valid keys: ['enabled', 'regions']")
        self.pruning = {"enabled": True, "regions": "auto", **self.pruning}
        if not isinstance(self.pruning["enabled"], bool):
            raise ConfigError(f"{ctx}: grid.pruning.enabled must be true or false")
        regions = self.pruning["regions"]
        if regions != "auto":
            ok = isinstance(regions, list) and all(
                isinstance(r, (list, tuple)) and len(r) == 2 for r in regions)
            if ok:
                bounds = [float(r[0]) for r in regions]
                sizes = [r[1] for r in regions]
                ok = (all(b > 0 for b in bounds) and bounds == sorted(bounds)
                      and len(set(bounds)) == len(bounds)
                      and all(isinstance(n, int) and 4 <= n <= self.n_a for n in sizes))
            if not ok:
                raise ConfigError(
                    f"{ctx}: grid.pruning.regions must be 'auto' or a list of "
                    f"[r/R_Bragg upper bound, n_a] pairs with increasing bounds and "
                    f"4 <= n_a <= grid.n_a = {self.n_a}; got {regions!r}")

        if not (isinstance(self.basis_cutoff, (int, float)) and 0 <= self.basis_cutoff < 1e-3):
            raise ConfigError(f"{ctx}: grid.basis_cutoff must be in [0, 1e-3) (0 disables); "
                              f"got {self.basis_cutoff!r}")

    def pruning_regions(self) -> list:
        """``[(r/R upper bound, n_a), ...]`` actually used; [] when pruning is off."""
        if not self.pruning.get("enabled", True):
            return []
        regions = self.pruning.get("regions", "auto")
        if regions == "auto":
            regions = DEFAULT_PRUNING(self.n_a)
        return [(float(b), int(n)) for b, n in regions if int(n) < self.n_a]

    def n_r_for(self, symbol: str, scaled: int) -> int:
        """Radial points for one element: explicit override, else the table."""
        return int(self.n_r_by_element.get(symbol, scaled))


@dataclass
class SCFConfig:
    #: Iteration limit. ``None`` (the default) resolves in Config.validate to
    #: 100, or to 300 for a transition-state run, whose SCF converges slowly
    #: (ADR 0014: ~200 iterations for a core hole on one of two N atoms).
    max_iter: Any = None
    e_tol: float = 1e-6
    d_tol: float = 1e-5
    #: Self-consistency: rms of the commutator F P S - S P F, which must also
    #: fall below this. The energy and density tests alone accepted a stalled,
    #: non-self-consistent DIIS state (ADR 0014).
    c_tol: float = 1e-5
    #: X-alpha parameter: a number for every element (default 0.7, ADR 0002),
    #: "alpha_hf" for the recomputed Schwarz alpha_HF table, or a mapping
    #: ``{default: 0.7, Si: 0.73}``; between atoms the Becke-weighted mean
    #: (ADR 0011). Pseudo-hydrogens use hydrogen's value.
    alpha: Any = 0.7
    unrestricted: bool = False
    smearing: float = 0.0
    s_threshold: float = 5e-4
    ediis_iters: int = 8
    mix_ediis: float = 0.25
    mix_diis: float = 0.4
    #: Write the SCF state every N iterations (0: only at the end). The file is
    #: <output.dir>/<prefix>_scf.npz; resume with --restart. See ADR 0004.
    checkpoint_every: int = 0

    def validate(self, ctx: str) -> None:
        a = self.alpha
        if isinstance(a, str) and a.strip().replace(".", "", 1).isdigit():
            self.alpha = a = float(a)                  # --set scf.alpha=0.75
        if isinstance(a, str):
            if a == "alpha_hf_polarised":
                raise ConfigError(f"{ctx}: scf.alpha: 'alpha_hf_polarised' is now spelled "
                                  f"'alpha_hf_polarized'")
            if a not in ("alpha_hf", "alpha_hf_polarized"):
                raise ConfigError(f"{ctx}: scf.alpha must be a number, 'alpha_hf', "
                                  f"'alpha_hf_polarized' or a "
                                  f"mapping like {{default: 0.7, Si: 0.73}}; got {a!r}")
        elif isinstance(a, dict):
            from .data import elements as elem

            for key, value in a.items():
                if key != "default":
                    try:
                        elem.atomic_number(str(key))
                    except (KeyError, ValueError):
                        raise ConfigError(f"{ctx}: scf.alpha: unknown element {key!r}") from None
                if isinstance(value, bool) or not isinstance(value, (int, float)) \
                        or not 0.0 < value <= 2.0:
                    raise ConfigError(f"{ctx}: scf.alpha.{key} must be in (0, 2]; got {value!r}")
        elif isinstance(a, bool) or not isinstance(a, (int, float)) or not 0.0 < a <= 2.0:
            raise ConfigError(f"{ctx}: scf.alpha must be in (0, 2]; got {a!r}")
        if self.max_iter is not None and (isinstance(self.max_iter, bool)
                                          or not isinstance(self.max_iter, int)
                                          or self.max_iter < 1):
            raise ConfigError(f"{ctx}: scf.max_iter must be an integer >= 1")
        for name in ("e_tol", "d_tol", "c_tol"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
                raise ConfigError(f"{ctx}: scf.{name} must be > 0; got {v!r}")
        for name in ("mix_ediis", "mix_diis"):
            v = getattr(self, name)
            if not (0.0 < v <= 1.0):
                raise ConfigError(f"{ctx}: scf.{name} must be in (0, 1]; got {v}")
        if self.smearing < 0:
            raise ConfigError(f"{ctx}: scf.smearing must be >= 0")
        if self.ediis_iters < 0:
            raise ConfigError(f"{ctx}: scf.ediis_iters must be >= 0")
        # canonical orthogonalization drops overlap eigenvalues below this; a
        # value near 1 would drop real basis directions
        if not 0.0 < self.s_threshold <= 0.1:
            raise ConfigError(f"{ctx}: scf.s_threshold must be in (0, 0.1]; got "
                              f"{self.s_threshold}")
        if self.checkpoint_every < 0:
            raise ConfigError(f"{ctx}: scf.checkpoint_every must be >= 0 (0 = only at the end)")

    def alpha_for(self, element: str) -> float:
        """The X-alpha parameter of one element (pseudo-hydrogens: pass 'H')."""
        a = self.alpha
        if isinstance(a, (int, float)):
            return float(a)
        if a in ("alpha_hf", "alpha_hf_polarized"):
            from .data import loaders

            try:
                table = (loaders.alpha_hf_table() if a == "alpha_hf"
                         else loaders.alpha_hf_polarized_table())
            except FileNotFoundError:
                raise ConfigError(f"scf.alpha: {a}: the table has not been built yet "
                                  f"(tools/alpha_hf.py, ADR 0011)") from None
            if element not in table:
                raise ConfigError(f"scf.alpha: {a}: no value for {element}")
            return float(table[element])
        return float(a.get(element, a.get("default", 0.7)))

    @property
    def uniform_alpha(self) -> float | None:
        """The single alpha of a uniform setting, or None when it varies by element."""
        a = self.alpha
        if isinstance(a, (int, float)):
            return float(a)
        if isinstance(a, dict) and set(a) <= {"default"}:
            return float(a.get("default", 0.7))
        return None

    @property
    def alpha_label(self) -> str:
        a = self.alpha
        if isinstance(a, (int, float)):
            return f"{a:g}"
        if a == "alpha_hf":
            return "alpha_HF (Schwarz, by element)"
        if a == "alpha_hf_polarized":
            return "alpha_HF spin-polarized (by element)"
        return "by element " + ", ".join(f"{k} {v:g}" for k, v in a.items())


@dataclass
class ForcesConfig:
    enabled: bool = True
    method: str = "analytic"
    fd_step: float = 0.02
    #: Enforce sum(F) = 0 by removing the net translation from analytic forces.
    project_translation: bool = True

    def validate(self, ctx: str) -> None:
        if self.method not in ("analytic", "finite_difference"):
            raise ConfigError(
                f"{ctx}: forces.method must be 'analytic' or "
                f"'finite_difference'; got {self.method!r}"
            )
        if not self.fd_step > 0:
            raise ConfigError(f"{ctx}: forces.fd_step must be > 0 (Bohr)")


@dataclass
class OptimizeConfig:
    enabled: bool = False
    method: str = "lbfgs"
    f_max: float = 1e-3
    max_steps: int = 100
    freeze: Any = "none"  # none | core | [indices]
    trajectory: bool = True

    def validate(self, ctx: str) -> None:
        if self.method == "steepest_descent":
            raise ConfigError(
                f"{ctx}: optimize.method 'steepest_descent' ran scipy's conjugate "
                f"gradient, never steepest descent. Use 'cg' for that solver, or "
                f"'lbfgs' (the default)."
            )
        if self.method not in ("lbfgs", "cg"):
            raise ConfigError(f"{ctx}: optimize.method must be 'lbfgs' or 'cg'")
        if not self.f_max > 0:
            raise ConfigError(f"{ctx}: optimize.f_max must be > 0 (Ha/Bohr)")
        if self.max_steps < 1:
            raise ConfigError(f"{ctx}: optimize.max_steps must be >= 1")
        if isinstance(self.freeze, str) and self.freeze not in ("none", "core"):
            raise ConfigError(
                f"{ctx}: optimize.freeze must be 'none', 'core' or a list of atom indices"
            )


@dataclass
class PropertiesConfig:
    population: bool = True
    dipole: bool = True
    dos: dict = field(default_factory=lambda: {"sigma": 0.3, "n_points": 600})
    #: Bond overlap population (ADR 0005): pairs to analyze (default: Mayer bond
    #: order >= min_bond_order) and whether to draw the atom-pair heatmap.
    overlap_population: dict = field(default_factory=lambda: {
        "pairs": [], "min_bond_order": 0.2, "heatmap": False, "sigma": 0.3})
    #: An orbital whose Loewdin weight on pseudo-hydrogen terminators exceeds this
    #: counts as a terminator state: it triggers the passivation warning and is
    #: skipped by the core gap. 0.5 ("mostly on the terminators") is a heuristic.
    terminator_weight_max: float = 0.5

    #: allowed keys of each sub-dict, so a typo is an error here too
    _SUBKEYS = {
        "dos": {"sigma", "n_points"},
        "overlap_population": {"pairs", "min_bond_order", "heatmap", "sigma"},
    }

    def validate(self, ctx: str) -> None:
        # These sub-dicts used to skip validation entirely, so
        # `properties: {dos: {sigmaa: 0.3}}` was accepted in silence while
        # `scf: {alfa: 0.7}` was correctly rejected -- the opposite of what this
        # module's docstring promises.
        for name, allowed in self._SUBKEYS.items():
            values = getattr(self, name)
            if not isinstance(values, dict):
                raise ConfigError(f"{ctx}: properties.{name} must be a mapping")
            unknown = set(values) - allowed
            if unknown:
                raise ConfigError(
                    f"{ctx}: properties.{name} has unknown key(s) "
                    f"{sorted(unknown)}. Valid keys: {sorted(allowed)}"
                )
        if not (0.0 < self.terminator_weight_max <= 1.0):
            raise ConfigError(f"{ctx}: properties.terminator_weight_max must be in (0, 1]")
        n_pts = self.dos.get("n_points", 600)
        if isinstance(n_pts, bool) or not isinstance(n_pts, int) or n_pts < 2:
            raise ConfigError(f"{ctx}: properties.dos.n_points must be an integer >= 2")
        op = self.overlap_population
        op_sigma = op.get("sigma", 0.3)
        if isinstance(op_sigma, bool) or not isinstance(op_sigma, (int, float)) \
                or not op_sigma > 0:
            raise ConfigError(f"{ctx}: properties.overlap_population.sigma must be > 0")
        pairs = op.get("pairs", [])
        if not isinstance(pairs, list) or not all(
                isinstance(p, (list, tuple)) and len(p) == 2
                and all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in p)
                for p in pairs):
            # a bad pair used to fail with an IndexError after the SCF (ADR 0012 P0)
            raise ConfigError(f"{ctx}: properties.overlap_population.pairs must be a list "
                              f"of [i, j] pairs of 0-based atom indices; got {pairs!r}")
        sigma = self.dos.get("sigma", 0.3)
        if not (isinstance(sigma, (int, float)) and sigma > 0):
            raise ConfigError(f"{ctx}: properties.dos.sigma must be > 0; got {sigma}")


@dataclass
class OutputConfig:
    dir: str = "."
    prefix: str = ""
    figure: bool = True
    json: bool = True
    npz: bool = False
    timing: bool = True
    #: volumetric output on a box of points (ADR 0019)
    cube: dict = field(default_factory=dict)

    #: orbitals: homo, homo-1, lumo+2, a 1-based number; _a or _b picks a spin.
    #: spacing in Bohr (it is a property of the file), margin in Angstrom.
    _CUBE = {"orbitals": [], "density": False, "spin_density": False,
             "difference_density": False, "esp": False, "spacing": 0.3, "margin": 3.0}

    def __post_init__(self) -> None:
        if isinstance(self.cube, dict):
            # filled in here, so that a partial block keeps the other defaults
            self.cube = {**self._CUBE, "orbitals": [], **self.cube}

    def validate(self, ctx: str) -> None:
        cube = self.cube
        if not isinstance(cube, dict):
            raise ConfigError(f"{ctx}: output.cube must be a mapping")
        unknown = set(cube) - set(self._CUBE)
        if unknown:
            raise ConfigError(f"{ctx}: output.cube has unknown key(s) {sorted(unknown)}. "
                              f"Valid keys: {sorted(self._CUBE)}")
        for key in ("density", "spin_density", "difference_density", "esp"):
            if not isinstance(cube[key], bool):
                raise ConfigError(f"{ctx}: output.cube.{key} must be true or false")
        for key, least in (("spacing", "> 0"), ("margin", ">= 0")):
            v = cube[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0 \
                    or (v == 0 and key == "spacing"):
                raise ConfigError(f"{ctx}: output.cube.{key} must be a number {least}; got {v!r}")
        if not isinstance(cube["orbitals"], list):
            raise ConfigError(f"{ctx}: output.cube.orbitals must be a list, e.g. [homo, lumo]")
        if cube["orbitals"]:
            from .properties.volumetric import parse_orbital

            for spec in cube["orbitals"]:
                parse_orbital(spec)


@dataclass
class RuntimeConfig:
    #: auto | on | off (a bare on/off arrives from YAML as a bool); --numba /
    #: --no-numba win over it (ADR 0013)
    numba: Any = "auto"
    #: output level when neither -v nor -q is given (0 quiet, 1 normal, 2+ verbose)
    verbosity: int = 1

    def validate(self, ctx: str) -> None:
        # YAML 1.1 reads a bare on/off as a boolean: 'numba: off' arrives as False
        if isinstance(self.numba, bool):
            self.numba = "on" if self.numba else "off"
        if self.numba not in ("auto", "on", "off"):
            raise ConfigError(f"{ctx}: runtime.numba must be auto, on or off")
        if isinstance(self.verbosity, bool) or not isinstance(self.verbosity, int) \
                or self.verbosity < 0:
            raise ConfigError(f"{ctx}: runtime.verbosity must be an integer >= 0")


@dataclass
class EmbeddingConfig:
    """Point-charge embedding (ADR 0010)."""

    #: File of point charges (``x y z q`` or ``label x y z q``), relative to the
    #: input file; None: no embedding. ``pyxany embed`` writes one.
    charges: Any = None
    units: str = "angstrom"
    #: Gaussian width of every charge, Bohr (always Bohr, whatever ``units``).
    sigma: float = 0.5
    #: Electrons within this distance (Angstrom) of a positive charge are
    #: reported; above ``spill_warn`` electrons a warning is printed.
    spill_radius: float = 1.0
    spill_warn: float = 0.1

    def validate(self, ctx: str) -> None:
        if self.charges is not None and not isinstance(self.charges, str):
            raise ConfigError(f"{ctx}: embedding.charges must be a file name")
        # same aliases as molecule.units
        if str(self.units).lower() in _ANGSTROM:
            self.units = "angstrom"
        elif str(self.units).lower() in _BOHR:
            self.units = "bohr"
        else:
            raise ConfigError(f"{ctx}: embedding.units must be angstrom or bohr; "
                              f"got {self.units!r}")
        if not (isinstance(self.sigma, (int, float)) and self.sigma > 0):
            raise ConfigError(f"{ctx}: embedding.sigma must be > 0 (Bohr)")
        if not (self.spill_radius > 0 and self.spill_warn >= 0):
            raise ConfigError(f"{ctx}: embedding.spill_radius must be > 0 and "
                              f"spill_warn >= 0")


@dataclass
class TransitionStateConfig:
    """Slater transition state (ADR 0006). Set exactly one of ``remove``/``excite``.

    ``remove: homo`` | ``remove: 5`` (1-based MO) | ``remove: {atom: 3, shell: 1s}``
    ``excite: {from: homo, to: lumo}``
    """

    remove: Any = None
    excite: Any = None
    spin: str = "alpha"
    electrons: float = 0.5

    @property
    def enabled(self) -> bool:
        return self.remove is not None or self.excite is not None

    def validate(self, ctx: str) -> None:
        if self.remove is not None and self.excite is not None:
            raise ConfigError(
                f"{ctx}: transition_state takes either 'remove' or 'excite', not both")
        if self.excite is not None and (not isinstance(self.excite, dict)
                                        or set(self.excite) != {"from", "to"}):
            raise ConfigError(f"{ctx}: transition_state.excite needs exactly 'from' and 'to'")
        if self.spin not in ("alpha", "beta"):
            raise ConfigError(f"{ctx}: transition_state.spin must be 'alpha' or 'beta'")
        if not (0.0 < float(self.electrons) <= 1.0):
            raise ConfigError(f"{ctx}: transition_state.electrons must be in (0, 1]")
        if self.enabled:
            from .scf.transition_state import parse_target

            try:
                for spec in ([self.remove] if self.remove is not None
                             else [self.excite["from"], self.excite["to"]]):
                    parse_target(spec)
            except ValueError as exc:
                raise ConfigError(f"{ctx}: {exc}") from None


#: keys that were renamed; using the old name is an error that says where it went
_MOVED = {
    ("grid", "pair_n_r"): "grid: {pair: {n_r: ...}}",
    ("grid", "pair_n_a"): "grid: {pair: {n_a: ...}}",
    ("basis", "nao_n_r"): "grid: {atom: {n_points: ...}}",
    ("grid", "one_centre"): "grid: {one_center: {n_r: ...}} (American spelling)",
}

def _check_field_types(section, name: str, ctx: str) -> None:
    """Reject a value whose type does not match the field's annotation.

    'smearing: abc' or 'mult: two' used to pass the validators and fail later
    with a TypeError, reported as a runtime error (exit 3) after the setup work
    (ADR 0012 P0). Fields annotated Any (modes such as 'auto') are left to
    their section's own validate().
    """
    for f in fields(section):
        value = getattr(section, f.name)
        kind = f.type if isinstance(f.type, str) else getattr(f.type, "__name__", "")
        if kind == "bool":
            ok = isinstance(value, bool)
        elif kind == "int":
            ok = isinstance(value, int) and not isinstance(value, bool)
        elif kind == "float":
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        elif kind == "str":
            ok = isinstance(value, str)
        else:
            continue
        if not ok:
            raise ConfigError(f"{ctx}: {name}.{f.name} must be {_KIND_NAMES[kind]}; "
                              f"got {value!r}")


_KIND_NAMES = {"bool": "true or false", "int": "an integer", "float": "a number",
               "str": "a string"}


#: keys removed because they were validated but never read (ADR 0013)
_REMOVED = {
    ("runtime", "mpi"): "MPI is chosen by the launcher: run under mpirun/mpiexec for "
                        "MPI; a run without it is serial. Delete the key.",
    ("passivation", "scheme"): "terminators are recognized from the .xyz labels and "
                               "passivation.species; the key did nothing. Delete it.",
    ("passivation", "basis"): "pseudo-hydrogen exponents are always derived from their "
                              "charge; the key did nothing. Delete it.",
    ("properties", "bde"): "no bond-dissociation code exists; compute it from separate "
                           "runs or with 'pyxany scan'. Delete the key.",
    ("properties", "esp"): "the electrostatic potential is written as a cube file: set "
                           "output: {cube: {esp: true}} (ADR 0019).",
}

#: sections renamed to American spelling
_RENAMED_SECTIONS = {"optimise": "optimize"}

_SECTIONS = {
    "molecule": MoleculeConfig,
    "passivation": PassivationConfig,
    "basis": BasisConfig,
    "grid": GridConfig,
    "scf": SCFConfig,
    "forces": ForcesConfig,
    "optimize": OptimizeConfig,
    "properties": PropertiesConfig,
    "output": OutputConfig,
    "runtime": RuntimeConfig,
    "transition_state": TransitionStateConfig,
    "embedding": EmbeddingConfig,
}


@dataclass
class Config:
    molecule: MoleculeConfig = field(default_factory=MoleculeConfig)
    passivation: PassivationConfig = field(default_factory=PassivationConfig)
    basis: BasisConfig = field(default_factory=BasisConfig)
    grid: GridConfig = field(default_factory=GridConfig)
    scf: SCFConfig = field(default_factory=SCFConfig)
    forces: ForcesConfig = field(default_factory=ForcesConfig)
    optimize: OptimizeConfig = field(default_factory=OptimizeConfig)
    properties: PropertiesConfig = field(default_factory=PropertiesConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    transition_state: TransitionStateConfig = field(default_factory=TransitionStateConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    #: Directory the YAML file lives in, used to resolve relative paths.
    source_dir: Path = field(default_factory=Path)

    @classmethod
    def from_dict(cls, raw: dict, ctx: str = "<config>", source_dir: Path | None = None):
        if not isinstance(raw, dict):
            raise ConfigError(f"{ctx}: the top level of the input file must be a mapping")
        for old, new in _RENAMED_SECTIONS.items():
            if old in raw:
                raise ConfigError(f"{ctx}: section '{old}' is now spelled '{new}'")
        unknown = set(raw) - set(_SECTIONS)
        if unknown:
            raise ConfigError(
                f"{ctx}: unknown top-level section(s) {sorted(unknown)}. "
                f"Valid sections: {', '.join(sorted(_SECTIONS))}"
            )
        kwargs = {}
        for name, klass in _SECTIONS.items():
            section = raw.get(name) or {}
            if not isinstance(section, dict):
                raise ConfigError(f"{ctx}: section '{name}' must be a mapping")
            for key in section:
                if (name, key) in _REMOVED:
                    raise ConfigError(f"{ctx}: '{name}.{key}' has been removed: "
                                      f"{_REMOVED[(name, key)]}")
                if (name, key) in _MOVED:
                    raise ConfigError(f"{ctx}: '{name}.{key}' has moved: write "
                                      f"{_MOVED[(name, key)]} instead")
            valid = {f.name for f in fields(klass)}
            bad = set(section) - valid
            if bad:
                raise ConfigError(
                    f"{ctx}: unknown key(s) {sorted(bad)} in section '{name}'. "
                    f"Valid keys: {', '.join(sorted(valid))}"
                )
            kwargs[name] = klass(**section)
        cfg = cls(**kwargs, source_dir=Path(source_dir or "."))
        cfg.validate(ctx)
        return cfg

    def validate(self, ctx: str = "<config>") -> None:
        for name in _SECTIONS:
            _check_field_types(getattr(self, name), name, ctx)
            getattr(self, name).validate(ctx)
        # Derived defaults are remembered as such, so that a later --set of
        # what they derive from (transition_state, molecule.name) re-derives
        # them instead of keeping the first value (ADR 0012 P0).
        if self.scf.max_iter is None or getattr(self, "_derived_max_iter", False):
            self.scf.max_iter = (DEFAULT_MAX_ITER_TS if self.transition_state.enabled
                                 else DEFAULT_MAX_ITER)
            self._derived_max_iter = True
        if self.transition_state.enabled and self.scf.smearing > 0:
            raise ConfigError(f"{ctx}: a transition state fixes occupations by hand; "
                              f"scf.smearing must be 0")
        if not self.output.prefix or getattr(self, "_derived_prefix", False):
            self.output.prefix = self.molecule.name
            self._derived_prefix = True

    def structure_path(self) -> Path:
        p = Path(self.molecule.structure)
        return p if p.is_absolute() else (self.source_dir / p)

    def to_dict(self) -> dict:
        out = {name: asdict(getattr(self, name)) for name in _SECTIONS}
        return out

    def apply_overrides(self, overrides: dict) -> None:
        """Apply ``{"scf.alpha": 0.75}`` style overrides in place."""
        if "scf.max_iter" in overrides:
            self._derived_max_iter = False
        if "output.prefix" in overrides:
            self._derived_prefix = False
        for dotted, value in overrides.items():
            section, _, key = dotted.partition(".")
            if section not in _SECTIONS or not key:
                raise ConfigError(
                    f"--set {dotted}: expected SECTION.KEY with SECTION "
                    f"one of {', '.join(sorted(_SECTIONS))}"
                )
            obj = getattr(self, section)
            key, _, sub = key.partition(".")
            # Only dataclass fields: hasattr() also let --set replace methods
            # such as scf.alpha_for (ADR 0012, P0).
            names = {f.name for f in fields(obj)}
            if key not in names:
                raise ConfigError(
                    f"--set {dotted}: '{section}' has no key '{key}'. "
                    f"Valid keys: {', '.join(sorted(names))}"
                )
            current = getattr(obj, key)
            if sub:
                if section == "scf" and key == "alpha" and isinstance(current, (int, float)) \
                        and not isinstance(current, bool):
                    # a uniform alpha becomes {default: old, element: new} (ADR 0011)
                    current = {"default": current}
                if not isinstance(current, dict):
                    # Silently dropping '.sub' made --set scf.alpha.O=0.73 change
                    # alpha for every element once alpha was a table name
                    # (ADR 0012, F13).
                    raise ConfigError(
                        f"--set {dotted}: {section}.{key} is {current!r}, not a mapping, "
                        f"so it has no sub-key '{sub}'"
                    )
                block = dict(current)
                if sub in block:
                    block[sub] = _coerce(block[sub], value, dotted)
                else:
                    # a new key has no type to coerce to: read it as YAML would
                    import yaml

                    block[sub] = yaml.safe_load(value) if isinstance(value, str) else value
                setattr(obj, key, block)
                continue
            setattr(obj, key, _coerce(current, value, dotted))
        self.validate("<overrides>")


def _coerce(current, value, dotted: str):
    """Convert a string override to the type of the existing value.

    Values are read as YAML would read them in the file, then validated like
    the file: ``--set grid.chunk_size=5000`` (default 'auto') and
    ``--set properties.overlap_population.pairs=[[0,1]]`` used to stay strings
    and failed, the latter only after the SCF (ADR 0012 P0). A setting whose
    current value is a free string (a name, a basis key) keeps the string.
    """
    if not isinstance(value, str):
        return value
    if current is None or isinstance(current, (list, dict)) or current == "auto":
        import yaml

        try:
            return yaml.safe_load(value)
        except yaml.YAMLError:
            return value
    if isinstance(current, bool):
        low = value.strip().lower()
        if low in ("true", "yes", "1", "on"):
            return True
        if low in ("false", "no", "0", "off"):
            return False
        raise ConfigError(f"--set {dotted}: expected a boolean, got {value!r}")
    for caster in (int, float) if not isinstance(current, str) else ():
        try:
            return caster(value)
        except ValueError:
            continue
    return value
