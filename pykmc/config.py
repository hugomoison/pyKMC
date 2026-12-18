"""Configuration models for PyKMC simulations.

This module defines Pydantic BaseModel classes to structure and validate
all input parameters required for running PyKMC simulations
"""

from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, Field, model_validator, ValidationError, field_validator
import configparser
from typing import Any, Literal


def parse_list(v):
    """Shared ``mode="before"`` step of the list-valued fields.

    ``"[a, b, c]"`` becomes ``["a", "b", "c"]`` (items stripped, empty items
    dropped) and ``"none"`` (any case) becomes ``None``. Pydantic then converts
    the items to the field's item type, e.g. ``"4"`` to ``4`` in a
    ``list[int]``. Any other value is returned unchanged, so each field decides
    what a string without brackets means.
    """
    if v is None or (isinstance(v, str) and v.strip().lower() == "none"):
        return None
    if isinstance(v, str):
        s = v.strip()
        if s.startswith("[") and s.endswith("]"):
            return [x.strip() for x in s[1:-1].split(",") if x.strip()]
    return v


class ControlConfig(BaseModel):
    """Core simulation control parameters."""

    initial_config: str = Field(
        default=...,
        description="File path for the initial atomic structure. This file should be parseable by `ase.io.read()` and contain atom types, positions, simulation cell, and periodic boundary conditions.",
    )

    trajectory_output: Optional[str] = Field(
        default="./trajkmc.xyz",
        description="File path where the simulation trajectory will be saved. The file should be writable by `ase.io.write` using `append=True `",
    )

    reference_table_output: Optional[str] = Field(
        default="./reference_table.pickle",
        description="File path where the reference table will be store in pickle format.",
    )

    visited_environments_output: Optional[str] = Field(
        default="./visited_environments.pickle",
        description="File path where the list of atomic environments that have been explored will be sore in pickle format.",
    )

    reference_table: Optional[str] = Field(
        default=None,
        description="Path to a reference table generated from a previous simulation.",
    )

    visited_environments: Optional[str] = Field(
        default=None,
        description="Path to a list of visited environment generated from a previous simulation.",
    )

    restart_file: Optional[str] = Field(
        default=None, description="File with restart informations."
    )

    reconstruction: Optional[bool] = Field(
        default=True,
        description="If at each KMC step we reconstruct generic events.\n NOT WORKING",
    )

    n_steps: int = Field(
        default=..., description="Total number of simulation steps to run.", gt=0
    )

    engine: Literal["lammps"] = Field(
        default=...,
        description="Which E/F Engine to use. Note : Only lammps is implemented.",
    )

    n_sessions: Optional[int] = Field(default=1, description="Number of Sessions")

    group_size: Optional[int] = Field(
        default=-1,
        description=(
            "Number of MPI worker ranks in the group communicator (replaces old global mode). "
            "-1 means all worker ranks."
        ),
    )

    engine_use_rank_0: Optional[bool] = Field(
        default=False, description="Deprecated : If use mpi rank 0 or not."
    )

    verbosity: Optional[int] = Field(
        default=1, description="Controls the level of detail in the simulation output."
    )

    disp_thr: Optional[float] = Field(
        default=0.05,
        description="Angstroms. Atoms displaced by more than this between two KMC steps are counted as moved in the output file.",
    )

    refine_thr: Optional[float] = Field(
        default=0.9999,
        description="Event constributing to this percent of ktot are refined.",
    )

    basin: Optional[bool] = Field(default=False, description="Basin mode")

    recycle: Optional[bool] = Field(
        default=False,
        description="Recycle non-perturbed events from the previous KMC step instead of re-searching them. Requires an [EventRecycling] section.",
    )

    bias: Optional[bool] = Field(
        default=False,
        description="Enable event selection bias. Requires a [Bias] section.",
    )

    max_physical_time: Optional[float] = Field(
        default=None,
        description="Maximum physical (simulated) time in ps. If set, the simulation stops once this value is reached. Defaults to None (no time limit).",
    )


class AtomicEnvironmentConfig(BaseModel):
    """Atomic environments parameters."""

    style: Literal[
        "cna",
        "graph",
        "cna/graph",
        "diamond/graph",
        "coordination",
        "coordination/graph",
    ] = Field(
        ...,
        description="Method used to characterize and assign an ID to an atom's local atomic environment. "
        "'coordination' classifies atoms based on nearest-neighbor count against a threshold. "
        "'coordination/graph' first filters by coordination, then computes graph IDs for non-crystal atoms.",
    )

    rnei: float = Field(
        ...,
        description="Radius cutoff (in Angstrom) for defining the first nearest neighbors of an atom. Atoms within this distance are considered direct neighbors.",
    )

    rcut: Optional[float] = Field(
        default=None,
        description="Radius cutoff (in Angstrom) for defining the local atomic environment.",
    )

    neighbors_add: Optional[int] = Field(
        default=0,
        description="When `style` is 'cna/graph', specifies the N-th shell of neighbors whose graph IDs should also be computed.",
    )

    coordination_threshold: Optional[int] = Field(
        default=None,
        description="When style is 'coordination' or 'coordination/graph', atoms with fewer neighbors "
        "(within rnei) than this value are classified as 'noncrystal'. Atoms with this many or more "
        "neighbors are classified as 'crystal'. Required when style is 'coordination' or 'coordination/graph'.",
    )

    @model_validator(mode="after")
    def validate_coordination_threshold(self) -> "AtomicEnvironmentConfig":
        """Ensure coordination_threshold is set when the style requires it."""
        if (
            self.style in ("coordination", "coordination/graph")
            and self.coordination_threshold is None
        ):
            raise ValueError(
                "coordination_threshold is required when style is '{}'. "
                "Set it in the [AtomicEnvironment] section of your INI file.".format(
                    self.style
                )
            )
        return self

    atom_coloring_mode: Literal["grey", "full"] = Field(
        default="full",
        description="Controls whether element types are used in environment matching. "
        "Defaults to 'full' (species-resolved). "
        "'grey': all atoms treated identically (grey alloy approximation). "
        "'full': element types used in graph hashing, PSR matching, and symmetry detection.",
    )


class EventSearchConfig(BaseModel):
    """Event search parameters."""

    style: Literal["partn"] = Field(..., description="Method used to find events.")
    nsearch: int = Field(
        ...,
        description="Number of event searches to perform per unique atomic environment.",
    )
    emax_event: float = Field(
        default=5.0,
        description="Maximum energy barrier (in eV) for an event to be added to the reference table.",
    )
    emin_event: float = Field(
        default=0.0,
        description="Minimum energy forward and backward barrier (in eV) for an event to be added to the reference table.",
    )
    backward_emin_event: float = Field(
        default=0.0,
        description="To be used with `energy_assymetry`.",
    )
    energy_asymmetry: int = Field(
        default=5,
        description="Prevent highly asymmetric event to be added to the reference table."
        "The con",
    )
    self_reverse_energy_thr: float = Field(
        default=0.25,
        description="An event with the same atomic environment ID at both ends is stored as its own backward event (one row) only if its forward and backward barriers differ by less than this value (in eV). Otherwise its backward event is stored as a second row.",
    )
    refined_minimum_delr_thr: float = Field(
        default=0.1,
        description="Refinement is accepted only if the central atom moves less than this distance between the current position and the refined minimum.",
    )
    refined_energy_thr: float = Field(
        default=0.05,
        description="Maximumallowed difference (in eV) between a reference event's initial barrier energy and its refined barrier energy.",
    )

    delr_thr: float = Field(
        default=0.5,
        description="delr threshold between one minima and the intial configuration to consider the event valid.",
    )

    active_volume: bool = Field(
        default=False,
        description="Run event searches and refinements in an active volume around the "
        "central atom instead of the full system. When True, `rmov` and `rbuff` are required.",
    )

    rmov: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Active volume: radius (in Angstrom) of the movable atoms around the central atom. "
        "Required when `active_volume` is True, ignored otherwise.",
    )

    rbuff: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Active volume: thickness (in Angstrom) of the fixed buffer around the movable atoms. "
        "The active volume radius is `rmov + rbuff`. Required when `active_volume` is True, ignored otherwise.",
    )

    @model_validator(mode="after")
    def check_active_volume_radii(self) -> "EventSearchConfig":
        """Ensure ``rmov`` and ``rbuff`` are set when ``active_volume`` is True."""
        if self.active_volume:
            missing = [
                name for name in ("rmov", "rbuff") if getattr(self, name) is None
            ]
            if missing:
                raise ValueError(
                    "[EventSearch] active_volume = True requires "
                    f"{' and '.join(missing)}."
                )
        return self


class PartnConfig(BaseModel):
    """pARTn parameters."""

    # Control
    verbosity: int = Field(default=2, description="pARTn verbosity")

    delr_thr: float = Field(
        default=0.1,
        description="Threshold at which an atom is considered to have moved. This threshold affects the npart parameter in the artn.out output.",
    )

    # Exploration
    zseed: int = Field(
        default=0,
        description="The value of zseed is used to seed the random number generator. If the value equals 0, a new radom seed gets geenrated. The exact zseed value of each research is written in file zseed.dat, which can be useful for debugging, or re-running exact same pARTn runs.",
    )

    # Initial push
    push_mode: Literal["list", "rad"] = Field(
        default="rad",
        description="Determines how the initial atomic displacement (push) is generated around the central atom "
        "of the currently explored environment:\n"
        "- **'list'**: The push is applied *only* to the central atom.\n"
        "- **'rad'**: The push is applied to *all atoms* within a specified radial distance (`push_dist_thr`) "
        "from the central atom.",
    )

    push_dist_thr: float = Field(
        default=1.0,
        description="If `push_mode` is **'rad'**, this defines the radial cutoff (in Angstrom) from the central atom "
        "within which all atoms receive an initial displacement.",
    )

    push_step_size: float = Field(
        default=0.4,
        description="Maximum size of a component in the initial displacement vector.",
    )

    ninit: int = Field(
        default=2,
        description="Specify the minimal number of pushes with the initial push vector.",
    )

    # Lanczos
    lanczos_min_size: int = Field(
        default=10,
        description="Enforce Lanczos to always do at least this number of iterations.",
    )

    lanczos_max_size: int = Field(
        default=20, description="Maximum number of Lanczos iterations."
    )

    lanczos_disp: float = Field(
        default=0.0005,
        description="Scaling factor for displacement during the Lanczos algorithm",
    )

    lanczos_eval_conv_thr: float = Field(
        default=0.001,
        description="Threshold for convergence of eigenvalue in Lanczos. Once convergence is reached, the Lanczos scheme exits.",
    )

    # Eigenvector push
    eigval_thr: float = Field(
        default=-0.01,
        description="Threshold for eigenvalue, which determines when to start following the eigenvector",
    )

    eigen_step_size: float = Field(
        default=0.2,
        description="The limit to the maximum size of the displacement with eigenvector.",
    )

    nsmooth: int = Field(
        default=3,
        description="Number of smoothing steps from initial displacement to eigenvector.",
    )

    neigen: int = Field(
        default=1,
        description="Number of pushes along the eignevector before starting a perpendicular relax.",
    )

    alpha_mix_cr: float = Field(
        default=0.2,
        description="This is the mixing coefficient used to create the push vector when the system enters into a convex region, i.e. when the negative curvature is lost. ",
        ge=0.0,
        le=1.0,
    )

    nnewchance: int = Field(
        default=0,
        description="Number of times a research is allowed to cross a convex region (without counting the starting convex region).",
    )

    # Perpendicular relaxation
    nperp: Optional[int] = Field(
        default=3, description="Control the perpendicular relaxation."
    )
    nperp_limitation: Optional[list[int]] = Field(
        default=[4, 8, 12, 16, -1],
        description="Limit of perpendicular relaxation steps for each ARTn step. More ARTn goes far from the basin more perpendicular relaxation are needed. This option allows the user to customize the number of perp relax. The value -1 means no limitation and -2 represent NULL.",
    )
    # Convergence
    forc_thr: float = Field(
        default=0.001,
        description="The configuration has converged to either a saddle point, or a minimum, when the sum of the parallel and perpendicular components of the atomic forces is lower than this value.",
    )

    convergence_property: Literal["maxval", "norm"] = Field(
        default="maxval",
        description="Specify how to test convergence of the forces. 'maxval': the convergence will be tested by MAXVAL( ABS( force ) ); 'norm' the convergence will be tested by NORM2( force ).",
    )

    nevalf_max: int = Field(
        default=9999,
        description="Stop an artn search before end when the number of force evaluations by the force engine is greater to nevalf_max",
    )

    # Final push

    push_over: float = Field(
        default=1.0,
        description="Factor that scales the displacement vector used to push the system from the saddle point towards a local energy minimum. "
        "\n"
        "$$ \\text{displacement} = \\text{push_factor} \\times v_0 \\times \\text{eigen_step_size} \\times \\text{push_over} \\times 0.8 $$"
        "\n",
    )

    # Lammps
    dmax: float = Field(
        default=6.0,
        description="dmax parameter used in fix ID all artn dmax value lammps command. should be higher than push_step_size.",
    )

    #################
    # Refinement part#
    #################

    r_nevalf_max: int = Field(
        default=300,
        description="Stop an artn refinement before end when the number of force evaluations by the force engine is greater to nevalf_max.",
    )

    # Max single refinement attempt
    r_max_attempts: int = Field(
        default=5,
        description="When adjusting the saddle energy and positions, in some rare cases partn has trouble finding the saddle point and goes back to the minium."
        "In that case, we do another attempt with a different seed.",
    )

    r_delr_sad_thr: float = Field(
        default=0.4,
        description="Acceptance threshold (in Angstrom) for a refined saddle point. "
        "A refinement run starts from the expected saddle position, and artn delr_sad "
        "measures how far the converged saddle has moved from that starting "
        "configuration. If delr_sad is strictly below this threshold "
        "(delr_sad < r_delr_sad_thr), the refined saddle stayed close to the expected "
        "saddle and is accepted; otherwise (e.g. the search fell back to the minimum), "
        "a new attempt is made, up to r_max_attempts.",
    )

    # Initial_push
    r_push_mode: Literal["list", "rad"] = Field(
        default="list",
        description="Determines how the initial atomic displacement (push) is generated around the central atom "
        "of the currently explored environment:\n"
        "- **'list'**: The push is applied *only* to the central atom.\n"
        "- **'rad'**: The push is applied to *all atoms* within a specified radial distance (`push_dist_thr`) "
        "from the central atom.",
    )

    r_push_dist_thr: float = Field(
        default=1.0,
        description="If `push_mode` is **'rad'**, this defines the radial cutoff (in Angstrom) from the central atom "
        "within which all atoms receive an initial displacement.",
    )

    r_push_step_size: float = Field(
        default=0.0001,
        description="Maximum size of a component in the initial displacement vector.",
    )

    r_ninit: int = Field(
        default=0,
        description="Refinement: Specify the minimal number of pushes with the initial push vector.",
    )

    # Lanczos
    r_lanczos_min_size: int = Field(
        default=20,
        description="Refinement: Enforce Lanczos to always do at least this number of iterations.",
    )

    r_lanczos_max_size: int = Field(
        default=50, description="Refinement: Maximum number of Lanczos iterations."
    )

    r_lanczos_disp: float = Field(
        default=0.0005,
        description="Refinement: Scaling factor for displacement during the Lanczos algorithm",
    )

    r_lanczos_eval_conv_thr: float = Field(
        default=0.001,
        description="Threshold for convergence of eigenvalue in Lanczos. Once convergence is reached, the Lanczos scheme exits.",
    )

    # Eigenvector push
    r_eigval_thr: float = Field(
        default=-0.01,
        description="Refinement: threshold for eigenvalue, which determines when to start following the eigenvector",
    )

    r_eigen_step_size: float = Field(
        default=0.005,
        description="Refinement: The limit to the maximum size of the displacement with eigenvector.",
    )

    r_nsmooth: int = Field(
        default=0,
        description="Refinement: Number of smoothing steps from initial displacement to eigenvector.",
    )

    r_neigen: int = Field(
        default=1,
        description="Refinement: Number of pushes along the eignevector before starting a perpendicular relax.",
    )

    r_alpha_mix_cr: float = Field(
        default=0.2,
        description="Refinement: This is the mixing coefficient used to create the push vector when the system enters into a convex region, i.e. when the negative curvature is lost. ",
        ge=0.0,
        le=1.0,
    )

    r_nnewchance: int = Field(
        default=0,
        description="Refinement: Number of times a research is allowed to cross a convex region (without counting the starting convex region).",
    )

    # Perpendicular relaxation
    r_nperp: Optional[int] = Field(
        default=3, description="Refinement: Control the perpendicular relaxation."
    )
    r_nperp_limitation: Optional[list[int]] = Field(
        default=[100],
        description="Refinement: Limit of perpendicular relaxation steps for each ARTn step. More ARTn goes far from the basin more perpendicular relaxation are needed. This option allows the user to customize the number of perp relax. The value -1 means no limitation and -2 represent NULL.",
    )

    # Convergence
    r_forc_thr: float = Field(
        default=0.001,
        description="Refinement: The configuration has converged to either a saddle point, or a minimum, when the sum of the parallel and perpendicular components of the atomic forces is lower than this value.",
    )

    # Lammps
    r_dmax: float = Field(
        default=1.0,
        description="Refinement: dmax parameter used in fix ID all artn dmax value lammps command. should be higher than push_step_size.",
    )

    # To deal with nperp None if only using nperp_limitation :
    @field_validator("nperp", "r_nperp", mode="before")
    @classmethod
    def parse_optional_int(cls, v):
        if v is None or (isinstance(v, str) and v.strip().lower() == "none"):
            return None
        return v

    # To deal with list
    @field_validator("nperp_limitation", "r_nperp_limitation", mode="before")
    @classmethod
    def parse_list_of_ints(cls, v):
        v = parse_list(v)
        if isinstance(v, str):  # also accepted without brackets: 4, 8, -1
            v = [x.strip() for x in v.strip("[]").split(",") if x.strip()]
        return v


# [RateConstant] keys of earlier HTST branches, refused by name (unknown keys are
# otherwise ignored).
_REMOVED_RATECONSTANT_KEYS = {
    "premin": "HTST: [RateConstant] premin is no longer supported: "
    "pre-minimisation was removed and Hessians use the geometries the search "
    "returns; delete the key.",
    "nu0_zone_radius": "HTST: [RateConstant] nu0_zone_radius is no longer supported: "
    "the frozen shell around rmov is two force cutoffs read from LAMMPS "
    "(rbuff overrides it); delete the key.",
    "require_one_negative_mode": "HTST: [RateConstant] require_one_negative_mode is "
    "no longer supported: exactly one negative saddle mode is always required; "
    "delete the key.",
    "nu0_min_THz": "HTST: [RateConstant] nu0_min_THz is no longer supported: "
    "there is no nu0 acceptance window; a nu0 outside 0.1-1000 THz is used and "
    "logged; delete the key.",
    "nu0_max_THz": "HTST: [RateConstant] nu0_max_THz is no longer supported: "
    "there is no nu0 acceptance window; a nu0 outside 0.1-1000 THz is used and "
    "logged; delete the key.",
    "free_radius": "HTST: [RateConstant] free_radius is now rmov; rename the key.",
    "shell_width": "HTST: [RateConstant] shell_width is now rbuff; rename the key.",
}


class RateConstantConfig(BaseModel):
    """Rate constant computation parameters."""

    style: Literal["constant", "htst"] = Field(
        default=...,
        description="Method used to compute the prefactor of the rate constant. "
        "'constant': k = k0 exp(-dE/(kb T)). "
        "'htst': k = nu0 exp(-dE/(kb T)) with a harmonic (Vineyard) nu0 per "
        "reference event from LAMMPS dynamical_matrix (needs the PHONON package); "
        "a reference event without a nu0 uses k0. See the HTST prefactors page.",
    )
    k0: float = Field(
        default=1.0,
        description="When `style` is set to **'constant'**, this value is used directly as the pre-exponential factor ($k_0$) "
        "\n"
        "$$ k = k_{0} \\exp\\left(-\\frac{\\Delta E}{k_{b}T}\\right) $$"
        "\n"
        "Under 'htst', k0 (ps^-1) is the prefactor of every reference event whose "
        "nu0 could not be computed; values above 1000 ps^-1 are refused.",
    )
    T: float = Field(
        default=300,
        description="Temperature (in Kelvin) used for computing rate constants.",
    )
    rmov: float = Field(
        default=8.0,
        gt=0.0,
        allow_inf_nan=False,
        description="'htst': radius (Angstrom) of the sphere of displaced atoms around "
        "the moving atom's saddle position. It is separate from [EventSearch] rmov: "
        "the Hessian region is the same with or without the active volume. "
        "Converge it on the events of your system before a long run.",
    )
    rbuff: Optional[float] = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description="'htst': thickness (Angstrom) of the frozen shell kept around "
        "the displaced sphere (separate from [EventSearch] rbuff); atoms beyond are "
        "left out. Default: two force cutoffs read from LAMMPS at startup.",
    )
    hessian_dir: Optional[str] = Field(
        default=None,
        description="'htst': directory for the Hessian scratch files (pykmc_htst_*, "
        "each deleted after its event). Default: the system temp directory (honours "
        "$TMPDIR). A relative path is taken from the run directory. Created if missing.",
    )
    fd_step: float = Field(
        default=0.01,
        gt=0.0,
        allow_inf_nan=False,
        description="'htst': finite-difference displacement (Angstrom) for "
        "dynamical_matrix. Do not go below 0.01 with tabulated EAM potentials.",
    )

    @model_validator(mode="before")
    @classmethod
    def reject_removed_keys(cls, data: Any) -> Any:
        """Refuse the keys and the style removed with the earlier HTST branches."""
        if not isinstance(data, dict):
            return data
        for key, text in _REMOVED_RATECONSTANT_KEYS.items():
            if key in data:
                raise ValueError(text)
        if str(data.get("style", "")).strip() == "rpa":
            raise ValueError(
                "HTST: [RateConstant] style = rpa is no longer supported: use "
                "style = htst (rpa computed the same Vineyard prefactor)."
            )
        return data

    @model_validator(mode="after")
    def check_htst_k0(self) -> "RateConstantConfig":
        """Refuse a k0 that is not positive, or given in Hz, under 'htst'."""
        if self.style == "htst" and not self.k0 > 0.0:
            raise ValueError(
                f"HTST: k0 = {self.k0:g} ps^-1 must be positive: under style = htst "
                "it is the prefactor of every event without a nu0."
            )
        if self.style == "htst" and self.k0 > 1000.0:
            raise ValueError(
                f"HTST: k0 = {self.k0:g} ps^-1 is above 1000 ps^-1. Under style = "
                "htst, k0 is in ps^-1 (not Hz) and is the prefactor of every event "
                "without a nu0; a typical value is 10 ps^-1 (1e13 Hz)."
            )
        return self


class PSRConfig(BaseModel):
    """Point set registration parameters."""

    style: Literal["ira"] = Field(
        default=...,
        description="Method used for the point set registration (shape matching) between reference events and atomic environment of an atom having the same atomic environement ID of the event. This method is also used to find atomic environment symmetries.",
    )

    matching_score_thr: float = Field(
        default=0.1,
        description="Maximum value of the matching score of the algorithm used.",
    )


class LammpsConfig(BaseModel):
    """Lammps parameters."""

    pair_style: str = Field(default=..., description="Lammps pair_style command.")
    pair_coeff: list[str] = Field(
        default=...,
        min_length=1,
        description="Lammps pair_coeff command. Several commands are written as a list, one pair_coeff command per element, in order; e.g. with pair_style = hybrid/overlay eam/alloy zbl 1.0 2.0: [* * eam/alloy ./Cu01.eam.alloy Cu, 1 1 zbl 29.0 29.0]. A value without brackets is one command, kept as written.",
    )
    min_style: Optional[str] = Field(
        default="cg", description="Lammps min_style command."
    )
    minimize: Optional[str] = Field(
        default="1.0e-6 1.0e-8 1000 1000",
        description="Lammps minimize command",
    )
    frz_min: Optional[str] = Field(
        default="1.0e-6 1.0e-8 10 10",
        description="Lammps minimize command with frozen core",
    )
    verbosity: Optional[int] = Field(
        default=None,
        description="LAMMPS log verbosity. None inherits control.verbosity. 0 disables log file.",
    )

    @field_validator("pair_coeff", mode="before")
    @classmethod
    def parse_pair_coeff(cls, v):
        v = parse_list(v)
        # Without brackets the value is one command, kept whole even if it
        # contains a comma (e.g. in a file name).
        return [v] if isinstance(v, str) else v


class IraConfig(BaseModel):
    """IRA parameters."""

    kmax_factor: float = Field(
        default=1.8,
        description="Multiplicative factor that needs to be larger than 1.0. Larger value increases the search space of the rotations.",
    )
    sym_thr: float = Field(
        default=0.01,
        description="Threshold in terms of the Hausdorff distance. If an operation returns a distance value beyond sym_thr, then SOFI will not consider that operation as a symmetry operation.",
    )


class ReconstructionConfig(BaseModel):
    """Reconstruction parameters."""

    push_fraction: float = Field(
        default=0.15,
        description="Fraction used to push the system from the saddle point toward each minimum during reconstruction.",
    )


class BasinConfig(BaseModel):
    """Basin parameters"""

    style: Literal["global", "global/reconstruction"] = Field(
        default="global", description="Basin style used."
    )

    energy_thr: float = Field(default=0.0, description="Energy threshold")


class EventRecyclingConfig(BaseModel):
    """Event recycling parameters. Required when control.recycle = True."""

    style: Literal["displacement"] = Field(
        ...,
        description=(
            "Method used to decide which events can be recycled. "
            "'displacement' = central atom moved less than movement_thr AND is "
            "farther than distance_thr from the executed event."
        ),
    )
    movement_thr: float = Field(
        default=0.02,
        description="Angstroms. Central atoms whose displacement from pre- to post-execution is below this are considered 'unmoved'.",
        gt=0.0,
    )
    distance_thr: float = Field(
        default=10.0,
        description="Angstroms. Candidate events whose central atom is farther than this (PBC-aware minimum-image) from the executed event's central atom pass the distance check.",
        gt=0.0,
    )


class RegionConfig(BaseModel):
    """Selects atoms by type, index, or geometric region (union semantics).

    Used for ``inactive_atoms`` and ``frozen_atoms`` config sections.
    The selection itself is done by :class:`pykmc.region.Region`.
    """

    region_type: Optional[Literal["sphere", "shell", "box", "plane"]] = Field(
        default=None, description="Shape of the geometric region."
    )
    center: Optional[list[float]] = Field(
        default=None,
        description="Fixed center [x, y, z] for sphere or shell regions. "
        "Mutually exclusive with center_atom.",
    )
    center_atom: Optional[int] = Field(
        default=None,
        ge=0,
        description="0-based index of the atom used as center for sphere or shell "
        "regions; the region follows that atom. Mutually exclusive with center.",
    )
    radius: Optional[float] = Field(
        default=None, description="Outer radius for sphere or shell regions."
    )
    inner_radius: Optional[float] = Field(
        default=None, description="Inner (hollow) radius for shell regions."
    )
    lo: Optional[list[float]] = Field(
        default=None, description="Lower corner [xlo, ylo, zlo] for box regions."
    )
    hi: Optional[list[float]] = Field(
        default=None, description="Upper corner [xhi, yhi, zhi] for box regions."
    )
    normal: Optional[Literal["x", "y", "z"]] = Field(
        default=None, description="Axis normal to the cutting plane."
    )
    threshold: Optional[float] = Field(
        default=None, description="Position along the normal axis defining the plane."
    )
    side: Literal["inside", "outside", "above", "below"] = Field(
        default="inside",
        description=(
            "Membership side: 'inside'/'outside' for sphere/shell/box, "
            "'above'/'below' for plane."
        ),
    )
    types: list[str] = Field(
        default_factory=list,
        description="Chemical symbols of atom types to select (e.g. ['Fe', 'O']).",
    )
    indices: list[int] = Field(
        default_factory=list,
        description="0-based atom indices to select.",
    )

    @model_validator(mode="before")
    @classmethod
    def collect_region_keys(cls, data: Any) -> Any:
        """Strip ``region_`` prefix from flat INI keys."""
        if not isinstance(data, dict):
            return data
        region_keys = {k: v for k, v in data.items() if k.startswith("region_")}
        if not region_keys:
            return data
        result = {k: v for k, v in data.items() if not k.startswith("region_")}
        for k, v in region_keys.items():
            field_name = k if k == "region_type" else k[len("region_") :]
            result[field_name] = v
        return result

    @field_validator("center", "lo", "hi", mode="before")
    @classmethod
    def parse_float3(cls, v):
        if isinstance(v, str):
            parts = v.split()
            if len(parts) != 3:
                raise ValueError(f"Expected exactly 3 values, got: {v!r}")
            return [float(x) for x in parts]
        return v

    @field_validator("types", mode="before")
    @classmethod
    def parse_types(cls, v):
        if isinstance(v, str):
            return [x.strip() for x in v.split() if x.strip()]
        return v

    @field_validator("indices", mode="before")
    @classmethod
    def parse_indices(cls, v):
        if isinstance(v, str):
            try:
                return [int(x.strip()) for x in v.split() if x.strip()]
            except ValueError:
                raise ValueError(f"Invalid list of integers for indices: {v!r}")
        return v

    @model_validator(mode="after")
    def check_fields(self) -> "RegionConfig":
        """Validate required fields per region_type."""
        if self.region_type is None:
            return self
        t = self.region_type
        if t in ("sphere", "shell"):
            if (self.center is None) == (self.center_atom is None):
                raise ValueError(
                    f"region_type='{t}' requires exactly one of region_center "
                    "and region_center_atom."
                )
            if self.radius is None:
                raise ValueError(f"region_type='{t}' requires region_radius.")
            if t == "shell" and self.inner_radius is None:
                raise ValueError("region_type='shell' requires region_inner_radius.")
            if self.side not in ("inside", "outside"):
                raise ValueError(
                    f"region_type='{t}' requires side 'inside' or 'outside'."
                )
        elif t == "box":
            if self.lo is None or self.hi is None:
                raise ValueError("region_type='box' requires region_lo and region_hi.")
            if len(self.lo) != 3 or len(self.hi) != 3:
                raise ValueError(
                    "region_lo and region_hi must each have exactly 3 values."
                )
            if self.side not in ("inside", "outside"):
                raise ValueError(
                    "region_type='box' requires side 'inside' or 'outside'."
                )
        elif t == "plane":
            if self.normal is None or self.threshold is None:
                raise ValueError(
                    "region_type='plane' requires region_normal and region_threshold."
                )
            if self.side not in ("above", "below"):
                raise ValueError(
                    "region_type='plane' requires side 'above' or 'below'."
                )
        return self


class BiasConfig(BaseModel):
    """Event selection bias parameters."""

    style: Literal["direction", "point", "topo"] = Field(
        default=...,
        description="Bias style: 'direction' (DirectionBias), 'point' (PointBias), or 'topo' (TopoBias).",
    )
    mode: Literal["filter", "boost"] = Field(
        default="filter",
        description=(
            "Selection mode. 'filter': rejection-loop removes non-accepted events. "
            "'boost': multiplies desired event rates by a dynamic factor so they fire "
            "with probability bias_weight, without blocking other events."
        ),
    )
    bias_weight: float = Field(
        default=0.5,
        description=(
            "Target probability in (0, 1) that a desired event is selected at each step. "
            "Only used in boost mode."
        ),
    )
    pass_unlisted: bool = Field(
        default=False,
        description=(
            "Whether atoms not in atom_indices pass through the bias predicate unchanged. "
            "False (default): non-listed atoms are rejected/undesired. "
            "True: non-listed atoms always pass; only valid in filter mode."
        ),
    )
    require_center: bool = Field(
        default=False,
        description=(
            "Whether only the central atom of an event is tested against the bias predicate. "
            "False (default): the predicate is satisfied by any atom of atom_indices found "
            "in the event neighbourhood. Only meaningful when atom_indices is set."
        ),
    )
    thr_boost: Optional[float] = Field(
        default=None,
        description=(
            "Barrier cutoff in eV above which a desired event is excluded from the boost, "
            "keeping its unmodified rate. None (default) disables the cutoff. "
            "Only used in boost mode."
        ),
    )
    direction: Optional[list[float]] = Field(
        default=None, description="Direction vector [x, y, z] for 'direction' bias."
    )
    target_point: Optional[list[float]] = Field(
        default=None, description="Target point [x, y, z] for 'point' bias."
    )
    atom_indices: Optional[list[int]] = Field(
        default=None, description="Global atom indices to bias. None means all atoms."
    )
    threshold: float = Field(
        default=0.0,
        description="Minimum projection onto the bias direction for acceptance.",
    )
    atom_source_idx: Optional[int] = Field(
        default=None,
        description=(
            "Atom index for 'topo' bias. The topology ID of this atom at initialisation "
            "is used as the source topology for the remainder of the simulation."
        ),
    )
    atom_target_idx: Optional[int] = Field(
        default=None,
        description=(
            "Atom index for 'topo' bias (two-index mode). The topology ID of this atom "
            "at initialisation is used as the target topology. When absent, direction mode "
            "is active and a direction vector must be provided."
        ),
    )

    @field_validator("direction", "target_point", mode="before")
    @classmethod
    def parse_float_list(cls, v):
        if v is None or isinstance(v, list):
            return v
        if isinstance(v, str):
            stripped = v.strip()
            if stripped.lower() == "none" or stripped == "":
                return None
            stripped = stripped.strip("[]")
            parts = [p for p in stripped.replace(",", " ").split() if p]
            try:
                return [float(x) for x in parts]
            except ValueError:
                raise ValueError(f"Invalid float list: {v!r}")
        return v

    @field_validator("atom_indices", mode="before")
    @classmethod
    def parse_int_list(cls, v):
        if v is None or isinstance(v, list):
            return v
        if isinstance(v, str):
            stripped = v.strip()
            if stripped.lower() == "none" or stripped == "":
                return None
            stripped = stripped.strip("[]")
            parts = [p for p in stripped.replace(",", " ").split() if p]
            try:
                return [int(x) for x in parts]
            except ValueError:
                raise ValueError(f"Invalid integer list: {v!r}")
        return v


class Config(BaseModel):
    """Config for the KMC simulations."""

    control: ControlConfig = Field(
        default_factory=ControlConfig, description="Core simulation control parameters."
    )

    atomicenvironment: AtomicEnvironmentConfig = Field(
        default_factory=AtomicEnvironmentConfig,
        description="Parameters defining the local atomic environments and the method used to define them.",
    )

    eventsearch: EventSearchConfig = Field(
        default_factory=EventSearchConfig,
        description="Parameter controling the event searches.",
    )

    psr: PSRConfig = Field(
        default=PSRConfig,
        description="Parameter controlling the point set registration algorithm.",
    )
    rateconstant: RateConstantConfig = Field(
        default_factory=RateConstantConfig,
        description="Parameters used to compute rate constants.",
    )

    lammps: Optional[LammpsConfig] = Field(
        default=None,
        description="LAMMPS-specific parameters. Required if engine == lammps.",
    )

    partn: Optional[PartnConfig] = Field(
        default=None, description="pARTn parameters controling the event searches"
    )

    ira: Optional[IraConfig] = Field(default=None, description="IRA parameters.")

    basin: Optional[BasinConfig] = Field(default=None, description="Basin parameters")

    reconstruction: ReconstructionConfig = Field(
        default_factory=ReconstructionConfig, description="Reconstruction parameters"
    )

    eventrecycling: Optional[EventRecyclingConfig] = Field(
        default=None,
        description="Event recycling parameters. Required when control.recycle = True.",
    )

    inactive_atoms: Optional[RegionConfig] = Field(
        default=None,
        description="Atoms on which no event search can be centered. "
        "Applies both at search time (central atom selection) and at result time "
        "(events whose forward or backward key atom, the atom that moves the most "
        "from the initial or the final state to the saddle, is inactive are discarded).",
    )

    frozen_atoms: Optional[RegionConfig] = Field(
        default=None,
        description="Atoms that cannot move during event search or refinement. "
        "Implemented via 'fix setforce 0.0 0.0 0.0' in LAMMPS wrapping fix artn.",
    )

    bias: Optional[BiasConfig] = Field(
        default=None, description="Event selection bias parameters."
    )

    @classmethod
    def from_ini_file(cls, ini_path: str) -> Config:
        """Load and validates simulation configuration from an INI file.

        Parses the INI file, ensuring all mandatory sections (e.g., `control`,
        `atomicenvironment`, etc.) are present. It then validates the parameters
        against the Pydantic `Config` model, providing clear error messages for
        missing or invalid entries.

        Parameters
        ----------
        ini_path : str
            The file path to the INI configuration file.

        Returns
        -------
        Config
            A validated `Config` instance containing all simulation parameters.

        Raises
        ------
        ValueError
            If the specified INI file does not exist or cannot be read.
        ValueError
        If the INI file has parsing errors, a mandatory section is missing,
        or Pydantic validation fails.

        """
        parser = configparser.ConfigParser()
        parser.optionxform = str
        parser.read(ini_path)

        config_dict: dict[str, dict[str, Any]] = {
            section.lower(): dict(parser.items(section))
            for section in parser.sections()
        }

        # Check sections required
        required_sections = [
            "control",
            "atomicenvironment",
            "eventsearch",
            "rateconstant",
            "psr",
        ]
        for sec in required_sections:
            if sec not in config_dict:
                raise ValueError(f"Section [{sec}] mandatory in the INI file.")

        try:
            return cls.model_validate(config_dict)
        except ValidationError as e:
            user_msg = format_pydantic_errors(e)
            raise ValueError(
                f"Error while reading configuration file :\n{user_msg}"
            ) from None

    @model_validator(mode="after")
    def validate_dependencies(self) -> Config:
        """Validate conditional dependencies between configuration sections or fields.

        Ensures that when a specific configuration option is chosen (e.g., a certain
        'engine' or 'style'), its dependent sections or parameters are also provided.

        Validation rules are defined as a dictionary:
            - Key: A tuple `(condition_field_path, condition_value)`
                - `condition_field_path` (str): Dot-separated path to the field that triggers the dependency (e.g., "control.engine").
                - `condition_value` (Any): The specific value of the `condition_field` that activates the dependency.
            - Value: A list of `required_field_paths` (str)
                - `required_field_paths`: Dot-separated paths to the fields or sections that become mandatory (e.g., "lammps").

        Returns
        -------
        Self
            The validated `Config` instance.

        Raises
        ------
        ValueError
            If a required section or parameter is missing based on the validation rules.

        """
        validation_rules = {
            ("control.engine", "lammps"): ["lammps"],
            ("eventsearch.style", "partn"): ["partn"],
            ("psr.style", "ira"): ["ira"],
            ("control.basin", True): ["basin"],
            ("control.recycle", True): ["eventrecycling"],
            ("control.bias", True): ["bias"],
        }

        for (field_path, condition_value), required_fields in validation_rules.items():
            actual_value = get_nested_attr(self, field_path)
            if actual_value is not None:  # check if it required
                if actual_value == condition_value:
                    missing_fields = [
                        f for f in required_fields if get_nested_attr(self, f) is None
                    ]
                    if missing_fields:
                        raise ValueError(
                            "The following section or/and parameters are required when {} is {} : {}".format(
                                field_path, condition_value, missing_fields
                            )
                        )
        return self

    @model_validator(mode="after")
    def check_event_search_active_volume(self) -> "Config":
        """The event search active volume radius ``rmov + rbuff`` must exceed ``rcut``."""
        es = self.eventsearch
        rcut = self.atomicenvironment.rcut
        if es.active_volume and rcut is not None and es.rmov + es.rbuff <= rcut:
            raise ValueError(
                "Active Volume radius (rmov + rbuff) is smaller than cutoff radius. "
                "Please increase rmov or rbuff, or decrease rcut"
            )
        return self

    @model_validator(mode="after")
    def set_lammps_verbosity_default(self) -> "Config":
        """Propagate control.verbosity to lammps.verbosity when not explicitly set."""
        if self.lammps is not None and self.lammps.verbosity is None:
            self.lammps.verbosity = self.control.verbosity
        return self


def get_nested_attr(obj: BaseModel, attr_path: str) -> Optional[Any]:
    """Retrieve a nested attribute from a Pydantic BaseModel.

    Parameters
    ----------
    obj : BaseModel
        The Pydantic BaseModel instance from which to retrieve the attribute.
    attr_path : str
        The dot-separated path to the nested attribute.

    Returns
    -------
    Optional[Any]
        The value of the nested attribute, or None if the attribute
        (or any part of its path) does not exist or is None.

    """
    for part in attr_path.split("."):
        if obj is None:
            return None
        obj = getattr(obj, part, None)
    return obj


def format_pydantic_errors(e: ValidationError) -> str:
    """Format Pydantic errors to be more readable.

    Parameters
    ----------
    e : ValidationError
        The pydantic error.

    Returns
    -------
    str
        Formatted error message.

    """
    messages = []
    for err in e.errors():
        # Find error informations
        location = ".".join(str(loc_part) for loc_part in err["loc"])
        msg = err.get("msg", "")
        typ = err.get("type", "")
        if "missing" in typ:
            # find section and field in error message
            parts = location.split(".")
            section = parts[0]
            field = parts[1]
            messages.append(f"Section '{section}' : field '{field}' is mandatory.")
        else:
            # brut error
            messages.append(f"{location} : {msg}")
    return "\n".join(messages)
