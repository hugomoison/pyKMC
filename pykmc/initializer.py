"""KMC Simulation Initialization Module.

This module contains the `Initializer` class, which takes a reference to a `KMC` object
and sets up its attributes necessary for running the simulation.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .kmc import KMC
from .log import LogKMC, LOGGING_CONFIG
from .system import System
from .neighbors_list import NeighborsList
from .atomic_environment import AtomicEnvironment
from .event_table import ReferenceEventTable
from .rate_constant import RateConstant
from .bias import DirectionBias, PointBias, TopoBias
from ase.data import chemical_symbols
import pickle


def _elements_from_pair_coeff(pair_coeff: str | None) -> list[str] | None:
    """Extract element symbols (in LAMMPS type order) from a pair_coeff string.

    e.g. ``"* * Ni_v6_2.0.eam Ni"`` -> ``["Ni"]``;
    ``"* * FeNiCr.eam Fe Ni Cr"`` -> ``["Fe", "Ni", "Cr"]``. Returns None when no
    element symbols can be parsed (e.g. an empty or MTP-style pair_coeff).
    """
    if not pair_coeff:
        return None
    elements = [tok for tok in str(pair_coeff).split() if tok in chemical_symbols]
    return elements or None


class Initializer:
    """Initializer for the KMC class.

    Parameters
    ----------
    kmc : KMC
        KMC object initialized based on its configuration.

    """

    def __init__(self, kmc: "KMC") -> None:
        self.kmc = kmc

    def initialize(self) -> None:
        """Initialize the entire KMC object before starting the simulation."""
        self.initialize_loggers()
        self.initialize_system()
        self.initialize_engine()
        self.initialize_neighbors_list()
        self.initialize_atomic_environments()
        self.initialize_rate_constant()
        self.initialize_reference_table()
        self._initialize_visited_environments()
        self.initialize_bias()

        self.kmc.loggers.new_line("log")
        self.kmc.loggers.info("log", "===========================")
        self.kmc.loggers.info("log", "= Starting KMC simulation =")
        self.kmc.loggers.info("log", "===========================")

        if self.kmc.config.control.restart_file is None:
            self.kmc.loggers.table_line_info_kmc(
                "output", 0, 0.0, 0.0, self.kmc.total_energy
            )
        else:
            self.kmc.loggers.info("log", ":=> Restarting")

    def initialize_loggers(self) -> None:
        """Initialize the loggers and create their files."""
        self.kmc.loggers = LogKMC(
            LOGGING_CONFIG, verbosity=self.kmc.config.control.verbosity
        )
        self.kmc.loggers.title("log")
        self.kmc.loggers.write_parameters("log", self.kmc.config)
        if self.kmc.config.control.restart_file is None:
            self.kmc.loggers.output_file_header(
                "output", disp_thr=self.kmc.config.control.disp_thr
            )
            self.kmc.loggers.events_file_header("events")

    def initialize_system(self) -> None:
        """Read and initialize the system from the intial configuration file."""
        self.kmc.loggers.info(
            "log",
            ":=> Reading initial configuration file : {}".format(
                self.kmc.config.control.initial_config
            ),
        )
        pair_coeff = getattr(self.kmc.config.lammps, "pair_coeff", None)
        self.kmc.system = System.create_from_file(
            self.kmc.config.control.initial_config,
            elements=_elements_from_pair_coeff(pair_coeff),
        )

    def initialize_engine(self) -> None:
        """Start and initialize the engine workers (local and group)."""
        system = self.kmc.system
        self.kmc.manager.broadcast("start")
        self.kmc.manager.broadcast("initialize_parameters")
        self.kmc.manager.broadcast(
            "initialize_system",
            types=system.types,
            positions=system.positions,
            cell=system.cell,
            pbc=system.pbc,
        )
        self.kmc.manager.broadcast("initialize_potential")
        self.kmc.manager.submit_group("start")
        self.kmc.manager.submit_group("initialize_parameters")
        self.kmc.manager.submit_group(
            "initialize_system",
            types=system.types,
            positions=system.positions,
            cell=system.cell,
            pbc=system.pbc,
        )
        self.kmc.manager.submit_group("initialize_potential")

    def initialize_neighbors_list(self) -> None:
        """Construct a new Neighbors List."""
        self.kmc.loggers.info("log", ":=> Constructing Neighbors Lists")
        self.kmc.neighbors_list = NeighborsList(
            self.kmc.system,
            self.kmc.config.atomicenvironment.rnei,
            self.kmc.config.atomicenvironment.rcut,
        )

    def initialize_atomic_environments(self) -> None:
        """Construct a new Atomic Environment."""
        self.kmc.loggers.info("log", ":=> Computing Atomic Environments")
        self.kmc.atomic_environment = AtomicEnvironment(
            self.kmc.config.atomicenvironment.style,
            self.kmc.neighbors_list.neighbors_list["rnei"],
            self.kmc.neighbors_list.neighbors_list["rcut"],
            self.kmc.config.atomicenvironment.neighbors_add,
            coordination_threshold=self.kmc.config.atomicenvironment.coordination_threshold,
            types=self.kmc.system.types,
            coloring_mode=self.kmc.config.atomicenvironment.atom_coloring_mode,
        )

    def initialize_rate_constant(self) -> None:
        """Initialize the rate constant shared by the event tables."""
        rateconstant = self.kmc.config.rateconstant
        self.kmc.rate_constant = RateConstant.create(
            rateconstant.style, T=rateconstant.T, config=rateconstant
        )
        self.kmc.rate_constant.setup(
            self.kmc.config, self.kmc.manager, self.kmc.system, self.kmc.loggers
        )

    def initialize_reference_table(self) -> None:
        """Initialize the Reference Event Table."""
        if self.kmc.config.control.reference_table is not None:
            self.kmc.loggers.info(
                "log",
                ":=> Reading Reference table file {}".format(
                    self.kmc.config.control.reference_table
                ),
            )
        else:
            self.kmc.loggers.info("log", ":=> Generate a empty reference table")
        self.kmc.reference_table = ReferenceEventTable(
            self.kmc.config,
            rate_constant=self.kmc.rate_constant,
            loggers=self.kmc.loggers,
        )

    def initialize_bias(self) -> None:
        """Instantiate the bias object from the config, or set it to None."""
        bc = self.kmc.config.bias
        if bc is None or not self.kmc.config.control.bias:
            self.kmc.bias = None
            return
        match bc.style:
            case "direction":
                self.kmc.bias = DirectionBias(
                    bc.direction,
                    bc.atom_indices,
                    bc.threshold,
                    mode=bc.mode,
                    bias_weight=bc.bias_weight,
                    pass_unlisted=bc.pass_unlisted,
                    require_center=bc.require_center,
                    thr_boost=bc.thr_boost,
                )
            case "point":
                self.kmc.bias = PointBias(
                    bc.target_point,
                    bc.atom_indices,
                    bc.threshold,
                    mode=bc.mode,
                    bias_weight=bc.bias_weight,
                    pass_unlisted=bc.pass_unlisted,
                    require_center=bc.require_center,
                    thr_boost=bc.thr_boost,
                )
            case "topo":
                self.kmc.bias = TopoBias(
                    bc.atom_source_idx,
                    self.kmc.atomic_environment,
                    atom_target_idx=bc.atom_target_idx,
                    direction=bc.direction,
                    threshold=bc.threshold,
                    mode=bc.mode,
                    bias_weight=bc.bias_weight,
                    pass_unlisted=bc.pass_unlisted,
                    thr_boost=bc.thr_boost,
                )

    def _initialize_visited_environments(self) -> None:
        """Initialize visited environment from file if specified, else initialize as {'crystal'}."""
        if self.kmc.config.control.visited_environments is not None:
            self.kmc.loggers.info(
                "log",
                ":=> Initiating visited environment from file {}".format(
                    self.kmc.config.control.visited_environments
                ),
            )
            try:
                with open(self.kmc.config.control.visited_environments, "rb") as file:
                    loaded_set_environments = pickle.load(file)
                self.kmc.visited_environments = loaded_set_environments
            except Exception as e:
                raise Exception("Can't read visited environment file.") from e
        else:
            self.kmc.visited_environments = set(["crystal"])
        if (
            self.kmc.config.control.visited_environments
            and not self.kmc.config.control.reference_table
        ):
            self.kmc.loggers.warning(
                "log",
                "Visited environments are read from file while no reference table was provided",
            )
