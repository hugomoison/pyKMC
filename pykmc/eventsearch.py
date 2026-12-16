"""Module implementing the EventSearch class that deals with the event search procedure."""

from .config import Config
from .result import EventSearchOutput
from .system import System
from .manager import Manager
from .log import LogKMC
from .utils.geometry import translate
from .rng import draw_seed
import numpy as np


class EventSearch:
    """Perform event searches and manage results.

    Parameters
    ----------
    config : Config
        The configuration of the simulation.
    system : System
        The atomic system.
    manager : Manager
        Manager that dispatches the searches to the workers.
    loggers : LogKMC
        The KMC simulation loggers.
    rng : np.random.Generator, optional
        Generator used to draw the seed of each search. A fresh unseeded one
        is used if None.

    """

    def __init__(
        self,
        config: Config,
        system: System,
        manager: Manager,
        loggers: LogKMC,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.config = config
        self.system = system
        self.manager = manager
        self.loggers = loggers
        self.rng = rng if rng is not None else np.random.default_rng()
        self.results = None

    def execute(self, central_atom_research_list: list[int]) -> None:
        """Execute an event search for each central atom in the central_atom_research_list list.

        It stores the results of the event searches in self.results

        Parameters
        ----------
        central_atom_research_list : list[int]
            list of central atom around which we will perform the event search.

        """
        self.results = []
        self.loggers.info(
            "log",
            "\t :=> Searching {} reference events".format(
                len(central_atom_research_list)
            ),
        )
        if self.config.eventsearch.active_volume:
            futures = [
                self.manager.partn_search(
                    config=self.config,
                    central_atom_idx=atom,
                    positions=self.system.positions.copy(),
                    cell=self.system.cell.copy(),
                    types=self.system.types.copy(),
                    rmov=self.config.eventsearch.rmov,
                    rbuff=self.config.eventsearch.rbuff,
                    zseed=draw_seed(self.rng),
                )
                for atom in central_atom_research_list
            ]
        else:
            futures = [
                self.manager.partn_search(
                    config=self.config,
                    central_atom_idx=atom,
                    positions=self.system.positions.copy(),
                    types=self.system.types.copy(),
                    zseed=draw_seed(self.rng),
                )
                for atom in central_atom_research_list
            ]
        for f in futures:
            self.results.append(f.result())

            self.loggers.progress_bar(
                "progress", len(self.results), len(central_atom_research_list)
            )
        # self.results = [f.result() for f in futures]

        # for i, at_idx in enumerate(central_atom_research_list):
        #    event_search_output = self.engine.search_event(self.system, at_idx)
        #    self.results.append(event_search_output)
        #    self.loggers.progress_bar(
        #        "progress", i + 1, len(central_atom_research_list)
        #    )

    def _center_event_positions(
        self, event_search_output: EventSearchOutput
    ) -> EventSearchOutput:
        """Translate positions of the events so that the atom that move the most during the event is at the center of the simulation box.

        It is used to that when we store positions in the reference table around the atom that move the most we don't have periodic bound problems.

        Parameters
        ----------
        event_search_output : EventSearchOutput
            The dataclass countaining the event search outputs.

        Returns
        -------
        EventSearchOutput
            The dataclass countaining the event search outputs with translated positions.

        """
        # Translate atoms so that the atom that moves the most is at the center of the cell at start event, prevent pbc problem with psr
        cell = self.system.cell
        ax, ay, az = cell[0][0], cell[1][1], cell[2][2]
        # displacement
        move_atom_idx = event_search_output.move1_atom_index
        dx, dy, dz = (
            ax / 2 - event_search_output.min1_positions[move_atom_idx][0],
            ay / 2 - event_search_output.min1_positions[move_atom_idx][1],
            az / 2 - event_search_output.min1_positions[move_atom_idx][2],
        )
        displacement = np.array([dx, dy, dz])
        event_search_output.min1_positions = translate(
            event_search_output.min1_positions, displacement, cell
        )
        event_search_output.saddle_positions = translate(
            event_search_output.saddle_positions, displacement, cell
        )
        event_search_output.min2_positions = translate(
            event_search_output.min2_positions, displacement, cell
        )
        event_search_output.cell = cell
        return event_search_output

    def get_successes_results(self) -> list[EventSearchOutput]:
        """Return a list of only successful event searches.

        Returns
        -------
        list[EventSearchOutput]
            List of successful event searches.

        """
        return [
            self._center_event_positions(e.ok_value())
            for e in self.results
            if e.is_ok()
        ]
