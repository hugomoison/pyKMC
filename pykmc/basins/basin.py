"""Basin exploration and exit event selection from a KMC state."""

from .exploration import BasinGenericEventExplorer
from .connectivity import BasinStatesConnectivity
from .selection import FPTASelector
from dataclasses import dataclass
from pykmc import (
    System,
    Config,
    NeighborsList,
    AtomicEnvironment,
    PointSetRegistration,
    Reconstruction,
    ReferenceEventTable,
)
from typing import Optional
from ..utils import geometry
from ..log import LogKMC
from ..manager import Manager
from ..rate_constant import RateConstant, RateRequest
from ..rng import draw_seed
import numpy as np
from scipy.spatial import cKDTree
from pykmc.result import Ok, BasinOutput, ErrorInfo, Result

# TODO: StateDate is here to handle state informations, when State Object will be creates, need to remove
# TODO: For the moment Basin uses EnergyThresholdDetector, BasinGenericEventExplorer, FPTASelector, need to deal with possible multiple implementation with builder.
# TODO: Think about parallized exploration
# TODO: Could think of refining transient -> absorbing event when exploring
# TODO : Exit if state 0 leads to all absorbing states because all unknown environments, here FTPA fails but because only have 1 transient state (0), should be a different ERROR.TYPE
# TODO should also check if we apply same event to different central atoms but same saddle position meaning that it s a duplicate event, so remove.


@dataclass
class StateData:
    """State of a basin: system, atomic environment and neighbors list."""

    system: Optional[System]
    environment: Optional[AtomicEnvironment]
    neighbors_list: Optional[NeighborsList]
    transient: bool = False
    visited: bool = False

    def release_heavy_objects(self) -> None:
        """Release heavy objects."""
        self.neighbors_list = None
        self.environment = None

    def ensure_full_state(self, config: Config) -> None:
        """Build the neighbors list and atomic environment if they are missing."""
        if self.system is not None:
            if self.neighbors_list is None:
                self.neighbors_list = NeighborsList(
                    self.system,
                    config.atomicenvironment.rnei,
                    config.atomicenvironment.rcut,
                )
            if self.environment is None:
                self.environment = AtomicEnvironment(
                    config.atomicenvironment.style,
                    self.neighbors_list.neighbors_list["rnei"],
                    self.neighbors_list.neighbors_list["rcut"],
                    config.atomicenvironment.neighbors_add,
                    coordination_threshold=config.atomicenvironment.coordination_threshold,
                    types=self.system.types,
                    coloring_mode=config.atomicenvironment.atom_coloring_mode,
                )


class BasinsGenericEvents:
    """Basin exploration with generic events and exit event selection."""

    def __init__(
        self,
        config: Config,
        reference_table: ReferenceEventTable,
        known_environments: set[str],
        manager: Manager,
        rate_constant: RateConstant,
        loggers: LogKMC = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.config = config  # Config object with basins parameters
        # random generator for exit selection and refinement seeds
        self.rng = rng if rng is not None else np.random.default_rng()
        self.explorer = None  # object to explore a state in the basin
        self.reference_table = reference_table  # Object with reference generic events
        self.manager = manager  # object to do external task (minimize, refine)
        self.rate_constant = rate_constant  # rate constant of refined events
        self.loggers = loggers  # simulation loggers, nothing is logged if None

        self.connectivity_table = None  # Dataframe of basin connexion state
        self.selected_event = None  # The selected event after basin exploration
        self.current_state = None  # Current state where we're at
        self.states_to_explore = None  # List of state to explore
        self.explored_states = None  # List of state that we already explored
        self.states: dict[int, StateData] = {}  # Dictionnary of StateDate
        self.known_environments = known_environments
        self.absorbing_saddle_positions: dict[tuple[int, int], np.ndarray] = {}

    def detection(self, params: dict) -> bool:
        """Detect a basin with the detector."""
        return self.detector.detection(**params)

    def execute(self, system: System) -> Result[BasinOutput, ErrorInfo]:
        """Explore the basin from ``system`` and select an exit event.

        The first state of the basin is assumed to be transient.
        """
        # initialize the basin
        self._initialize(system)
        # explore the basin
        result = self.construct_connexion_table()
        if not result.is_ok():
            return result
        # reorder states index
        mapping = self.connectivity_table.reorder_states_index()
        self.states = {mapping[old]: val for old, val in self.states.items()}
        # Refine absorbing states
        result = self.refine_absorbing(system)
        if not result.is_ok():
            return result
        # apply selector algorithm to find t_exit and exit_state
        result = self.selector.select_from_connectivity(self.connectivity_table)
        if not result.is_ok():
            return result
        # Construct output KMC needs
        t_exit = result.ok_value().t_exit
        exit_state = result.ok_value().exit_state

        from_state, event_idx, central_atom, sym_idx, is_transient = (
            self.connectivity_table.get_transition_to_state(target_state=exit_state)
        )
        # Ensure from_state is state are full
        self.states[from_state].ensure_full_state(self.config)

        neighbors = self.states[from_state].neighbors_list.get_neighbors(
            "rcut", central_atom
        )
        return Ok(
            BasinOutput(
                initial_system_positions=self.states[from_state].system.positions,
                central_atom=central_atom,
                saddle_positions=self.absorbing_saddle_positions[
                    (from_state, exit_state)
                ],
                final_positions=self.states[exit_state].system.positions[neighbors],
                neighbors=neighbors,
                energy_barrier=self.connectivity_table.df[
                    (self.connectivity_table.df["state"] == from_state)
                    & (self.connectivity_table.df["state_connexion"] == exit_state)
                ].iloc[0]["dE_forward"],
                k_tot=self.connectivity_table.df.loc[
                    self.connectivity_table.df["transient"].eq(False), "k_forward"
                ].sum(),
                t_exit=t_exit,
                exit_state=exit_state,
                from_state=from_state,
                num_reference_event=event_idx,
            )
        )

    def _initialize(self, system: System) -> None:
        """Initialize the basin from its first state (always state 0)."""
        self.current_state = 0
        self.states_to_explore = [0]
        self.explored_states = []
        self.connectivity_table = BasinStatesConnectivity()
        self.explorer = BasinGenericEventExplorer(
            config=self.config, reference_table=self.reference_table
        )
        self.selector = FPTASelector(rng=self.rng)
        new_system = System(
            positions=system.positions.copy(),
            types=system.types.copy(),
            cell=system.cell.copy(),
            pbc=system.pbc.copy(),
            index=np.arange(len(system.types)),
        )
        self._add_state(
            state_index=0, system=new_system
        )  # add current state 0 to self.states

    def construct_connexion_table(self) -> Result[None, ErrorInfo]:
        """Explore the basin and build the connectivity table."""
        # Loop over state to explore
        while len(self.states_to_explore) != 0:
            # next state to explore :
            to_explore = self.states_to_explore[0]

            if (
                to_explore not in self.states
            ):  # always true except at the start (to_explore = 0)
                # We need to create the state
                # find a state and an event from which we go to the state that we want to create
                from_state, event_idx, central_atom, sym_idx, is_transient = (
                    self.connectivity_table.get_transition_to_state(
                        target_state=to_explore
                    )
                )

                # Create new system by applying (reconstruction) the generic event to the from_state
                result = self.system_from_state(
                    from_state, event_idx, central_atom, sym_idx
                )
                if not result.is_ok():
                    return result
                new_system = result.ok_value()

                # Check if it is a new_system or already in states
                is_new_state = self.is_new_state(new_system)
                if is_new_state != -1:  # It already exists
                    # update table
                    self.connectivity_table.change_state_index(
                        current_index=to_explore, new_index=is_new_state
                    )
                    self.explored_states.append(to_explore)
                    self.states_to_explore.remove(to_explore)

                    # Cleaning
                    self.states[from_state].release_heavy_objects()
                    continue  # Skip the rest

                # add state
                self._add_state(
                    state_index=to_explore, system=new_system, transient=is_transient
                )

                # ENSURE FULL STATE TO EXPLORE
                self.states[to_explore].ensure_full_state(self.config)
                # Check if unknown atomic environments
                if self.is_states_has_unknown_environments(self.states[to_explore]):
                    # We consider that this state is an absorbing one because we need to search new events (in main KMC loop)
                    # Need to update the connectivity table
                    self.connectivity_table.change_state_to_absorbing(to_explore)
                    self.states[to_explore].transient = False
                    is_transient = False

                if not is_transient:
                    self.states_to_explore.remove(to_explore)
                    self.explored_states.append(to_explore)

                    # Cleaning
                    self.states[from_state].release_heavy_objects()
                    self.states[to_explore].release_heavy_objects()

                    continue  # We dont explore/skip the rest

                # Release heavy objet memory
                self.states[from_state].release_heavy_objects()

            # Explore state
            self.current_state = to_explore
            last_state_connectivity = self.get_last_state_index()

            # Ensure full state to explore
            self.states[to_explore].ensure_full_state(self.config)
            self.explorer.explore(
                state=self.states[to_explore],
                state_index=self.current_state,
                start_index=last_state_connectivity,
            )

            # to_explore has been explored :
            self.states_to_explore.remove(to_explore)
            self.explored_states.append(to_explore)

            # Merge state connectivity table to basin connectivity table
            self.connectivity_table.merge(self.explorer.connectivity_table)
            # Clrean explorer connectivity table
            self.explorer.clear()
            self.update_to_explore()
            # Clean heaby state object :
            self.states[to_explore].release_heavy_objects()

        return Ok(None)

    def select_event(self) -> None:
        """Select the exit event with the selector algorithm."""
        pass

    def get_last_state_index(self) -> int:
        """Return the index of the next new state."""
        if self.current_state == 0:  # connextion table is empty
            new_state_connexion = 1
        else:  # last state connexion +1
            new_state_connexion = int(
                self.connectivity_table.get_table()["state_connexion"].iloc[-1] + 1
            )
        return new_state_connexion

    def update_to_explore(self) -> None:
        """Update the list of states left to explore."""
        # Find all state index in the connexion table :
        unique_states = set(self.connectivity_table.get_table()["state"]).union(
            set(self.connectivity_table.get_table()["state_connexion"])
        )
        self.states_to_explore = list(
            unique_states.difference(set(self.explored_states))
        )

    def system_from_state(
        self, from_state: int, event_idx: int, central_atom: int, sym_idx: int
    ) -> Result[System, ErrorInfo]:
        """Apply a generic event to a state to build the new state."""
        ref_event = self.reference_table.table[
            self.reference_table.table["idx_ref"] == event_idx
        ]  # event where event_idx == idx_ref
        if ref_event.empty:
            raise ValueError(f"idx_ref={event_idx} not found in reference table")
        ref_event = ref_event.iloc[0].copy()
        #        ref_event = self.reference_table.table.iloc[event_idx].copy()

        # supposed_initial_positions = ref_event["initial_positions"].copy()
        # supposed_final_positions = ref_event["final_positions"].copy()
        # saddle_positions = ref_event['saddle_positions'].copy()

        supposed_initial_positions = np.array(ref_event["initial_positions"], copy=True)
        supposed_final_positions = np.array(ref_event["final_positions"], copy=True)
        saddle_positions = np.array(ref_event["saddle_positions"], copy=True)

        # Apply the generic event to the current state

        # ENSURE FULL STATE FOR FROM STATE
        self.states[from_state].ensure_full_state(self.config)

        # We start from the from_state
        new_system = System(
            positions=self.states[from_state].system.positions.copy(),
            types=self.states[from_state].system.types,
            cell=self.states[from_state].system.cell,
            pbc=True,
            index=np.arange(len(self.states[from_state].system.types)),
        )
        # new_system = copy.deepcopy(self.states[from_state].system)

        # Apply PSR between event initial position and environment positions of the central_atoms

        # TODO: duplicated in refine_absorbing() below and in Refinement.refine_single().
        # Extract into a shared method once basin.py calls Refinement directly instead
        # of re-implementing this preprocessing.
        # Build the point clouds PointSetRegistration needs: local neighborhood of
        # central_atom in new_system (coords1/typ1) against the reference event's
        # initial positions (coords2/typ2)
        neighbor_list = self.states[from_state].neighbors_list.get_neighbors(
            "rcut", central_atom
        )
        coords1 = new_system.positions[neighbor_list]
        coords2 = ref_event.at["initial_positions"]

        if self.config.atomicenvironment.atom_coloring_mode == "full":
            typ1 = list(np.array(new_system.types)[neighbor_list])
            typ2 = list(ref_event.at["types"])
        else:
            # Grey alloy: all atoms treated identically -> species-blind IRA
            # matching (a single shared dummy label, sized per structure).
            typ1 = ["X"] * len(coords1)
            typ2 = ["X"] * len(coords2)

        # unwrap around the central atom (minimum-image convention, valid for
        # orthorhombic and triclinic cells alike)
        coords1 = geometry.unwrap_relative_to(
            coords1, new_system.positions[central_atom], new_system.cell
        )

        result = PointSetRegistration.create(
            self.config.psr.style, config=self.config.ira
        ).match_and_check(
            len(coords1),
            typ1,
            coords1,
            len(coords2),
            typ2,
            coords2,
            self.config.psr.matching_score_thr,
            candidate1=int(np.where(np.asarray(neighbor_list) == central_atom)[0][0]),
            candidate2=int(ref_event.at["move_atom_idx"]),
        )
        if not result.is_ok():  # PSR Err or matching score not valid
            return result
        else:
            psr_output = result.ok_value()  # get psr results

        # Apply PSR to generic event to move

        # Apply symmetry matrix if sym != 0
        # Symmetries are applied to displacements, as in refinement.py: a
        # displacement does not depend on the origin, and the initial
        # positions are invariant under the symmetry, so they stay unchanged.
        if sym_idx != 0:
            sym_matrix = ref_event["sym_matrix"][sym_idx]
            sym_perm = ref_event["sym_perm"][sym_idx]
            new_displacement_saddle = geometry.transform_positions(
                saddle_positions - supposed_initial_positions, sym_matrix, 0, sym_perm
            )
            new_displacement_final = geometry.transform_positions(
                supposed_final_positions - supposed_initial_positions,
                sym_matrix,
                0,
                sym_perm,
            )
            saddle_positions = supposed_initial_positions + new_displacement_saddle
            supposed_final_positions = (
                supposed_initial_positions + new_displacement_final
            )
        supposed_initial_positions = geometry.transform_positions(
            supposed_initial_positions,
            psr_output.rotation_matrix,
            psr_output.translation_matrix,
            psr_output.permutation_matrix,
        )
        saddle_positions = geometry.transform_positions(
            saddle_positions,
            psr_output.rotation_matrix,
            psr_output.translation_matrix,
            psr_output.permutation_matrix,
        )
        supposed_final_positions = geometry.transform_positions(
            supposed_final_positions,
            psr_output.rotation_matrix,
            psr_output.translation_matrix,
            psr_output.permutation_matrix,
        )

        # Move system do saddle positions
        neighbors = self.states[from_state].neighbors_list.get_neighbors(
            "rcut", central_atom
        )

        if self.config.basin.style == "global":
            new_system.update_positions(supposed_final_positions, atom_idx=neighbors)
            min2_pos, _ = self.manager.group_minimize_with_results(
                config=self.config, positions=new_system.positions.copy()
            )
            new_system.update_positions(min2_pos)

        elif self.config.basin.style == "global/reconstruction":
            new_system.update_positions(saddle_positions, atom_idx=neighbors)

            # Reconstruct the event
            # future = self.manager.minimize_with_results(self.config, positions=new_system.positions)
            # min_pos, _ = future.result()

            result = Reconstruction(self.config, self.manager).reconstruct(
                supposed_initial_positions,
                supposed_final_positions,
                new_system.positions,
                new_system.cell,
                self.config.psr.matching_score_thr,
                neighbors,
            )
            if not result.is_ok():
                return result
            new_system.update_positions(result.ok_value().min2_positions)

        else:
            raise ValueError(f"Unknown {self.config.basin.style} style parameter.")

        return Ok(new_system)

    def refine_absorbing(self, system: System) -> Result[None, ErrorInfo]:
        """Refine the energy barrier and rate of the transient to absorbing events."""
        # compute the energy of the state
        # for all row in connectivity table where we need to refine
        futures_context = {}  # idx → { "min": f_min, "saddle": f_sad }
        for idx, row in self.connectivity_table.df.iterrows():
            if not row["transient"]:  # need to refine
                # tmp_system = copy.deepcopy(self.states[row["state"]].system)
                tmp_system = System(
                    positions=self.states[row["state"]].system.positions.copy(),
                    types=self.states[row["state"]].system.types,
                    cell=self.states[row["state"]].system.cell,
                    pbc=True,
                    index=np.arange(len(self.states[row["state"]].system.types)),
                )
                # get tmp_system energy
                future1 = self.manager.get_total_energy(
                    positions=tmp_system.positions.copy()
                )  # Send copy not reference
                # move to generic saddle positions
                ref_event = self.reference_table.table[
                    self.reference_table.table["idx_ref"] == row["event_connexion"]
                ]
                if ref_event.empty:
                    raise ValueError(
                        f"idx_ref={row['event_connexion']} not found in reference table"
                    )
                ref_event = ref_event.iloc[0].copy()
                # ref_event = self.reference_table.table.iloc[row["event_connexion"]].copy()
                saddle_positions = ref_event["saddle_positions"].copy()
                # Apply PSR between event initial position and environment positions of the central_atoms

                # ENSURE "STATE" FULL
                self.states[row["state"]].ensure_full_state(self.config)

                # TODO: duplicated in system_from_state() above and in
                # Refinement.refine_single(). Extract into a shared method once
                # basin.py calls Refinement directly instead of re-implementing
                # this preprocessing.
                # Build the point clouds PointSetRegistration needs: local neighborhood
                # of central_atom in tmp_system (coords1/typ1) against the reference
                # event's initial positions (coords2/typ2)
                neighbor_list = self.states[row["state"]].neighbors_list.get_neighbors(
                    "rcut", row["central_atom"]
                )
                coords1 = tmp_system.positions[neighbor_list]
                coords2 = ref_event.at["initial_positions"]

                if self.config.atomicenvironment.atom_coloring_mode == "full":
                    typ1 = list(np.array(tmp_system.types)[neighbor_list])
                    typ2 = list(ref_event.at["types"])
                else:
                    # Grey alloy: all atoms treated identically -> species-blind IRA
                    # matching (a single shared dummy label, sized per structure).
                    typ1 = ["X"] * len(coords1)
                    typ2 = ["X"] * len(coords2)

                # unwrap around the central atom (minimum-image convention, valid
                # for orthorhombic and triclinic cells alike)
                coords1 = geometry.unwrap_relative_to(
                    coords1, tmp_system.positions[row["central_atom"]], tmp_system.cell
                )

                result = PointSetRegistration.create(
                    self.config.psr.style, config=self.config.ira
                ).match_and_check(
                    len(coords1),
                    typ1,
                    coords1,
                    len(coords2),
                    typ2,
                    coords2,
                    self.config.psr.matching_score_thr,
                    candidate1=int(
                        np.where(np.asarray(neighbor_list) == row["central_atom"])[0][0]
                    ),
                    candidate2=int(ref_event.at["move_atom_idx"]),
                )
                if not result.is_ok():  # PSR Err or matching score not valid
                    return result
                else:
                    psr_output = result.ok_value()  # get psr results

                # Apply symmetry matrix if sym != 0
                # Symmetry is applied to the displacement, as in refinement.py
                if row["sym"] != 0:
                    sym_matrix = ref_event["sym_matrix"][row["sym"]]
                    sym_perm = ref_event["sym_perm"][row["sym"]]
                    initial_positions = ref_event["initial_positions"]
                    new_displacement_saddle = geometry.transform_positions(
                        saddle_positions - initial_positions, sym_matrix, 0, sym_perm
                    )
                    saddle_positions = initial_positions + new_displacement_saddle
                saddle_positions = geometry.transform_positions(
                    saddle_positions,
                    psr_output.rotation_matrix,
                    psr_output.translation_matrix,
                    psr_output.permutation_matrix,
                )
                neighbors = self.states[row["state"]].neighbors_list.get_neighbors(
                    "rcut", row["central_atom"]
                )

                if self.config.eventsearch.active_volume:
                    # add a job to manager queue
                    future2 = self.manager.partn_refine(
                        config=self.config,
                        central_atom_idx=row["central_atom"],
                        positions=tmp_system.positions.copy(),
                        cell=tmp_system.cell,
                        types=tmp_system.types.copy(),
                        saddle_idx=neighbors.copy(),
                        saddle_positions=saddle_positions.copy(),
                        rmov=self.config.eventsearch.rmov,
                        rbuff=self.config.eventsearch.rbuff,
                        zseed=draw_seed(self.rng),
                    )
                # Move system do saddle positions
                else:
                    tmp_system.update_positions(saddle_positions, atom_idx=neighbors)
                    # refine
                    future2 = self.manager.partn_refine(
                        config=self.config,
                        central_atom_idx=row["central_atom"],
                        positions=tmp_system.positions.copy(),
                        saddle_idx=neighbors.copy(),
                        zseed=draw_seed(self.rng),
                    )  # send copy not reference !

                # save future in context :
                futures_context[idx] = {
                    "min": future1,
                    "saddle": future2,
                    "neighbors": neighbors,
                    "k_pref": float(ref_event["k_pref"]),
                }

                # RELEASE MEMORY :
                self.states[row["state"]].release_heavy_objects()

        # modify connectivity table entry future1 hold min energy, future2 holds E_saddle
        rows, rate_requests = [], []
        for idx, ctx in futures_context.items():
            E_min = ctx["min"].result()
            result_sad = ctx["saddle"].result()
            if not result_sad.is_ok():
                return result_sad
            E_sad = result_sad.ok_value().E_saddle
            if self.config.eventsearch.active_volume:
                dE = E_sad
            else:
                dE = E_sad - E_min

            # also save saddle positions refined
            idx_state = self.connectivity_table.df.loc[idx].at["state_connexion"]
            from_state_for_saddle = self.connectivity_table.df.loc[idx].at["state"]
            self.absorbing_saddle_positions[(from_state_for_saddle, idx_state)] = (
                result_sad.ok_value().saddle_positions[ctx["neighbors"]]
            )
            # prefactor of the reference event, with the refined barrier
            rows.append(idx)
            rate_requests.append(RateRequest(dE=dE, prefactor=ctx["k_pref"]))

        # rate constants of all refined events in one call
        results = self.rate_constant.compute(rate_requests)
        for idx, request, result in zip(rows, rate_requests, results, strict=True):
            if isinstance(result, Ok):
                output = result.ok_value()
            else:  # the strategy failed: use its backup computed with k0
                error = result.err_value()
                output = error.variables["backup"]
                if self.loggers is not None:
                    row = self.connectivity_table.df.loc[idx]
                    self.loggers.warning(
                        "log",
                        "Rate constant compute failed on basin event "
                        f"(state {row['state']} -> {row['state_connexion']}, "
                        f"reference event {row['event_connexion']}) "
                        f"({error.message}), "
                        f"use backup value k0 = {output.prefactor:g} ps^-1",
                    )
            # update connectivity table row
            self.connectivity_table.df.loc[idx, "dE_forward"] = request.dE
            self.connectivity_table.df.loc[idx, "k_forward"] = output.k
        return Ok(None)

    def is_new_state(self, system: System) -> int:
        """Return the index of the known state equivalent to ``system``, or -1 if it is new."""
        # Loop over all other system in self.states to see if system is already known

        for state_index, state_data in self.states.items():
            are_equivalent = self.are_structures_equivalent(
                system.positions,
                system.types,
                state_data.system.positions,
                state_data.system.types,
                cell=system.cell,
            )
            if are_equivalent:
                return state_index
        return -1

    def are_structures_equivalent(
        self,
        pos1: np.ndarray,
        typ1: np.ndarray,
        pos2: np.ndarray,
        typ2: np.ndarray,
        cell: np.ndarray,
        tol: float = 0.3,
    ) -> bool:
        """Return True if every atom of ``pos1`` is within ``tol`` of an atom of ``pos2``.

        In full coloring mode, the types must also match.
        """
        if len(pos1) != len(pos2):
            return False

        # In full coloring mode, two states with the same geometry but a different
        # species arrangement (e.g. an Fe/Ni swap) are distinct; in grey mode they merge.
        if (
            self.config.atomicenvironment.atom_coloring_mode == "full"
            and not np.array_equal(typ1, typ2)
        ):
            return False

        box = np.diag(cell).tolist()
        tree2 = cKDTree(pos2, boxsize=box)
        distances, _ = tree2.query(pos1, k=1)

        return np.max(distances) < tol

    def is_states_has_unknown_environments(self, state: StateData) -> bool:
        """Return True if the state has an environment that is not known."""
        if (
            set(state.environment.atomic_environment_list).difference(
                self.known_environments
            )
            != set()
        ):
            return True
        else:
            return False

    def _add_state(
        self,
        state_index: int,
        system: System | None = None,
        transient: bool = True,
        visited: bool = False,
        full: bool = False,
    ) -> None:
        """Add a new state in the `self.states` dictionnary."""
        # to fit typing
        neighbors_list = []
        atomic_environment = []

        if full:
            neighbors_list = NeighborsList(
                system,
                self.config.atomicenvironment.rnei,
                self.config.atomicenvironment.rcut,
            )
            atomic_environment = AtomicEnvironment(
                self.config.atomicenvironment.style,
                neighbors_list.neighbors_list["rnei"],
                neighbors_list.neighbors_list["rcut"],
                self.config.atomicenvironment.neighbors_add,
                coordination_threshold=self.config.atomicenvironment.coordination_threshold,
                types=system.types,
                coloring_mode=self.config.atomicenvironment.atom_coloring_mode,
            )
        else:
            neighbors_list = None
            atomic_environment = None
        new_state = StateData(
            system=system,
            environment=atomic_environment,
            neighbors_list=neighbors_list,
            transient=transient,
            visited=visited,
        )

        self.states[state_index] = new_state
