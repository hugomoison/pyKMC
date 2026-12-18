"""Module implementing Classes to manage reference events and active events."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
from .rate_constant import RateConstant, RateRequest
from .config import Config
import numpy as np
from .environments.graph_nauty import graph
from .system import System
from .neighbors_list import NeighborsList
from .symmetries import unique_symmetries
from .result import (
    Result,
    ErrorInfo,
    Ok,
    Err,
    ErrorType,
    EventSearchOutput,
    EventRefinementOutput,
)
from .psr import PointSetRegistration
from .utils.geometry import compute_delr, unwrap_relative_to

if TYPE_CHECKING:
    from .event_recycling import Recycling
    from .log import LogKMC


def _set_rate_constants(
    table: pd.DataFrame,
    rows: list,
    rate_requests: list[RateRequest],
    rate_constant: RateConstant,
) -> list[tuple[int, ErrorInfo]]:
    """Compute the rate constants of `rows` in one call and write `k` and `k_pref`.

    A row whose rate fails gets the backup of the error.

    Parameters
    ----------
    table : pd.DataFrame
        The event table, updated in place.
    rows : list
        Index labels of the rows, one per request.
    rate_requests : list[RateRequest]
        The data required to compute the rate constant of each row.
    rate_constant : RateConstant
        The rate constant of the run.

    Returns
    -------
    list[tuple[int, ErrorInfo]]
        The rows that use the backup, with their error.

    """
    failures = []
    results = rate_constant.compute(rate_requests)
    for row, result in zip(rows, results, strict=True):
        if isinstance(result, Ok):
            output = result.ok_value()
        else:  # the strategy failed: use its backup computed with k0
            output = result.err_value().variables["backup"]
            failures.append((row, result.err_value()))
        table.at[row, "k"] = output.k
        table.at[row, "k_pref"] = output.prefactor
    return failures


class ReferenceEventTable:
    """Store reference events and manage them.

    Parameters
    ----------
    config : Config
        The atomic simulations configuration.
    rate_constant : RateConstant
        Computes the rate constant of new events.
    loggers : LogKMC, optional
        The simulation loggers. Default: nothing is logged.

    """

    def __init__(
        self,
        config: Config,
        rate_constant: RateConstant,
        loggers: LogKMC = None,
    ) -> None:
        self.config = config
        self.rate_constant = rate_constant
        self.loggers = loggers
        self._initialize_table()

    def add_events(
        self, events: list[EventSearchOutput]
    ) -> Result[pd.DataFrame, ErrorInfo]:
        """Events events to the table dataframe.

        Parameters
        ----------
        events : list[EventSearchOutput]
            list of EventSearchOutput dataclass with events to be added to the table dataframe.

        Returns
        -------
        Result[pd.DataFrame, ErrorInfo]
            The results of the operation.

        """
        results_is_valid_events = []
        rate_requests, rows = [], []
        # Check if the event is valid based on is_valid_new_event conditions
        for ev in events:
            res = self.is_valid_new_event(
                min1_positions=ev.min1_positions,
                saddle_positions=ev.saddle_positions,
                min2_positions=ev.min2_positions,
                move1_atom_idx=ev.move1_atom_index,
                move2_atom_idx=ev.move2_atom_index,
                dE_forward=ev.dE_forward,
                dE_backward=ev.dE_backward,
                cell=ev.cell,
                types=ev.types,
            )
            results_is_valid_events.append(res)
            if res.is_ok():
                start = len(self.table)
                self.add(res.ok_value())
                added_rows = self.table.index[start:]

                # forward event, always added
                rate_requests.append(
                    RateRequest(
                        dE=ev.dE_forward,
                        initial_positions=ev.min1_positions,
                        saddle_positions=ev.saddle_positions,
                        central_atom=ev.move1_atom_index,
                    )
                )
                rows.append(added_rows[0])

                # backward event, only if added too
                if len(added_rows) == 2:
                    rate_requests.append(
                        RateRequest(
                            dE=ev.dE_backward,
                            initial_positions=ev.min2_positions,
                            saddle_positions=ev.saddle_positions,
                            central_atom=ev.move2_atom_index,
                        )
                    )
                    rows.append(added_rows[1])

        # rate constants of all new events in one call
        failures = _set_rate_constants(
            self.table, rows, rate_requests, self.rate_constant
        )
        if self.loggers is not None:
            for row, error in failures:
                self.loggers.warning(
                    "log",
                    "Rate constant compute failed on reference event "
                    f"{int(self.table.at[row, 'idx_ref'])} ({error.message}), "
                    f"use backup value k0 = {self.table.at[row, 'k_pref']:g} ps^-1",
                )
        # df_valid_events = self.get_valid_events(results_is_valid_events)

        # Check if events in results are not the same :

        # for df in df_valid_events:
        #    self.add(df)

        return results_is_valid_events

    def is_valid_new_event(
        self,
        min1_positions: np.ndarray,
        saddle_positions: np.ndarray,
        min2_positions: np.ndarray,
        move1_atom_idx: int,
        move2_atom_idx: int,
        dE_forward: float,
        dE_backward: float,
        cell: np.ndarray,
        types: list[str] = None,
    ) -> Result[pd.DataFrame, ErrorInfo]:
        """Check if the event has the required conditions to be added to the table DataFrame based on the configuration's parameters.

        Parameters
        ----------
        min1_positions : np.ndarray
            event's positions of the first minimum.
        saddle_positions : np.ndarray
            event's positions of the saddle point.
        min2_positions : np.ndarray
            event's positions of the second minimum.
        move1_atom_idx : int
            index of the atom that moves the most from the first minimum to the
            saddle, the key of the forward event.
        move2_atom_idx : int
            index of the atom that moves the most from the second minimum to the
            saddle, the key of the backward event.
        dE_forward : float
            Energy barrier of the foward event.
        dE_backward : float
            Energy barrier of the backward event.
        cell : np.ndarray
            Simulation box cell.
        types : list[str]
            Event's atom types.

        Returns
        -------
        Result[pd.DataFrame, ErrorInfo]
            The results of the operation.

        """
        # Energy bounds
        emin = self.config.eventsearch.emin_event
        emax = self.config.eventsearch.emax_event
        backward_emin = self.config.eventsearch.backward_emin_event
        energy_asymmetry = self.config.eventsearch.energy_asymmetry

        if dE_forward > emax:  # barrier energy too high, reject the event
            return Err(
                ErrorInfo(
                    type=ErrorType.EVENT_ENERGY_HIGHER_THAN_THRESHOLD,
                    message="Energy barrier of the event higher than emax_event",
                    details="Energy barrier = {}, energy max threshold = {}".format(
                        dE_forward, emax
                    ),
                )
            )

        elif dE_forward < emin:  # barrier energy too low, reject the event
            return Err(
                ErrorInfo(
                    type=ErrorType.EVENT_ENERGY_LOWER_THAN_THRESHOLD,
                    message="Energy barrier of the event lower than emin_event",
                    details="Energy barrier = {}, energy min threshold = {}".format(
                        dE_forward, emin
                    ),
                )
            )

        elif (
            dE_backward < emin
        ):  # backard reaction energy barrier too low, reject the event
            return Err(
                ErrorInfo(
                    type=ErrorType.EVENT_BACKWARD_ENERGY_LOWER_THAN_THRESHOLD,
                    message="Backward energy barrier of the event lower than emin_event",
                    details="Backward Energy barrier = {}, energy min threshold = {}".format(
                        dE_backward, emin
                    ),
                )
            )

        # TODO: check whether this case can still occur, and remove it if not.
        elif (dE_forward > energy_asymmetry * backward_emin) and (
            dE_backward < backward_emin
        ):  # Asymmetric event, reject
            return Err(
                ErrorInfo(
                    type=ErrorType.EVENT_ASYMMETRIC,
                    message="Found event is highly asymmetric",
                    details="Foward barrier eneryg > {} and backward barrier energy < {}".format(
                        energy_asymmetry * backward_emin, backward_emin
                    ),
                )
            )

        else:  # Event is valid, construct event Series
            dfevent_forward, dfevent_backward = self._build_event_series(
                min1_positions=min1_positions,
                saddle_positions=saddle_positions,
                min2_positions=min2_positions,
                index_move=move1_atom_idx,
                index_move_backward=move2_atom_idx,
                dE_forward=dE_forward,
                dE_backward=dE_backward,
                cell=cell,
                types=types,
            )
            if self.is_new_event(
                dfevent=dfevent_forward
            ):  # check if event not already in the catalog
                if dfevent_forward["event_id"] == dfevent_forward["id_final"] and (
                    abs(
                        dfevent_forward["energy_barrier"]
                        - dfevent_backward["energy_barrier"]
                    )
                    < self.config.eventsearch.self_reverse_energy_thr
                ):  # same topology at both ends and a backward barrier close to the
                    # forward one: the event is its own backward event
                    return Ok(dfevent_forward.to_frame().T)  # return only forward event

                # the backward event is not the forward one
                else:
                    backward_ref = self._matching_idx_ref(dfevent_backward)
                    if backward_ref is not None:
                        # backward is already known: store the forward row
                        # alone, linked to the stored backward row
                        dfevent_forward["idx_backward"] = backward_ref
                        return Ok(dfevent_forward.to_frame().T)

                    # backward is also new: return forward and backward event
                    dfevent = pd.concat(
                        [
                            dfevent_forward.to_frame().T,
                            dfevent_backward.to_frame().T,
                        ],
                        ignore_index=True,
                    )
                    return Ok(dfevent)

            else:
                return Err(
                    ErrorInfo(
                        type=ErrorType.EVENT_NOT_NEW,
                        message="Found event already in reference table",
                        details="Same topology",
                    )
                )

    def is_new_event(self, dfevent: pd.Series) -> bool:
        """Check if the constructed event Series is already in the table.

        Parameters
        ----------
        dfevent : pd.Series
            the event's Serie.

        Returns
        -------
        bool
            if the event is in the table.

        """
        return self._matching_idx_ref(dfevent) is None

    def _matching_idx_ref(self, dfevent: pd.Series) -> int | None:
        """Return the ``idx_ref`` of the first stored row the event matches, or None."""
        # Only select rows with same event_id as dfenvent :
        subset = self.table[self.table["event_id"] == dfevent["event_id"]]
        if len(subset) == 0:
            return None

        # if same  id, chekc if same dE
        tol = 0.25
        dE = dfevent["energy_barrier"]
        subset = subset[(subset["energy_barrier"] - dE).abs() <= tol]
        if len(subset) == 0:
            return None

        # if all same, check PSR  saddle_initial
        event_saddle = dfevent["saddle_positions"]
        nat_event = len(event_saddle)
        # Mirror the PSR / classification paths: only feed real element types to IRA
        # in "full" coloring mode. In "grey" mode every atom is greyed to a single
        # dummy label ('X'), so geometrically-identical species-swapped saddles
        # de-duplicate as one event (grey-alloy approximation). The None-"types"
        # fallback keeps list(None) from raising when a row stores no types.
        full = self.config.atomicenvironment.atom_coloring_mode == "full"
        typ_event = (
            list(dfevent["types"])
            if full and dfevent["types"] is not None
            else nat_event * ["X"]
        )

        for _, ev in subset.iterrows():
            ref_saddle = ev["saddle_positions"]
            nat_ref = len(ref_saddle)
            typ_ref = (
                list(ev["types"])
                if full and ev["types"] is not None
                else nat_ref * ["X"]
            )

            result = PointSetRegistration.create(
                self.config.psr.style, config=self.config.ira
            ).match_and_check(
                nat_event,
                typ_event,
                event_saddle,
                nat_ref,
                typ_ref,
                ref_saddle,
                self.config.psr.matching_score_thr,
                candidate1=int(dfevent["move_atom_idx"]),
                candidate2=int(ev["move_atom_idx"]),
            )

            if not result.is_ok():  # no match, or matching score > thr
                continue

            # also compare final positions
            event_min2 = dfevent["final_positions"]
            ref_min2 = ev["final_positions"]

            result = PointSetRegistration.create(
                self.config.psr.style, config=self.config.ira
            ).match_and_check(
                nat_event,
                typ_event,
                event_min2,
                nat_ref,
                typ_ref,
                ref_min2,
                self.config.psr.matching_score_thr,
                candidate1=int(dfevent["move_atom_idx"]),
                candidate2=int(ev["move_atom_idx"]),
            )

            if not result.is_ok():  # no match, or matching score > thr
                continue

            return int(ev["idx_ref"])
        return None

    def get_valid_events(
        self, results_is_valid_event: list[Result[pd.Series, ErrorInfo]]
    ) -> list[pd.Series]:
        """Return the list of successful Result.

        Parameters
        ----------
        results_is_valid_event : list[Result[pd.Series, ErrorInfo]]
            list of Result containing event to be added to the table, or ErrorInfo.

        Returns
        -------
        list[pd.Series]
            list of successful Result.

        """
        return [e.ok_value() for e in results_is_valid_event if e.is_ok()]

    def add(self, dfevent: pd.DataFrame) -> None:
        """Add the validated event rows to the reference table.

        Parameters
        ----------
        dfevent : pd.DataFrame
            The forward row and, if new and distinct, its backward row.

        """
        ref = self.max_idx_ref()
        if len(dfevent) == 1:
            dfevent["idx_ref"] = ref
            if dfevent.iloc[0].get("idx_backward", -1) == -1:
                dfevent["idx_backward"] = ref
        else:
            dfevent.loc[0, "idx_ref"] = ref
            dfevent.loc[0, "idx_backward"] = ref + 1
            dfevent.loc[1, "idx_ref"] = ref + 1
            dfevent.loc[1, "idx_backward"] = ref

        self.table = pd.concat([self.table, dfevent], ignore_index=True)

    def has_id_subset_table(self, ids: list[str]) -> pd.DataFrame:
        """Return subset table with event having id in ids.

        Parameters
        ----------
        ids : list[str]
            list of IDs.

        Returns
        -------
        pd.DataFrame
            Subset of the reference table dataframe with only event having IDs in ids.

        """
        return self.table[self.table["event_id"].isin(ids)]

    def _build_event_series(
        self,
        min1_positions: np.ndarray,
        saddle_positions: np.ndarray,
        min2_positions: np.ndarray,
        index_move: int,
        index_move_backward: int,
        dE_forward: float,
        dE_backward: float,
        cell: np.ndarray,
        types: list[str] = None,
    ) -> tuple[pd.Series, pd.Series]:
        """Build foward and backward events Series.

        Parameters
        ----------
        min1_positions : np.ndarray
            event's positions of the first minimum.
        saddle_positions : np.ndarray
            event's positions of the saddle point.
        min2_positions : np.ndarray
            event's positions of the second minimum.
        index_move : int
            index of the atom that moves the most from the first minimum to the
            saddle, the key of the forward event.
        index_move_backward : int
            index of the atom that moves the most from the second minimum to the
            saddle, the key of the backward event: the atom a search started from
            the second minimum keys the transition on, so that the same transition
            found later from that end has the same event_id and is known.
        dE_forward : float
            Energy barrier of the foward event.
        dE_backward : float
            Energy barrier of the backward event.
        cell : np.ndarray
            Simulation box cell.
        types : list[str], optional
            Element type of each atom. When provided, the per-event local types are
            always stored in the ``types`` column (both coloring modes, so the schema
            is mode-independent). Colouring is only *applied* to graph
            hashing/symmetry detection when the configured coloring mode is 'full'.

        Returns
        -------
        tuple[pd.Series, pd.Series]
            tuple containing :
            - a pd.Series of the foward reaction.
            - a pd.Series of the backward reaction.

        """
        full = self.config.atomicenvironment.atom_coloring_mode == "full"
        # Only use element types for graph/symmetry computation in full coloring mode
        graph_types = types if full else None

        # compute neighbors list for initial, saddle and final positions -> to compute graphs
        min1system = System()
        min1system.positions = min1_positions
        min1system.cell = cell
        min1neighbors_list = NeighborsList(
            min1system,
            self.config.atomicenvironment.rnei,
            self.config.atomicenvironment.rcut,
        )

        saddlesystem = System()
        saddlesystem.positions = saddle_positions
        saddlesystem.cell = cell
        saddleneighbors_list = NeighborsList(
            saddlesystem,
            self.config.atomicenvironment.rnei,
            self.config.atomicenvironment.rcut,
        )

        min2system = System()
        min2system.positions = min2_positions
        min2system.cell = cell
        min2neighbors_list = NeighborsList(
            min2system,
            self.config.atomicenvironment.rnei,
            self.config.atomicenvironment.rcut,
        )

        # TODO need to see how to deal with different style for atomic environment ID
        # Compute all needed topology ID :
        id_min1 = graph(
            min1neighbors_list.neighbors_list["rnei"],
            min1neighbors_list.neighbors_list["rcut"],
            atom_idx=[index_move],
            types=graph_types,
        )[0]
        id_saddle, id_saddle_backward = graph(
            saddleneighbors_list.neighbors_list["rnei"],
            saddleneighbors_list.neighbors_list["rcut"],
            atom_idx=[index_move, index_move_backward],
            types=graph_types,
        )
        # the backward event_id, also the forward id_final that basin detection
        # looks the backward event up by
        id_min2 = graph(
            min2neighbors_list.neighbors_list["rnei"],
            min2neighbors_list.neighbors_list["rcut"],
            atom_idx=[index_move_backward],
            types=graph_types,
        )[0]

        # query_ball_point can hand back Python lists; coerce to arrays so the
        # element-wise comparisons (np.where) and type indexing below behave.
        neighbor_list_forward = np.asarray(
            min1neighbors_list.neighbors_list["rcut"][index_move]
        )
        neighbor_list_backward = np.asarray(
            min2neighbors_list.neighbors_list["rcut"][index_move_backward]
        )

        # Element types of each neighbor. These are ALWAYS stored (both modes) so
        # the reference-table schema is mode-independent; colouring is only *applied*
        # in matching/symmetry, which is gated below.
        local_types_forward = (
            list(np.array(types)[neighbor_list_forward]) if types is not None else None
        )
        local_types_backward = (
            list(np.array(types)[neighbor_list_backward]) if types is not None else None
        )

        # Colour symmetry detection only in full coloring mode (usage gate).
        sym_types_forward = local_types_forward if full else None
        sym_types_backward = local_types_backward if full else None

        initial_backward = min2_positions[neighbor_list_backward]
        saddle_backward = saddle_positions[neighbor_list_backward]
        final_backward = min1_positions[neighbor_list_backward]
        if index_move_backward != index_move:
            # the positions are centred on the forward key (see
            # EventSearch._center_event_positions): unwrap the backward environment
            # around its own key, so that the periodic boundary does not split it
            center = min2_positions[index_move_backward]
            initial_backward = unwrap_relative_to(initial_backward, center, cell)
            saddle_backward = unwrap_relative_to(saddle_backward, center, cell)
            final_backward = unwrap_relative_to(final_backward, center, cell)

        # Symmetries :
        sym_matrix, sym_perm = unique_symmetries(
            min1_positions[neighbor_list_forward],
            min2_positions[neighbor_list_forward],
            self.config.ira.sym_thr,
            types=sym_types_forward,
            origin=min1_positions[index_move],  # central atom
        )

        # dr :
        move_atom_idx_forward = np.where(neighbor_list_forward == index_move)[0][0]
        dra_forward = np.linalg.norm(
            min1_positions[neighbor_list_forward][move_atom_idx_forward]
            - saddle_positions[neighbor_list_forward][move_atom_idx_forward]
        )
        move_atom_idx_backward = np.where(
            neighbor_list_backward == index_move_backward
        )[0][0]
        dra_backward = np.linalg.norm(
            initial_backward[move_atom_idx_backward]
            - saddle_backward[move_atom_idx_backward]
        )

        # k and k_pref are computed by add_events, for all new events at once
        dfevent_forward = pd.Series(
            {
                "idx_ref": -1,  # unknown yet
                "event_id": id_min1,
                "initial_positions": min1_positions[neighbor_list_forward],
                "saddle_positions": saddle_positions[neighbor_list_forward],
                "final_positions": min2_positions[neighbor_list_forward],
                "types": local_types_forward,
                "energy_barrier": dE_forward,
                "k": np.nan,
                "k_pref": np.nan,
                "id_saddle": id_saddle,
                "id_final": id_min2,
                "move_atom_idx": np.where(neighbor_list_forward == index_move)[0][0],
                "sym_matrix": sym_matrix,
                "sym_perm": sym_perm,
                "idx_backward": -1,  # unknown yet,
                "dra": dra_forward,
            }
        )

        sym_matrix, sym_perm = unique_symmetries(
            initial_backward,
            final_backward,
            self.config.ira.sym_thr,
            types=sym_types_backward,
            origin=min2_positions[index_move_backward],  # central atom
        )
        dfevent_backward = pd.Series(
            {
                "idx_ref": -1,  # unknown yet
                "event_id": id_min2,
                "initial_positions": initial_backward,
                "saddle_positions": saddle_backward,
                "final_positions": final_backward,
                "types": local_types_backward,
                "energy_barrier": dE_backward,
                "k": np.nan,
                "k_pref": np.nan,
                "id_saddle": id_saddle_backward,
                "id_final": id_min1,
                "move_atom_idx": move_atom_idx_backward,
                "sym_matrix": sym_matrix,
                "sym_perm": sym_perm,
                "idx_backward": -1,  # unknown yet
                "dra": dra_backward,
            }
        )

        return dfevent_forward, dfevent_backward

    def max_idx_ref(self) -> int:
        """Return the next free ``idx_ref`` (max + 1)."""
        if len(self.table) == 0:
            return 0
        else:
            return int(self.table["idx_ref"].max()) + 1

    def _initialize_table(self) -> None:
        """Initialize the reference event table.

        If a path to a reference table is in the configurations it reads it, otherwise initialize an empty dataframe.
        """
        if self.config.control.reference_table is not None:
            self.table = pd.read_pickle(self.config.control.reference_table)
        else:
            self.table = pd.DataFrame(
                {
                    "idx_ref": pd.Series(dtype="int64"),
                    "event_id": pd.Series(dtype="str"),
                    "initial_positions": pd.Series(dtype="object"),
                    "saddle_positions": pd.Series(dtype="object"),
                    "final_positions": pd.Series(dtype="object"),
                    "types": pd.Series(dtype="object"),
                    "energy_barrier": pd.Series(dtype="float64"),
                    "k": pd.Series(dtype="float64"),
                    "k_pref": pd.Series(dtype="float64"),
                    "id_saddle": pd.Series(dtype="str"),
                    "id_final": pd.Series(dtype="str"),
                    "move_atom_idx": pd.Series(dtype="int64"),
                    "sym_matrix": pd.Series(dtype="object"),
                    "sym_perm": pd.Series(dtype="object"),
                    "idx_backward": pd.Series(dtype="int64"),
                    "dra": pd.Series(dtype="float64"),
                }
            )

    def remove(self, idx_refs: list[int]) -> set[int]:
        """Remove the events with ``idx_ref`` in ``idx_refs`` and their backward events.

        Several forward rows can share one backward row: a new forward row whose
        backward event is already known is linked to the stored row (see
        :meth:`is_valid_new_event`). A backward row is therefore removed with its
        forward row only if no remaining row still uses it, and the links of the
        remaining rows are repaired.

        Parameters
        ----------
        idx_refs : list[int]
            logical ids (``idx_ref``) of the events to be removed.

        Returns
        -------
        set[int]
            The ``idx_ref`` values actually deleted. The caller uses it to evict
            active rows orphaned by the purge (see :meth:`ActiveEventTable.drop_orphans`).

        """
        # backward[row] = the row of its backward event, e.g. {10: 11, 11: 10, 20: 11}
        backward = dict(
            zip(
                self.table["idx_ref"].astype(int),
                self.table["idx_backward"].astype(int),
                strict=True,
            )
        )
        # used_by[row] = rows that have this row as backward event, e.g. {11: {10, 20}, 10: {11}}
        # (a row that is its own backward event is left out)
        used_by = {}
        for ref, bwd in backward.items():
            if ref != bwd:
                used_by.setdefault(bwd, set()).add(ref)

        to_remove = {int(i) for i in idx_refs} & backward.keys()

        # Step 1: remove each event's backward row too, unless another event
        # that stays in the table also uses it as its backward event.
        for ref in list(to_remove):
            bwd = backward[ref]
            still_used = used_by.get(bwd, set()) - to_remove
            if not still_used:
                to_remove.add(bwd)

        # Step 2: a row that stays but whose backward row was removed must be fixed:
        # - if another row that stays uses it as its backward event, link to that row;
        # - otherwise it has no backward event left, so remove it too.
        relink = {}
        for ref, bwd in backward.items():
            if ref in to_remove or bwd not in to_remove:
                continue  # row removed, or its backward row is still there: nothing to fix
            candidates = used_by.get(ref, set()) - to_remove
            if candidates:
                relink[ref] = min(candidates)
            else:
                to_remove.add(ref)

        # Only refs that were actually present count as removed.
        removed = set(
            self.table.loc[self.table["idx_ref"].isin(to_remove), "idx_ref"].astype(int)
        )
        self.table = self.table[~self.table["idx_ref"].isin(to_remove)].reset_index(
            drop=True
        )
        for ref, new_bwd in relink.items():
            self.table.loc[self.table["idx_ref"] == ref, "idx_backward"] = new_bwd

        return removed

    def save(self, outfile: str = "reference_table.pickle") -> None:
        """Save the reference event table to a pickle file.

        Parameters
        ----------
        outfile : str, optional
            path to the output file, by default 'reference_table.pickle'.

        """
        self.table.to_pickle(outfile)


class ActiveEventTable:
    """Store active events and manage them.

    Parameters
    ----------
    config : Config
        The atomic simulations configuration.
    rate_constant : RateConstant
        Computes the rate constant of new events.
    event_dataframe : pd.DataFrame, optional
        An table with active event use to initialize the table. by default 'None'.

    """

    def __init__(
        self,
        config: Config,
        rate_constant: RateConstant,
        event_dataframe: pd.DataFrame = None,
        recycler: "Recycling | None" = None,
    ):
        self.config = config
        self.rate_constant = rate_constant
        # Optional recycling plugin. If attached, `prune_for_recycling` keeps
        # the rows the recycler selects between KMC steps. If None, the table
        # is cleared at the end of each step (matching prior behavior).
        self.recycler = recycler

        if event_dataframe is not None:
            if not isinstance(event_dataframe, pd.DataFrame):
                raise TypeError("event_dataframe must be a pandas DataFrame or None.")
            self.table = event_dataframe
        else:
            columns = {
                "atom_index": pd.Series(dtype="int64"),
                "saddle_positions": pd.Series(dtype="object"),
                "final_positions": pd.Series(dtype="object"),
                "neighbors": pd.Series(dtype="object"),
                "energy_barrier": pd.Series(dtype="float64"),
                "k": pd.Series(dtype="float64"),
                "k_pref": pd.Series(dtype="float64"),
                "num_reference_event": pd.Series(dtype="int64"),
                "refined": pd.Series(dtype="str"),
            }
            self.table = pd.DataFrame(columns)

    def prune_for_recycling(
        self,
        executed_idx: int,
        system: System,
        positions_pre: np.ndarray,
    ) -> None:
        """Replace `self.table` with the rows that survive the recycler's filter.

        If no recycler is attached, clear the table (matches the prior
        end-of-step `del active_table` behavior).
        """
        if self.recycler is None:
            self.table = self.table.iloc[0:0].reset_index(drop=True)
        else:
            self.table = self.recycler.select_recyclable(
                self,
                executed_idx,
                system,
                positions_pre,
            )
            # An unrefined row is never carried: whether an event is refined is
            # decided every step from the events that apply in that step
            # (`Control.refine_thr`), and a carried pair is skipped by
            # `Refinement.execute`. Dropping the row lets the next step build it
            # again and refine it once it matters.
            if len(self.table) > 0:
                refined = self.table["refined"].isin(["T", "RT"])
                self.table = self.table.loc[refined].reset_index(drop=True)
            # Mark carried-over rows in the events log: a recycled row shows as
            # 'RT' instead of 'T'. Idempotent for rows recycled over multiple
            # steps.
            if len(self.table) > 0:
                self.table["refined"] = [
                    "R" + r if isinstance(r, str) and not r.startswith("R") else r
                    for r in self.table["refined"]
                ]

    def existing_pairs(self) -> set[tuple[int, int]]:
        """Return `(atom_index, num_reference_event)` tuples already in the table.

        Used by `Refinement.execute` to skip pairs that survived the last step
        and don't need to be refined again.
        """
        if len(self.table) == 0:
            return set()
        return set(
            zip(
                self.table["atom_index"].astype(int).tolist(),
                self.table["num_reference_event"].astype(int).tolist(),
                strict=True,
            )
        )

    def add_events(
        self,
        events: EventRefinementOutput | list[EventRefinementOutput],
        reference_table: ReferenceEventTable,
    ) -> None:
        """Add active events to the table.

        Parameters
        ----------
        events : EventRefinementOutput | list[EventRefinementOutput]
            An EventRefinementOuput dataclass, or a list of it, with active event to be added to the table.
        reference_table : ReferenceEventTable
            The reference event table of the simulation.

        Raises
        ------
        TypeError
            if events is not a EventRefinementOuput dataclass or a list of it.

        """
        if isinstance(events, list):
            dfactive = []
            for e in events:
                dfactive.append(self.build_event_series(e))
        elif isinstance(events, EventRefinementOutput):
            dfactive = self.build_event_series(events)
        else:
            raise TypeError(
                "Input 'events' must be an EventRefinementOutput dataclass or a list of it."
            )
        start = len(self.table)
        self.add(dfactive)
        rows = self.table.index[start:]

        # prefactor of the reference event, with the barrier of the active event
        reference_prefactors = reference_table.table.set_index("idx_ref")["k_pref"]
        rate_requests = [
            RateRequest(
                dE=float(self.table.at[row, "energy_barrier"]),
                prefactor=float(
                    reference_prefactors.loc[
                        int(self.table.at[row, "num_reference_event"])
                    ]
                ),
            )
            for row in rows
        ]

        # rate constants of all new events in one call
        _set_rate_constants(self.table, rows, rate_requests, self.rate_constant)

    def add(self, dfevents: pd.Series | list[pd.Series]) -> None:
        """Add a pd.Series of the active events.

        Parameters
        ----------
        dfevents : pd.Series | list[pd.Series]
            a pd.Series of an event to be added to the table, or a list of it.

        Raises
        ------
        TypeError
            if dfevents is not a pd.Series.

        """
        if isinstance(dfevents, pd.Series):
            df_to_add = dfevents.to_frame().T
        elif isinstance(dfevents, list):
            if not all(isinstance(s, pd.Series) for s in dfevents):
                raise TypeError("All elements in the input list must be pandas Series.")
            df_to_add = pd.DataFrame(dfevents)
        else:
            raise TypeError(
                "Input 'dfevents' must be a pandas Series or a list of pandas Series."
            )

        self.table = pd.concat([self.table, df_to_add], ignore_index=True)

    def build_event_series(
        self, event_refinement_output: EventRefinementOutput
    ) -> pd.Series:
        """Build an event Series based on the EventRefinementOuput dataclass.

        Parameters
        ----------
        event_refinement_output : EventRefinementOutput
            The dataclass with the active event informations.

        Returns
        -------
        pd.Series
            The pd.Series of the event.

        """
        # k and k_pref are computed by add_events, for all new events at once
        dfactive = pd.Series(
            {
                "atom_index": event_refinement_output.central_atom_index,
                "saddle_positions": event_refinement_output.saddle_positions,
                "final_positions": event_refinement_output.min2_positions,
                "neighbors": event_refinement_output.neighbors,
                "energy_barrier": event_refinement_output.dE_forward,
                "k": np.nan,
                "k_pref": np.nan,
                "num_reference_event": event_refinement_output.num_reference_event,
                "refined": event_refinement_output.refined,
            }
        )
        return dfactive

    def remove(self, ind: int | list[int]) -> None:
        """Remove the event at row ``ind``.

        Parameters
        ----------
        ind : int
            index of the row to be removed
        """
        self.table = self.table.drop(ind)
        self.table = self.table.reset_index(drop=True)

    def drop_orphans(self, removed_refs: set[int]) -> int:
        """Evict active rows whose reference event was purged.

        The active table persists across KMC steps (recycled rows carry over),
        so when ``ReferenceEventTable.remove`` deletes a reference event the rows
        still pointing at it become orphans that crash the next step's lookups.

        Parameters
        ----------
        removed_refs : set[int]
            ``idx_ref`` values just deleted from the reference table (forward and
            backward), as returned by :meth:`ReferenceEventTable.remove`.

        Returns
        -------
        int
            Number of active rows evicted.

        """
        if not removed_refs or len(self.table) == 0:
            return 0
        orphan_mask = self.table["num_reference_event"].isin(removed_refs)
        n_orphans = int(orphan_mask.sum())
        if n_orphans:
            self.table = self.table[~orphan_mask].reset_index(drop=True)
        return n_orphans

    def _saddle_atom_ids(self, label: int, neighbors_list: NeighborsList) -> np.ndarray:
        """Atom ids, in order, that the row's `saddle_positions` follow.

        A row stores the rcut neighbors order of the step it was refined in. A
        recycled row must be compared in that order: the neighbors list is rebuilt
        every step, and once the system has moved it holds the same atoms in
        another order. A row without a stored order uses the current list.
        """
        if "neighbors" in self.table.columns:
            ids = self.table.at[label, "neighbors"]
            if isinstance(ids, np.ndarray):
                return ids
        atom = self.table.at[label, "atom_index"]
        return np.asarray(neighbors_list.get_neighbors("rcut", atom), dtype=int)

    def remove_duplicates(
        self, cell: np.ndarray, neighbors_list: NeighborsList = None
    ) -> None:
        """Loop over all active events in the DataFrame, check if there are duplicates by computing delr."""
        duplicates = []
        # 1. Check duplicates on central atoms : to be sure
        # Sub dataframes with events grouped by central_atom and dE
        tol_energy = 0.1  # eV
        grouped = []

        for idx, row in self.table.iterrows():
            central_atom = row["atom_index"]
            dE = row["energy_barrier"]

            subset = self.table[
                (self.table["atom_index"] == central_atom)
                & (abs(self.table["energy_barrier"] - dE) < tol_energy)
            ]
            grouped.append((idx, subset))

        # For each group, check duplicated by computing delr

        for idx, subset in grouped:
            sad_ref = np.array(self.table.loc[idx, "saddle_positions"])
            min2_ref = np.array(self.table.loc[idx, "final_positions"])
            ids_ref = (
                None
                if neighbors_list is None
                else self._saddle_atom_ids(idx, neighbors_list)
            )
            for jdx in subset.index:
                if jdx <= idx:
                    continue  # dont compute twice
                sad_comp = np.array(self.table.loc[jdx, "saddle_positions"])
                min2_comp = np.array(self.table.loc[jdx, "final_positions"])
                if ids_ref is not None:
                    ids_comp = self._saddle_atom_ids(jdx, neighbors_list)
                    if not np.array_equal(ids_ref, ids_comp):
                        # a recycled row: compare atom by atom, not by position
                        if set(ids_ref.tolist()) != set(ids_comp.tolist()):
                            continue  # another environment, not a duplicate
                        sad_comp = sad_comp[pd.Index(ids_comp).get_indexer(ids_ref)]
                        min2_comp = min2_comp[pd.Index(ids_comp).get_indexer(ids_ref)]
                delr_sad = compute_delr(sad_ref, sad_comp, cell)
                delr_min2 = compute_delr(min2_ref, min2_comp, cell)
                if (
                    delr_sad < self.config.psr.matching_score_thr
                    and delr_min2 < self.config.psr.matching_score_thr
                ):
                    # print('Removing event with delr',delr)
                    duplicates.append(jdx)

        # 2. Check duplicates due to symmetric events applied on different central atoms.
        # Group by same generic event if generic event has symmetries meaning that the same generic event has been applied to same central atom
        if (
            neighbors_list is not None
        ):  # need neighbors list to remove symmetric duplicates
            counts = self.table.groupby(["atom_index", "num_reference_event"]).size()
            symmetric_num_ref = counts[counts > 1].index.get_level_values(1).unique()

            # Loop on all num_ref symmetric event
            for num_ref in symmetric_num_ref:
                subset = self.table[self.table["num_reference_event"] == num_ref]
                indices = subset.index.to_list()

                for i, idx in enumerate(indices):  # Loop over indice of subset
                    central_atom1 = subset.loc[idx, "atom_index"]
                    # atoms of env1, in the order of the row's saddle positions
                    env1 = self._saddle_atom_ids(idx, neighbors_list)

                    for jdx in indices[i + 1 :]:  # to not compare two times
                        central_atom2 = subset.loc[jdx, "atom_index"]
                        if (
                            central_atom1 != central_atom2
                        ):  # if yes already done in part 1.
                            env2 = self._saddle_atom_ids(jdx, neighbors_list)
                            # intersection of atoms in atomic environments
                            common = set(env1) & set(env2)

                            if not common:  # it's not a duplicate since they don't share atoms in their atomic environments
                                continue

                            if (
                                central_atom1 not in env2
                            ):  # TODO: confirm such events can never be duplicates.
                                continue

                            # extract saddle positions
                            sad_pos1 = subset.loc[idx, "saddle_positions"]
                            sad_pos2 = subset.loc[jdx, "saddle_positions"]

                            # know we want to compare positions of share atoms, need to map.
                            map1 = {
                                a: k for k, a in enumerate(env1)
                            }  # so we know that the first position is atom xxx, ect, eg {345:0, 439:1, ....}
                            map2 = {a: k for k, a in enumerate(env2)}  # same for env2

                            # map atom when they are in common
                            index1 = [map1[a] for a in common]
                            index2 = [map2[a] for a in common]

                            # get subarray of sad_pos
                            sad_pos1 = sad_pos1[index1]
                            sad_pos2 = sad_pos2[index2]

                            # now we can compare
                            delr = compute_delr(sad_pos1, sad_pos2, cell)
                            if delr < self.config.psr.matching_score_thr:
                                duplicates.append(jdx)

        self.remove(duplicates)

    def save(self, outfile: str = "active_table.pickle") -> None:
        """Save the reference event table to a pickle file.

        Parameters
        ----------
        outfile : str, optional
            path to the output file, by default 'active_table.pickle'.

        """
        self.table.to_pickle(outfile)
