"""Output data structures for the simulation steps.

The `Result` type logic has moved to `_core/result.py`. This module re-exports it
so existing imports keep working, the output dataclasses will be dispatched to
their respective modules when each module will be refactored with the strategy pattern.

Includes:
- Re-export of `Ok` / `Err` / `Result` / `ErrorInfo` / `ErrorType`.
- Output data containers not yet migrated (`EventSearchOutput`, `KMCLoopInfo`, etc.)
"""

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import yaml

# Re-export: the Result infrastructure now lives in _core.result.
# Listing these names in __all__ marks the re-export as intentional, which both
# ruff (F401) and mypy's no_implicit_reexport require.
# TODO : Migrate each dataclass to their respective module after refactoring.

from pykmc._core.result import (
    Err,
    ErrorInfo,
    ErrorType,
    Ok,
    Result,
)

__all__ = [
    "Ok",
    "Err",
    "Result",
    "ErrorInfo",
    "ErrorType",
    "EventSearchOutput",
    "EventRefinementOutput",
    "ReconstructionOutput",
    "BasinSelectorOutput",
    "BasinExitTimeSolverOutput",
    "BasinOutput",
    "AtomicEnvironmentInfo",
    "ReferenceEventSearchInfo",
    "ReferenceValidEventsInfo",
    "RefinementsInfo",
    "EventsInfo",
    "KMCLoopInfo",
]


# Dataclass to store operation outputs


@dataclass
class EventSearchOutput:
    """Store the output of a successful event search operation.

    Attributes
    ----------
    central_atom_index : int
        Index of the atom around which the event was searched.
    min1_positions : np.ndarray
        Atomic positions of the initial state.
    saddle_positions : np.ndarray
        Atomic positions at the saddle point.
    min2_positions : np.ndarray
        Atomic positions of the final state.
    dE_forward : float
        Forward energy barrier (min1 → saddle).
    dE_backward : float
        Backward energy barrier (min2 → saddle).
    move1_atom_index : int
        Index of the atom that moves the most from the initial state to the
        saddle point, the key of the forward event.
    move2_atom_index : int
        Index of the atom that moves the most from the final state to the
        saddle point, the key of the backward event.
    cell : Optional[np.ndarray]
        Simulation cell, if applicable.

    """

    central_atom_index: int
    min1_positions: np.ndarray
    saddle_positions: np.ndarray
    min2_positions: np.ndarray
    dE_forward: float
    dE_backward: float
    move1_atom_index: int
    move2_atom_index: int
    cell: Optional[np.ndarray] = None
    types: Optional[list] = None


@dataclass
class EventRefinementOutput:
    """Store the output of a refined transition event.

    Attributes
    ----------
    central_atom_index : int
        Index of the atom around which the event was refined.
    saddle_positions : np.ndarray
        Refined saddle point atomic positions.
    min2_positions : np.ndarray
        Refined atomic positions of the final minimum (if matched)
    E_saddle : float
        Potential energy at the saddle point.
    dE_forward : Optional[float]
        Refined forward energy barrier (if matched).
    num_reference_event : Optional[int]
        Index of the corresponding reference event (if matched).
    refined: Optional[str]
        If the event has been refined (T: True, F: False, B: In basin; RT marks
        a refined row recycled from a previous step)
    neighbors : Optional[np.ndarray]
        Atom indices that `saddle_positions` and `min2_positions` are ordered by
        (the rcut neighbors of the central atom when the event was refined).
    """

    central_atom_index: int
    saddle_positions: np.ndarray
    E_saddle: float
    min2_positions: Optional[np.ndarray] = None
    dE_forward: Optional[float] = None
    num_reference_event: Optional[int] = None
    refined: Optional[str] = None
    neighbors: Optional[np.ndarray] = None


@dataclass
class ReconstructionOutput:
    """Store the result of a reconstruction"""

    min1_positions: np.ndarray
    saddle_positions: np.ndarray
    min2_positions: np.ndarray
    min2_etot: float


@dataclass
class BasinSelectorOutput:
    """ "Store the result of the selector"""

    t_exit: float
    exit_state: int


@dataclass
class BasinExitTimeSolverOutput:
    """Sotre the results of exit time solver"""

    t_exit: float


@dataclass
class BasinOutput:
    """Store the results of the basin."""

    initial_system_positions: np.ndarray
    central_atom: int
    saddle_positions: np.ndarray
    final_positions: np.ndarray
    neighbors: np.ndarray
    energy_barrier: float
    k_tot: float
    t_exit: float
    exit_state: int
    from_state: int
    num_reference_event: int


@dataclass
class AtomicEnvironmentInfo:
    """Store informations on atomic environments for one KMC step.

    Attributes
    ----------
    total_atomic_environments_encounter : int
        Total unique atomic environments seen so far.
    n_current_atomic_environments : int
        Number of environments in the current configuration.
    n_new_atomic_environments : int
        Number of new environments discovered in the last step.
    atoms_grouped_by_environment : list[list[int]]
        List of atom index groups sharing identical environments.

    """

    total_atomic_environments_encounter: int = 0
    n_current_atomic_environments: int = 0
    n_new_atomic_environments: int = 0
    atoms_grouped_by_environment: list[list[int]] = field(default_factory=list)


@dataclass
class ReferenceEventSearchInfo:
    """Summary of the outcomes of reference event search attempts.

    Attributes
    ----------
    total_event_searches : int
        Total number of event search attempts performed.
    n_successes : int
        Number of successful event searches.
    n_fails : dict[str, int]
        Dictionary mapping failure reasons (as strings) to the number of occurrences.

    """

    total_event_searches: int
    n_successes: int
    n_fails: dict[str, int]


@dataclass
class ReferenceValidEventsInfo:
    """Summary of valid and invalid events found during reference analysis.

    Attributes
    ----------
    n_valid_events : int
        Number of events considered valid.
    invalid_events : dict[str, int]
        Dictionary mapping invalidity reasons (as strings) to the number of corresponding events.

    """

    n_valid_events: int
    invalid_events: dict[str, int]


@dataclass
class RefinementsInfo:
    """Statistics related to event refinement attempts.

    Attributes
    ----------
    n_attempts : int
        Total number of refinement attempts.
    n_sucesses : int
        Number of successful refinements.
    n_fails : dict[str, int]
        Dictionary mapping refinement failure reasons.
    n_partn_jobs : int
        Refinements sent to pARTn (engine retries count as one).
    n_generic : int
        Successes that kept the reference barrier (above e_thr, not refined).
    e_thr : float
        Barrier threshold (eV) above which events were not refined.
    failures : list[dict]
        One record per failed attempt: error type, reference event, central
        atom, symmetry index, reference barrier and, when available, refined
        barrier, matching score and the last pARTn error code and message.

    """

    n_attempts: int
    n_sucesses: int
    n_fails: dict[str, int]
    n_partn_jobs: int
    n_generic: int
    e_thr: float
    failures: list[dict]

    def summary(self) -> str:
        """Return a one-line summary of the pARTn refinements for pykmc.log."""
        n_psr = (
            self.n_fails["no_match_found"]["n"]
            + self.n_fails["matching_score_>_matching_threshold"]["n"]
        )
        n_accepted = self.n_sucesses - self.n_generic
        n_jobs = self.n_partn_jobs
        rate = f"{100 * n_accepted / n_jobs:.1f}%" if n_jobs else "n/a"
        return (
            f"Refinements accepted: {n_accepted}/{n_jobs} ({rate}), "
            f"{n_psr} PSR rejections, {self.n_generic} generic events"
        )


@dataclass
class EventsInfo:
    """Active events informations."""

    types: list[str]
    central_atom: list[int]
    initial_topologies: list[str]
    reference_events: list[int]
    dE_forward: list[float]
    dE_backward: list[float]
    dE_asym: list[float]
    k: list[float]
    dra_i: list[float]
    dra_f: list[float]
    refined: list[str]

    def output_msg(self, selected_event: int) -> tuple[int, str]:
        """Build the events table sorted by increasing forward energy barrier.

        Parameters
        ----------
        selected_event : int
            Index of the selected event in the unsorted events.

        Returns
        -------
        tuple[int, str]
            Index of the selected event in the sorted table, and the table as a string.

        """
        df = pd.DataFrame(
            {
                "Types": self.types,
                "Central Atom": self.central_atom,
                "Ref Event": self.reference_events,
                "dE forward": self.dE_forward,
                "dE backward": self.dE_backward,
                "dE asym": self.dE_asym,
                "k": self.k,
                "dra_i": self.dra_i,
                "dra_f": self.dra_f,
                "Refined": self.refined,
            }
        ).reset_index(drop=True)
        # Sort by increasing energy barrier and renumber the rows
        df = df.sort_values("dE forward", kind="stable")
        sorted_selected_event = df.index.get_loc(selected_event)
        df = df.reset_index(drop=True)
        return sorted_selected_event, df.to_string(index=True)


@dataclass
class KMCLoopInfo:
    """Store summary information for a full KMC step.

    With metadata on atomic environments, valid events, refinement attempts.

    """

    step: int = 0
    atomic_environment_info: AtomicEnvironmentInfo = None
    reference_event_searches_info: ReferenceEventSearchInfo = None
    valid_event_info: ReferenceValidEventsInfo = None
    refinements_info: RefinementsInfo = None

    def output_msg(self) -> str:
        """Return a YAML-formatted summary of the loop info for logging purposes.

        Returns
        -------
        str
            YAML string.

        """
        cleaned = clean_dict(asdict(self))
        return yaml.dump(
            cleaned,
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
            explicit_start=True,
            Dumper=CustomDumper,
        )


class CustomDumper(yaml.Dumper):
    """YAML dumper class that forces proper indentation and formatting."""

    def increase_indent(self, flow: bool = False, indentless: bool = False) -> None:
        """Increase indentation level for nested YAML structures.

        Overrides the default behavior to ensure proper formatting of
        nested mappings and sequences in block style.

        Parameters
        ----------
        flow : bool, optional
            Whether to use flow style (default: False).
        indentless : bool, optional
            Whether to omit indentation on the first level (ignored here).

        Returns
        -------
        None

        """
        return super().increase_indent(flow, indentless)


# Custom representer to force inner lists to be in flow style
def represent_list_preserve_flow(
    dumper: yaml.Dumper, data: list
) -> yaml.nodes.SequenceNode:
    """Represent lists in YAML with inline (flow) style if they contain only integers.

    Ensures that short lists (e.g., atom indices) are rendered inline
    for compact and readable YAML output.

    Parameters
    ----------
    dumper : yaml.Dumper
        The YAML dumper instance.
    data : list
        The list to represent.

    Returns
    -------
    yaml.nodes.SequenceNode
        YAML node representing the sequence.

    """
    if all(isinstance(i, int | float) for i in data):
        return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data)


# custom representer for lists
CustomDumper.add_representer(list, represent_list_preserve_flow)


def clean_dict(d: dict | list) -> dict | list:
    """Recursively remove empty or None fields from a dictionary or list.

    Parameters
    ----------
    d : dict or list
        The input structure to clean.

    Returns
    -------
    dict or list
        Cleaned structure.

    """
    if isinstance(d, dict):
        return {k: clean_dict(v) for k, v in d.items() if v not in (None, [], {}, "")}
    elif isinstance(d, list):
        return [clean_dict(v) for v in d if v not in (None, [], {}, "")]
    return d
