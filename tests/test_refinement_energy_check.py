"""A refined barrier must be finite to reach the active event table."""

import math
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from pykmc.event_table import ActiveEventTable
from pykmc.psr import PointSetRegistration, PSROutput
from pykmc.refinement import Refinement
from pykmc.result import ErrorType, EventRefinementOutput, Ok
from pykmc.system import System

from .conftest import make_rate_constant


def _refine_and_activate(config, monkeypatch, E_saddle):
    """Refine one reference event (0.05 eV) whose pARTn job returns E_saddle.

    Returns the refinement and the active table built from its successes.
    """
    xyz = np.zeros((1, 3))
    system = System(
        types=["Cu"], positions=xyz, cell=np.eye(3) * 8, pbc=[True] * 3, index=[0]
    )
    neighbors, environments, manager = Mock(), Mock(), Mock()
    neighbors.get_neighbors.return_value = np.array([0])
    environments.get_atoms_with_id.return_value = [0]
    psr = Mock()
    psr.match_and_check.return_value = Ok(
        PSROutput(
            matching_score=0.0,
            rotation_matrix=np.eye(3),
            translation_matrix=np.zeros(3),
            permutation_matrix=np.array([0]),
        )
    )
    monkeypatch.setattr(PointSetRegistration, "create", lambda *a, **kw: psr)
    job = Future()
    job.set_result(
        Ok(
            EventRefinementOutput(
                central_atom_index=0,
                saddle_positions=np.zeros((1, 3)),
                E_saddle=E_saddle,
                refined="T",
            )
        )
    )
    manager.partn_refine.return_value = job
    config.control.refine_thr = 0.0  # e_thr = 0.1 eV: the event is refined
    config.eventsearch.active_volume = False
    config.eventsearch.refined_energy_thr = 0.02
    reference_events = pd.DataFrame(
        [
            dict(
                event_id="env",
                idx_ref=0,
                k=1.0,
                energy_barrier=0.05,
                initial_positions=xyz,
                saddle_positions=xyz,
                final_positions=xyz,
                types=["Cu"],
                move_atom_idx=0,
                sym_matrix=[np.eye(3)],
                sym_perm=[np.array([0])],
            )
        ]
    )

    refinement = Refinement(config, Mock(), system, neighbors, environments, manager)
    refinement.execute(reference_events, total_energy=0.0)
    assert manager.partn_refine.call_count == 1

    rate_constant = make_rate_constant(config)
    reference_table = SimpleNamespace(
        table=pd.DataFrame({"idx_ref": [0], "k_pref": [1.0]})
    )
    active_table = ActiveEventTable(config, rate_constant)
    active_table.add_events(refinement.get_successes_results(), reference_table)
    return refinement, active_table


@pytest.mark.parametrize("E_saddle", [math.nan, math.inf, -math.inf])
def test_non_finite_barrier_is_rejected(config_Cu, monkeypatch, E_saddle):
    """NaN > refined_energy_thr is False: the threshold test alone would accept it."""
    refinement, active_table = _refine_and_activate(config_Cu, monkeypatch, E_saddle)

    (result,) = refinement.results
    assert not result.is_ok()
    assert result.err_value().type == ErrorType.REFINEMENT_INVALID_ENERGY_BARRIER
    assert len(active_table.table) == 0


def test_finite_barrier_is_accepted(config_Cu, monkeypatch):
    """A refined barrier within refined_energy_thr of the reference is kept."""
    refinement, active_table = _refine_and_activate(config_Cu, monkeypatch, 0.06)

    (result,) = refinement.results
    assert result.is_ok()
    assert list(active_table.table["energy_barrier"]) == pytest.approx([0.06])
    assert np.isfinite(active_table.table["k"]).all()
