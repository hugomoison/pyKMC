"""Failed refinements reported in pykmc.info and the pykmc.log summary line."""

from concurrent.futures import Future
from unittest.mock import Mock

import numpy as np
import pandas as pd
import yaml

from pykmc.info_simulation import info_refinement_failure, info_refinements
from pykmc.psr import PointSetRegistration, PSRError, PSROutput
from pykmc.refinement import Refinement
from pykmc.result import (
    Err,
    ErrorInfo,
    ErrorType,
    EventRefinementOutput,
    KMCLoopInfo,
    Ok,
)
from pykmc.system import System

ALIGNED = Ok(
    PSROutput(
        matching_score=0.0,
        rotation_matrix=np.eye(3),
        translation_matrix=np.zeros(3),
        permutation_matrix=np.array([0]),
    )
)


def _future(result):
    future = Future()
    future.set_result(result)
    return future


def _psr_no_match():
    return Err(ErrorInfo(type=PSRError.NO_MATCH_FOUND, message="no match"))


def _partn_result(E_saddle):
    return Ok(
        EventRefinementOutput(
            central_atom_index=0,
            saddle_positions=np.zeros((1, 3)),
            E_saddle=E_saddle,
            refined="T",
        )
    )


def _refine(config, monkeypatch, barriers, psr_results, partn_results, total_energy):
    """Run `Refinement.execute` on one atom, with one reference event per barrier.

    Returns the refinement info and the number of jobs sent to pARTn.
    """
    xyz = np.zeros((1, 3))
    system = System(
        types=["Cu"], positions=xyz, cell=np.eye(3) * 8, pbc=[True] * 3, index=[0]
    )
    neighbors, environments, manager = Mock(), Mock(), Mock()
    neighbors.get_neighbors.return_value = np.array([0])
    environments.get_atoms_with_id.return_value = [0]
    psr = Mock()
    psr.match_and_check.side_effect = psr_results
    monkeypatch.setattr(PointSetRegistration, "create", lambda *a, **kw: psr)
    manager.partn_refine.side_effect = [_future(r) for r in partn_results]
    config.control.refine_thr = 0.0  # e_thr = lowest barrier + 0.1 eV
    config.eventsearch.active_volume = False
    reference_events = pd.DataFrame(
        [
            dict(
                event_id="env",
                idx_ref=idx_ref,
                k=1.0,
                energy_barrier=barrier,
                initial_positions=xyz,
                saddle_positions=xyz,
                final_positions=xyz,
                types=["Cu"],
                move_atom_idx=0,
                sym_matrix=[np.eye(3)],
                sym_perm=[np.array([0])],
            )
            for idx_ref, barrier in enumerate(barriers)
        ]
    )
    # numpy integers kept in an object column must not reach the YAML
    reference_events["idx_ref"] = pd.Series(
        [np.int64(idx_ref) for idx_ref in range(len(barriers))], dtype=object
    )

    refinement = Refinement(config, Mock(), system, neighbors, environments, manager)
    refinement.execute(reference_events, total_energy=total_energy)
    info = info_refinements(
        refinement.results, refinement.n_partn_jobs, refinement.e_thr
    )
    return info, manager.partn_refine.call_count


def test_failed_refinements_are_identified(config_Cu, monkeypatch):
    """Five reference events on one atom, each ending differently.

    ref 0: rejected by PSR; ref 1: above e_thr, keeps its generic barrier;
    ref 2: refined barrier off by 0.25 eV; ref 3: pARTn fails; ref 4: accepted.
    """
    config_Cu.eventsearch.refined_energy_thr = 0.02
    info, n_calls = _refine(
        config_Cu,
        monkeypatch,
        barriers=[0.05, 0.4, 0.05, 0.05, 0.05],
        psr_results=[_psr_no_match()] + [ALIGNED] * 4,
        partn_results=[
            _partn_result(E_saddle=0.3),
            Err(
                ErrorInfo(
                    type=ErrorType.EVENT_NOT_FOUND,
                    message="no event found",
                    details=(-10, "NUMBER OF STEPS EXCEEDS THE LIMIT"),
                )
            ),
            _partn_result(E_saddle=0.05),
        ],
        total_energy=0.0,
    )

    assert n_calls == info.n_partn_jobs == 3
    assert info.summary() == (
        "Refinements accepted: 1/3 (33.3%), 1 PSR rejections, 1 generic events"
    )
    written = yaml.safe_load(KMCLoopInfo(step=1, refinements_info=info).output_msg())
    assert written["refinements_info"]["e_thr"] == 0.1
    assert written["refinements_info"]["failures"] == [
        {
            "type": "PSRError.NO_MATCH_FOUND",
            "ref_event": 0,
            "central_atom": 0,
            "dE_reference": 0.05,
        },
        {
            "type": "REFINEMENT_INVALID_ENERGY_BARRIER",
            "ref_event": 2,
            "central_atom": 0,
            "sym": 0,
            "dE_reference": 0.05,
            "dE_refined": 0.3,
        },
        {
            "type": "EVENT_NOT_FOUND",
            "ref_event": 3,
            "central_atom": 0,
            "sym": 0,
            "dE_reference": 0.05,
            "partn_code": -10,
            "partn_message": "NUMBER OF STEPS EXCEEDS THE LIMIT",
        },
    ]


def test_rejected_generic_event_is_not_a_partn_job(config_Cu, monkeypatch):
    """A generic event that fails the energy check was never sent to pARTn.

    Without active volume the generic barrier is rebuilt from the total energy,
    so with a zero tolerance float rounding rejects it.
    """
    config_Cu.eventsearch.refined_energy_thr = 0.0
    info, n_calls = _refine(
        config_Cu,
        monkeypatch,
        barriers=[0.05, 0.4],
        psr_results=[_psr_no_match(), ALIGNED],
        partn_results=[],
        total_energy=-10000.0,
    )

    assert n_calls == info.n_partn_jobs == 0
    assert info.summary() == (
        "Refinements accepted: 0/0 (n/a), 1 PSR rejections, 0 generic events"
    )
    assert info.failures[1]["type"] == "REFINEMENT_INVALID_ENERGY_BARRIER"
    assert info.failures[1]["ref_event"] == 1


def test_text_details_do_not_hide_the_failure():
    """Details given as text are not split into a pARTn code and message."""
    err = ErrorInfo(
        type=ErrorType.EVENT_NOT_FOUND,
        message="no event found",
        details="-1",
        variables={"n_ref_event": 3, "central_atom": 4, "sym": 0},
    )
    failure = info_refinement_failure(err)

    assert failure["ref_event"] == 3
    assert "partn_code" not in failure
