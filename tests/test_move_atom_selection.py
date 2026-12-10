"""The move atom of a searched event is picked from minimum-image displacements.

pARTn returns wrapped coordinates, so an atom that hops across a periodic
boundary shows a raw displacement of about one box length. Picking the move atom
from raw displacements discarded that atom and stored the event around a
relaxing neighbour, a second description of a hop already in the table.

Each minimum has its own move atom, measured from that minimum. pARTn's first
minimum may be the final one; keying both directions of a concerted event on the
atom that moves most from pARTn's first minimum stored the same transition under
two atoms.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("lammps")
pytest.importorskip("pypARTn")

from pykmc.activevolume import active_volume as av  # noqa: E402

_CELL = np.diag([10.0, 10.0, 10.0])

# Local (active-volume) indices
_HOPPER, _NEIGHBOUR, _ON_PLANE, _STILL = 0, 1, 2, 3
_START_MOVER, _FINAL_MOVER = 0, 1


def _results(arrays: dict[str, np.ndarray], atom_map, positions):
    """Call ``position_results_AV`` with pARTn's ``tau_*`` arrays."""
    return av.position_results_AV(
        atom_map,
        positions,
        _CELL,
        arrays["tau_min1"],
        arrays["tau_min2"],
        arrays["tau_sad"],
    )


def _boundary_hop() -> dict[str, np.ndarray]:
    """One atom hops 2 Angstrom along y, through the y = 0 face of the box."""
    min1 = np.array(
        [
            [5.0, 9.6, 5.0],  # hopper: 1.0 from the saddle through the boundary
            [5.0, 2.0, 5.0],  # neighbour: relaxes by 0.17
            [0.0, 5.0, 5.0],  # sits on the x = 0 face, written as x = 0
            [7.0, 7.0, 7.0],  # does not move
        ]
    )
    saddle = min1.copy()
    saddle[_HOPPER] = [5.0, 0.6, 5.0]
    saddle[_NEIGHBOUR] = [5.0, 2.17, 5.0]
    saddle[_ON_PLANE] = [10.0, 5.0, 5.0]  # same site, written as x = L
    min2 = saddle.copy()
    min2[_HOPPER] = [5.0, 1.6, 5.0]
    min2[_ON_PLANE] = [0.0, 5.0, 5.0]  # same site, written as x = 0 again
    return {"tau_min1": min1, "tau_sad": saddle, "tau_min2": min2}


def _concerted_move_found_from_the_end() -> dict[str, np.ndarray]:
    """Two atoms move together; pARTn's first minimum is the final state.

    From the start to the saddle atom 0 moves most (0.6 against 0.25); from the
    saddle to the final state atom 1 moves most (0.9 against 0.2).
    """
    start = np.array([[5.0, 5.0, 5.0], [7.0, 5.0, 5.0], [2.0, 2.0, 2.0]])
    saddle = start.copy()
    saddle[_START_MOVER, 0] += 0.6
    saddle[_FINAL_MOVER, 0] += 0.25
    final = saddle.copy()
    final[_START_MOVER, 0] += 0.2
    final[_FINAL_MOVER, 0] += 0.9
    return {"tau_min1": final, "tau_sad": saddle, "tau_min2": start}


def test_move_atom_is_the_atom_that_hops_across_the_boundary() -> None:
    """The hopping atom is found although its raw displacement is 9 Angstrom."""
    atom_map = np.array([7, 3, 5, 1])
    positions = np.zeros((8, 3))

    *_, index1_move, index2_move = _results(_boundary_hop(), atom_map, positions)

    assert index1_move == atom_map[_HOPPER]
    assert index2_move == atom_map[_HOPPER]


def test_move_atom_ignores_an_atom_rewrapped_onto_the_opposite_face() -> None:
    """A site written as 0 in one array and L in the other has not moved."""
    arrays = _boundary_hop()
    arrays["tau_sad"][_HOPPER] = arrays["tau_min1"][_HOPPER]  # nobody hops
    atom_map = np.array([7, 3, 5, 1])

    *_, index1_move, _ = _results(arrays, atom_map, np.zeros((8, 3)))

    assert index1_move == atom_map[_NEIGHBOUR]


def test_active_volume_move_atom_is_picked_from_each_minimum() -> None:
    """An active-volume event has one move atom per minimum, in pARTn's order.

    Gap: in a single-atom hop the same atom moves most on both sides of the
    saddle, so the vacancy examples pass with one key for both minima.
    """
    atom_map = np.array([7, 3, 5])

    *_, index1_move, index2_move = _results(
        _concerted_move_found_from_the_end(), atom_map, np.zeros((8, 3))
    )

    assert index1_move == atom_map[_FINAL_MOVER]
    assert index2_move == atom_map[_START_MOVER]
