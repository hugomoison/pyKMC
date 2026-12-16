"""Active volume setup and pARTn calls restricted to it."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from ase.cell import Cell
from ase.geometry import find_mic
from ..region import CoreShellParams, Region

if TYPE_CHECKING:
    from ..config import Config
    from ..engine.lammps import LammpsEngine


def make_AV(engine: LammpsEngine, engine_buffer_ids: np.ndarray) -> None:
    """Freeze the buffer atoms, given by their 1-based LAMMPS IDs."""
    if len(engine_buffer_ids):
        engine.command(f"group buffer id {' '.join(map(str, engine_buffer_ids))}")
        engine.command("fix f_buffer buffer setforce 0.0 0.0 0.0")
    else:
        engine.command("group buffer empty")
        engine.command("fix f_buffer buffer setforce 0.0 0.0 0.0")
        print("No buffer atoms defined")

    engine.command("run 0 post no")


def reset(
    engine: LammpsEngine,
    positions: np.ndarray,
    types: np.ndarray,
    cell: np.ndarray,
    species: list[str] | np.ndarray,
) -> None:
    """Clear the LAMMPS instance and rebuild it with the active volume atoms only.

    The box is rebuilt by the engine itself, as for the full system.
    ``species`` is the full-system species list: the active volume can miss a
    species, and the LAMMPS types must keep the full-system numbering (a
    multi-element ``pair_coeff`` such as ``eam/alloy`` needs every type).
    """
    engine.command("clear")
    engine.initialize_parameters()
    engine.initialize_system(
        types=types,
        positions=positions,
        cell=Cell.new(cell),
        pbc=[True, True, True],
        species=species,
    )
    engine.initialize_potential()
    engine.command("comm_style tiled")
    engine.command("balance 1.1 rcb")
    engine.command("neigh_modify every 1 delay 0 check yes")
    engine.command("fix 1 all setforce 0.0 0.0 0.0")
    engine.command("run 0")
    engine.command("unfix 1")


def partn_search_AV(
    engine: LammpsEngine,
    central_atom_idx: int,
    positions: np.ndarray,
    cell: np.ndarray,
    type: list[str] | np.ndarray,
    rmov: float,
    rbuff: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rebuild the engine box with only the active volume around `central_atom_idx`.

    The active volume is a ``core_shell`` region around the central atom
    (minimum image): the core of radius ``rmov`` holds the movable atoms, the
    shell of thickness ``rbuff`` the fixed buffer.

    Returns
    -------
    atom_map : np.ndarray, shape (M,)
        Sorted full-system indices of the active volume atoms. The atom
        ``atom_map[i]`` has the LAMMPS ID ``i + 1``.
    central_lammps_id : np.ndarray, shape (1,)
        LAMMPS ID of the central atom.

    """
    av = Region.create(
        "core_shell",
        config=CoreShellParams(
            center_atom=central_atom_idx, core_radius=rmov, shell_thickness=rbuff
        ),
    ).compute(positions, cell=cell)
    atom_map = np.asarray(av.select("inside"))
    # The shell of the region is the fixed buffer. atom_map is sorted and
    # contains it: searchsorted gives the position of each buffer atom in the
    # active volume.
    buffer_ids = np.searchsorted(atom_map, av.select("shell")) + 1

    reset(engine, positions[atom_map], np.asarray(type)[atom_map], cell, species=type)
    make_AV(engine, buffer_ids)
    return atom_map, np.flatnonzero(atom_map == central_atom_idx) + 1


def partn_refine_AV(
    engine: LammpsEngine,
    config: Config,
    central_atom_idx: int,
    positions: np.ndarray,
    cell: np.ndarray,
    type: list[str] | np.ndarray,
    saddle_idx: list[int] | np.ndarray,
    saddle_positions: np.ndarray,
    rmov: float,
    rbuff: float,
    debug: bool = False,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Compute the saddle energy of an event inside an active volume.

    Build an active volume around the central atom and set its positions to the
    saddle ones.

    ``rmov`` and ``rbuff`` are the active volume radii (see :func:`partn_search_AV`).
    With ``debug``, the energy of the active volume is printed before and after
    a short minimization, to check that the active volume is large enough.
    """
    atom_map, central_lammps_id = partn_search_AV(
        engine, central_atom_idx, positions, cell, type, rmov, rbuff
    )
    av_positions = positions[atom_map]

    if debug:
        E_before = engine.get_potential_energy()
        engine.command("min_style {}".format(config.lammps.min_style))
        engine.command("minimize 1.0e-6 1.0e-8 10 10")
        E_init = engine.get_potential_energy()
        print("Before minimization: ", E_before, "After minimization: ", E_init)
        print("% Difference:", abs((E_before - E_init) / E_init * 100), "%")
    else:
        E_init = engine.get_potential_energy()

    core_idx = []
    core_ids = []
    for i, atom_idx in enumerate(saddle_idx):
        index = int(
            np.where(atom_map == atom_idx)[0].item()
        )  # index in atom map where this value is true
        av_positions[index] = saddle_positions[i]
        core_idx.append(index)  # Atom id
        core_ids.append(index + 1)
    engine.set_positions(av_positions)

    engine.command("fix 1 all setforce 0.0 0.0 0.0")
    engine.command("run 0")
    engine.command("unfix 1")

    # Want to minimize initially to speed up refinement process
    engine.command(f"group core id {' '.join(map(str, core_ids))}")
    engine.command("fix f_core core setforce 0.0 0.0 0.0")
    engine.command("min_style {}".format(config.lammps.min_style))
    engine.command("minimize {}".format(config.lammps.frz_min))
    engine.command("unfix f_core")

    return E_init, atom_map, central_lammps_id


def position_results_AV(
    atom_map: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray,
    min1positions: np.ndarray,
    min2positions: np.ndarray,
    saddlepositions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Map the active volume results of an event search back to the full system.

    ``min1positions``, ``min2positions`` and ``saddlepositions`` are the
    active volume positions returned by pARTn, already converted to the
    frame of the system (``LammpsEngine._positions_from_lammps``). Atom ``i``
    of the active volume is atom ``atom_map[i]`` of the full system; the
    atoms outside the active volume keep their ``positions``.

    The minima are in pARTn's order. The caller orients the event from the
    minimum closer to the starting configuration, which may be the second one,
    and swaps the two move atoms with the minima.

    Returns
    -------
    min1, min2, saddle : np.ndarray, shape (N, 3)
        Full-system positions at the two minima and at the saddle.
    index1_move, index2_move : int
        Full-system indices of the atoms that move the most between the first
        minimum and the saddle, and between the second minimum and the saddle.
    """
    # find the atom that moves the most from each minimum; minimum image, as
    # pARTn returns wrapped coordinates and the atom that hops may cross the
    # cell boundary
    _, dist = find_mic(min1positions - saddlepositions, cell, pbc=True)
    index1_move_mapped = atom_map[np.argmax(dist)]
    _, dist = find_mic(min2positions - saddlepositions, cell, pbc=True)
    index2_move_mapped = atom_map[np.argmax(dist)]

    min1positions_mapped = positions.copy()
    min2positions_mapped = positions.copy()
    saddlepositions_mapped = positions.copy()
    min1positions_mapped[atom_map] = min1positions
    min2positions_mapped[atom_map] = min2positions
    saddlepositions_mapped[atom_map] = saddlepositions

    return (
        min1positions_mapped,
        min2positions_mapped,
        saddlepositions_mapped,
        index1_move_mapped,
        index2_move_mapped,
    )
