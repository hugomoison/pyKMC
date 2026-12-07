"""Atoms present and displaced in an HTST Hessian calculation."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from pykmc.region import Region, SphereParams


@dataclass(frozen=True)
class HessianRegion:
    """Atom sets of one Hessian calculation.

    `present` holds the sorted global indices of the atoms built into the scratch
    engine. `displaced` holds the sorted positions within `present` of the atoms the
    Hessian displaces (global indices `present[displaced]`); the other present atoms
    stay fixed. `n_zero_modes` is 3 (the translations) when every atom of the system
    is displaced, else 0.
    """

    present: np.ndarray
    displaced: np.ndarray
    n_zero_modes: int


def build_region(
    positions: np.ndarray,
    cell: np.ndarray,
    center_index: int,
    r_displaced: float,
    r_present: float,
) -> HessianRegion:
    """Select the atoms present and displaced in a Hessian calculation.

    Both sets are spheres around atom `center_index` of `positions` (N, 3), of radii
    `r_present` and `r_displaced`, with minimum-image distances in the orthogonal
    `cell`.
    """

    def sphere(radius: float) -> np.ndarray:
        region = Region.create(
            "sphere", config=SphereParams(center_atom=center_index, radius=radius)
        )
        return np.asarray(region.select(positions, cell=cell), dtype=np.int64)

    present = sphere(r_present)
    displaced = np.searchsorted(present, sphere(r_displaced)).astype(np.int64)
    return HessianRegion(
        present, displaced, 3 if displaced.size == len(positions) else 0
    )


def wrapped_on_open_axis(
    region: HessianRegion,
    geometries: Any,
    start_positions: np.ndarray,
    cell: np.ndarray,
    pbc: Any,
) -> bool:
    """Tell whether a geometry was wrapped across a non-periodic axis.

    The full-size `geometries` of a reference event (saddle and minima) are
    recentred with a periodic wrap on every axis. Along a non-periodic axis, the
    wrapped present atoms sit one cell length away from the others, compared with
    `start_positions` (N, 3), the system the event was searched from.
    """
    cell = np.asarray(cell)
    for axis in range(3):
        if pbc[axis]:
            continue
        for geometry in geometries:
            shift = (
                geometry[region.present, axis] - start_positions[region.present, axis]
            )
            if shift.max() - shift.min() > cell[axis, axis] / 2:
                return True
    return False


def frozen_overlap(region: HessianRegion, frozen_ids: np.ndarray) -> int:
    """Count the frozen atoms among the displaced atoms of `region`.

    Frozen atoms that are only present (never displaced) do not count.
    """
    return int(np.intersect1d(region.present[region.displaced], frozen_ids).size)
