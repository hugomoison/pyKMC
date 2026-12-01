"""Sphere split into a core and a shell around it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from .sphere import Sphere, SphereParams


class CoreShellConfig(Protocol):
    """Parameters of a core and its shell.

    Exactly one of `center` and `center_atom` must be set, as for
    :class:`~pykmc.region.strategies.sphere.SphereConfig`.

    Attributes
    ----------
    center : Sequence[float] or None
        Fixed center [x, y, z] (Å).
    center_atom : int or None
        0-based index of the atom used as center. Its position is read each
        time the region is evaluated, so the region follows the atom.
    core_radius : float
        Radius of the core (Å).
    shell_thickness : float
        Thickness of the shell around the core (Å). Zero gives an empty shell.

    """

    center: Sequence[float] | None
    center_atom: int | None
    core_radius: float
    shell_thickness: float


@dataclass(frozen=True, kw_only=True)
class CoreShellParams:
    """Concrete :class:`CoreShellConfig`, to build a core and shell from code.

    Example: ``CoreShellParams(center_atom=12, core_radius=6.0, shell_thickness=4.0)``.
    """

    core_radius: float
    shell_thickness: float
    center: Sequence[float] | None = None
    center_atom: int | None = None


class CoreShell(Sphere):
    """Sphere of radius ``core_radius + shell_thickness``, split into two layers.

    As a shape, it contains the whole sphere. :meth:`partition` also tells the
    core (``d <= core_radius``) from the shell
    (``core_radius < d <= core_radius + shell_thickness``), from a single
    distance computation.

    Unlike ``shell``, which selects only the layer, ``core_shell`` selects the
    whole sphere. Used for active volumes: the core holds the movable atoms and
    the shell the fixed buffer.
    """

    name = "core_shell"

    def __init__(self, config: CoreShellConfig) -> None:
        core_radius = getattr(config, "core_radius", None)
        shell_thickness = getattr(config, "shell_thickness", None)
        if core_radius is None or core_radius <= 0:
            raise ValueError(
                f"core_shell region requires a core_radius > 0, got {core_radius!r}."
            )
        if shell_thickness is None or shell_thickness < 0:
            raise ValueError(
                "core_shell region requires a shell_thickness >= 0, got "
                f"{shell_thickness!r}."
            )
        self.outer_radius = core_radius + shell_thickness
        # Sphere checks the center and stores it; config is then replaced by
        # the core and shell one, which has no `radius`.
        super().__init__(
            SphereParams(
                center=getattr(config, "center", None),
                center_atom=getattr(config, "center_atom", None),
                radius=self.outer_radius,
            )
        )
        self.config = config

    def contains(
        self, positions: np.ndarray, cell: np.ndarray | None = None
    ) -> np.ndarray:
        """Return True for positions in the core or the shell."""
        return self.distances(positions, cell) <= self.outer_radius

    def partition(
        self, positions: np.ndarray, cell: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return which positions lie in the core and which in the shell.

        Parameters
        ----------
        positions : np.ndarray, shape (N, 3)
            Cartesian positions.
        cell : np.ndarray, shape (3, 3), optional
            Simulation cell. When given, the minimum image distance is used.

        Returns
        -------
        core : np.ndarray, shape (N,)
            Boolean mask, True for ``d <= core_radius``.
        shell : np.ndarray, shape (N,)
            Boolean mask, True for ``core_radius < d <= outer_radius``. The
            union of `core` and `shell` is :meth:`contains`.

        """
        dists = self.distances(positions, cell)
        core = dists <= self.config.core_radius
        shell = ~core & (dists <= self.outer_radius)
        return core, shell
