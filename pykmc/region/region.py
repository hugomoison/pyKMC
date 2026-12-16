"""Selection of atoms by type, index and geometric region."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from .labels import Label, LabelName
from .strategies import RegionStrategy


class Region:
    """Select atoms by type, index or geometric shape, with union semantics.

    An atom is in the region if its type is in `types`, OR its index is in
    `indices`, OR it lies in at least one of the shapes (or outside of all of
    them when `invert` is True).

    Each atom gets a :class:`~pykmc.region.Label`: its zone in the region.
    :meth:`compute` evaluates the labels for given positions and keeps them;
    :meth:`select` then returns the atoms of a zone, given by its name::

        av = Region.create("core_shell", config=...).compute(positions, cell=cell)
        everything = av.select("inside")
        shell = av.select("shell")

    The labels are those of the positions given to the last :meth:`compute`
    call: call it again whenever the positions change.

    When an atom lies in several shapes, the first shape of the list gives its
    label. With `invert`, an atom outside of all shapes is ``INSIDE`` and the
    others ``OUTSIDE``: sub-zones are lost. Atoms selected by `types` or
    `indices` are ``INSIDE``, unless a shape already gave them a label.

    Parameters
    ----------
    strategy : RegionStrategy or Iterable[RegionStrategy], optional
        Geometric shape, or several shapes whose union is used. When None or
        empty, only `types` and `indices` select atoms.
    types : Iterable[str], optional
        Chemical symbols to select.
    indices : Iterable[int], optional
        0-based atom indices to select. Indices outside ``[0, N)`` are ignored.
    invert : bool, optional
        Select the atoms outside the union of the shapes instead of inside it.
        It does not apply to `types` and `indices`.

    """

    def __init__(
        self,
        strategy: RegionStrategy | Iterable[RegionStrategy] | None = None,
        types: Iterable[str] = (),
        indices: Iterable[int] = (),
        invert: bool = False,
    ) -> None:
        if strategy is None:
            self._strategies: tuple[RegionStrategy, ...] = ()
        elif isinstance(strategy, RegionStrategy):
            self._strategies = (strategy,)
        else:
            self._strategies = tuple(strategy)
        self.types = frozenset(types)
        self.indices = tuple(indices)
        self.invert = invert
        self._labels: np.ndarray | None = None

    def compute(
        self,
        positions: np.ndarray,
        atom_types: list[str] | None = None,
        cell: np.ndarray | None = None,
    ) -> Region:
        """Evaluate and keep the label of each atom, then return the region.

        Parameters
        ----------
        positions : np.ndarray, shape (N, 3)
            Cartesian positions.
        atom_types : list[str], optional
            Chemical symbol of each atom. Required when `types` is not empty.
        cell : np.ndarray, shape (3, 3), optional
            Simulation cell. When given, the shapes are evaluated with periodic
            boundary conditions.

        Returns
        -------
        Region
            This region, to chain with :meth:`select`.

        Raises
        ------
        ValueError
            If `types` is not empty and `atom_types` is None.

        """
        n = len(positions)
        labels = np.full(n, Label.OUTSIDE, dtype=np.int8)

        if self._strategies:
            for strategy in self._strategies:
                # Atoms not labeled yet by a previous shape.
                free = labels == Label.OUTSIDE
                if not free.any():
                    break
                # Only these atoms take the label of this shape: an atom in
                # several shapes keeps the label of the first one.
                labels[free] = strategy.labels(positions, cell)[free]
            if self.invert:
                labels = np.where(
                    labels == Label.OUTSIDE, Label.INSIDE, Label.OUTSIDE
                ).astype(np.int8)

        extra = np.zeros(n, dtype=bool)
        if self.types:
            if atom_types is None:
                raise ValueError("Selecting atoms by type requires atom_types.")
            extra = np.isin(atom_types, list(self.types))
        if self.indices:
            idx = np.asarray(self.indices, dtype=int)
            extra[idx[(idx >= 0) & (idx < n)]] = True
        labels[extra & (labels == Label.OUTSIDE)] = Label.INSIDE

        self._labels = labels
        return self

    @property
    def labels(self) -> np.ndarray:
        """Label of each atom from the last :meth:`compute`, int8 of shape (N,).

        Raises
        ------
        RuntimeError
            If :meth:`compute` has not been called.

        """
        if self._labels is None:
            raise RuntimeError("Region.compute() must be called before reading labels.")
        return self._labels

    def select(self, label: LabelName | Label) -> list[int]:
        """Return the sorted indices of the atoms in the zone `label`.

        ``"inside"`` returns the whole region, sub-zones included. Any other
        label returns exactly the atoms with that label.

        Parameters
        ----------
        label : {"outside", "inside", "shell", "core"} or Label
            Zone to select, by its name (any case). A :class:`Label` member
            is accepted too.

        Raises
        ------
        RuntimeError
            If :meth:`compute` has not been called.
        ValueError
            If `label` is not a known label.

        """
        label = Label.parse(label)
        if label == Label.INSIDE:
            mask = self.labels != Label.OUTSIDE
        else:
            mask = self.labels == label
        return np.flatnonzero(mask).tolist()

    @classmethod
    def create(
        cls,
        style: str | None,
        *,
        types: Iterable[str] = (),
        indices: Iterable[int] = (),
        invert: bool = False,
        **kwargs: Any,
    ) -> "Region":
        """Build a Region wired with the requested strategy.

        Parameters
        ----------
        style : str or None
            Name of the registered strategy (e.g. "sphere"). When None, only
            `types` and `indices` select atoms and `kwargs` are ignored.
        types, indices, invert
            See :class:`Region`.
        **kwargs
            Forwarded to the strategy's constructor (e.g. ``config=...``).

        """
        return cls(
            strategy=None if style is None else RegionStrategy.create(style, **kwargs),
            types=types,
            indices=indices,
            invert=invert,
        )
