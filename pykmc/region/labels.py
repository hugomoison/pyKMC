"""Labels of the zones of a region."""

from __future__ import annotations

from enum import IntEnum, unique
from typing import Literal

LabelName = Literal["outside", "inside", "buffer", "movable"]
"""Names of the :class:`Label` members, the usual way to ask for a zone."""


@unique
class Label(IntEnum):
    """Zone of an atom in a region, a convention shared by every shape.

    Labels are hierarchical: ``INSIDE`` is the whole region, and the labels
    from ``BUFFER`` on are sub-zones of it. Each atom carries its most precise
    label, so asking for ``INSIDE`` returns the atoms of every sub-zone too.

    - ``OUTSIDE`` (0): not in the region.
    - ``INSIDE`` (1): in the region. A shape without sub-zones (sphere, shell,
      box, plane) gives only ``OUTSIDE`` or ``INSIDE``.
    - ``BUFFER`` (2) and ``MOVABLE`` (3): generic sub-zones, for any region
      that defines a fixed buffer and a movable zone (e.g. ``core_shell``:
      the core is ``MOVABLE``, the shell ``BUFFER``).

    Values 0 to 3 are reserved for these meanings. A new kind of sub-zone
    takes the next free value (4, 5, ...) and its name is added to
    :data:`LabelName`.

    Users ask for a zone by its name (``region.select("buffer")``); the
    members are used inside the package, where the labels are written.
    """

    OUTSIDE = 0
    INSIDE = 1
    BUFFER = 2
    MOVABLE = 3

    @classmethod
    def parse(cls, label: LabelName | Label | int) -> Label:
        """Return the label given as a member, its value or its name (any case)."""
        if isinstance(label, str):
            try:
                return cls[label.upper()]
            except KeyError:
                names = ", ".join(m.name.lower() for m in cls)
                raise ValueError(
                    f"unknown region label {label!r}, expected one of: {names}."
                ) from None
        return cls(label)
