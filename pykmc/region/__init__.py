"""Selection of atoms by type, index and geometric region."""

from .labels import Label, LabelName
from .strategies import RegionStrategy
from .strategies.box import BoxParams
from .strategies.core_shell import CoreShellParams
from .strategies.plane import PlaneParams
from .strategies.shell import ShellParams
from .strategies.sphere import SphereParams
from .region import Region

__all__ = [
    "Label",
    "LabelName",
    "Region",
    "RegionStrategy",
    "SphereParams",
    "ShellParams",
    "CoreShellParams",
    "BoxParams",
    "PlaneParams",
]
