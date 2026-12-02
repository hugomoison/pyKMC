# Region module

[TOC]

The `Region` module selects atoms by chemical type, by index, or by a geometric shape (sphere, shell, core and shell, box, plane). It answers a single question: _given the current positions, in which zone of this region is each atom?_

## Why this module exists

Several parts of pyKMC need to select a subset of atoms:

- `[inactive_atoms]`: atoms on which no event search can be centered.
- `[frozen_atoms]`: atoms held fixed (`fix setforce 0.0 0.0 0.0`) during event searches and refinements.
- Active volumes: the atoms around a central atom that are simulated, split into movable atoms and a frozen buffer.

The module follows the [facade/strategy architecture](dev_strategy_pattern.md): each shape is a strategy.
## Architecture

```mermaid
graph LR;
A("Region.create(style, config=...)")
--> B("<br>Region (facade)<br>types | indices | strategy<br>invert<br>compute() / select(label)<br>");
B --> C("<br>RegionStrategy ABC<br>contains(positions, cell)<br>labels(positions, cell)<br>");
subgraph registry["shape registry with auto-discovery"]
C --> D["Sphere<br>'sphere'"];
D --> E["Shell<br>'shell'"];
D --> H["CoreShell<br>'core_shell'<br>labels(): core / shell"];
C --> F["Box<br>'box'"];
C --> G["Plane<br>'plane'"];
end
```

```
pykmc/region/
  region.py             # Region facade
  labels.py             # Label (zones convention), LabelName
  strategies/
    base.py             # RegionStrategy(Registrable, root=True)
    sphere.py           # Sphere, SphereConfig
    shell.py            # Shell(Sphere), ShellConfig
    core_shell.py       # CoreShell(Sphere), CoreShellConfig
    box.py              # Box, BoxConfig
    plane.py            # Plane, PlaneConfig
```

The responsibilities are split as follows:

- A **strategy** (`RegionStrategy`) only answers the geometric question: `contains(positions, cell=None)` returns a boolean mask of shape `(N,)`, and `labels(positions, cell=None)` the zone of each position (by default `inside` where `contains` is True, `outside` elsewhere).
- The **facade** (`Region`) combines the shape with selection by `types` and `indices`, applies the `invert` flag, keeps the labels computed for given positions and selects the atoms of a zone.

## Labels

Each atom gets a label, its zone in the region. The labels are a convention shared by every shape (`pykmc/region/labels.py`):

| Name | Value | Meaning |
|---|---|---|
| `outside` | 0 | not in the region |
| `inside` | 1 | in the region; asking for it returns the whole region, sub-zones included |
| `shell` | 2 | generic sub-zone: outer layer |
| `core` | 3 | generic sub-zone: inner core |

The labels are hierarchical: each atom carries its most precise label, and `inside` covers every sub-zone. A shape without sub-zones (`sphere`, `shell`, `box`, `plane`) gives only `outside` or `inside`. `shell` and `core` are not specific to `core_shell`: any shape made of an inner core and an outer layer uses them. They are geometric: the caller gives them their meaning (for an active volume, the core holds the movable atoms and the shell the fixed buffer).

Note that the `shell` **shape** has no sub-zones: it gives `inside`, not the `shell` label, so `Region.create("shell", ...).compute(...).select("shell")` is empty. Use `select("inside")`.

Values 0 to 3 are reserved. A new kind of sub-zone takes the next free value (4, 5, ...) in `Label`, and its name is added to `LabelName`.

## Usage

`compute()` evaluates the labels for the given positions, keeps them and returns the region; `select(label)` then returns the sorted indices of the atoms of a zone, given by its name:

```python
from pykmc.region import Region, SphereParams

# Sphere of radius 6 Å around atom 12, with periodic boundary conditions
region = Region.create("sphere", config=SphereParams(center_atom=12, radius=6.0))
idx = region.compute(positions, cell=cell).select("inside")
```

| Method | Returns |
|---|---|
| `compute(positions, atom_types=None, cell=None)` | the region itself, to chain with `select` |
| `select(label)` | sorted `list[int]` of the atoms in the zone `label` |
| `labels` (property) | `np.ndarray[int8]` of shape `(N,)`, the label of each atom |

- `label` is required, and given by its name (`"outside"`, `"inside"`, `"shell"`, `"core"`, any case). An unknown name raises a `ValueError`.
- The labels are those of the positions given to the last `compute()` call: call it again whenever the positions change. `select` and `labels` raise a `RuntimeError` if `compute()` has never been called.
- `atom_types` is required only when the region selects by `types`, otherwise a `ValueError` is raised.

From the input file, `AtomicEnvironment.compute_region` passes the `RegionConfig` (`[inactive_atoms]`/`[frozen_atoms]`) directly to `Region.create(config.region_type, config=config, types=..., indices=..., invert=config.side == "outside")`; `style=None` selects by `types`/`indices` only. From code, `Region.create` with the shape's `Params` dataclass (`SphereParams`, `ShellParams`, `CoreShellParams`, `BoxParams`, `PlaneParams`). Each shape checks its parameters when it is built.

### Core and shell: one distance computation, two layers

`core_shell` is a sphere of radius `core_radius + shell_thickness`. Its labels are `core` for the core (`d <= core_radius`) and `shell` for the shell (`core_radius < d <= core_radius + shell_thickness`), from a single distance computation:

```python
from pykmc.region import CoreShellParams, Region

# Active volume: movable core of radius rmov, fixed buffer of thickness rbuff
av = Region.create(
    "core_shell",
    config=CoreShellParams(center_atom=12, core_radius=rmov, shell_thickness=rbuff),
).compute(positions, cell=cell)
everything = av.select("inside")   # core + shell
movable = av.select("core")
buffer = av.select("shell")
```

The geometry of the active volume lives here; `pykmc/activevolume/active_volume.py` (`partn_search_AV`) only passes the selected atoms and the buffer (the `shell` atoms) to the engine.

## Selection rules

**Union.** An atom is in the region if its type is in `types`, OR its index is in `indices`, OR it is in the shape. `Region(strategy=...)` also accepts a list of strategies: the atom is then in the region if it is in at least one of them. When an atom lies in several shapes, **the first shape of the list gives its label**. Atoms selected by `types` or `indices` are `inside`, unless a shape already gave them a label. For anything more complex (intersection, per-shape inversion), combine the selections of several `Region` yourself.

**Inversion.** `invert=True` (`side = outside` in the input file) selects the atoms outside the shape (outside all of them for a list): they become `inside`, and the atoms in the shape `outside`. Sub-zones are lost. It applies to the shape only, never to `types` and `indices`.

**Bounds are included**, except the inner bound of a shell: a sphere of radius `r1` and a shell `(r1, r2)` split a sphere of radius `r2` without overlap.

**Shapes.**

| Shape | Config attributes | Inside when |
|---|---|---|
| `sphere` | `center` or `center_atom`, `radius` | `d <= radius` |
| `shell` | `center` or `center_atom`, `radius`, `inner_radius` | `inner_radius < d <= radius` |
| `core_shell` | `center` or `center_atom`, `core_radius`, `shell_thickness` | `d <= core_radius + shell_thickness` (`core` / `shell`, see above) |
| `box` | `lo`, `hi` | `lo <= x, y, z <= hi` |
| `plane` | `normal` (`x`, `y`, `z`), `threshold`, `side` (`above`, `below`) | coordinate `>=` (above) or `<=` (below) `threshold` |

For a plane, `side` chooses the half-space and is read by the strategy itself; `outside` is not allowed.

**Periodic boundary conditions.** Without `cell`, positions are used as they are. With `cell` (shape `(3, 3)`), periodicity is applied in the three directions:

- `sphere`, `shell` and `core_shell` use the minimum image distance to the center;
- `box` and `plane` first wrap the positions back into the cell, so the box or the plane is expected to lie inside the cell.

## Adding a shape

**1.** Create `pykmc/region/strategies/my_shape.py`:

```python
from typing import Protocol

import numpy as np

from .base import RegionStrategy


class MyShapeConfig(Protocol):
    my_param: float


class MyShape(RegionStrategy):
    name = "my_shape"

    def __init__(self, config: MyShapeConfig) -> None:
        self.config = config

    def contains(
        self, positions: np.ndarray, cell: np.ndarray | None = None
    ) -> np.ndarray:
        """Return True for positions inside the shape."""
        ...
```

`Region.create("my_shape", config=...)` works immediately, with no other step. The default `labels()` gives `inside`/`outside` from `contains`. A shape with sub-zones overrides `labels()` and returns a `Label` value per position (e.g. `Label.CORE` and `Label.SHELL`), adding a new member to `Label` (value 4 or more) and its name to `LabelName` if no existing label fits.

**2.** To make the shape available from the input file, add `"my_shape"` to `RegionConfig.region_type`, add its parameters to `RegionConfig` and their checks to `RegionConfig.check_fields` in `pykmc/config.py`, then regenerate `docs/parameters_details.md`.

**3.** Add tests in `tests/region/`, including a case at the bound and a case with `cell`.
