"""Tests for the Region facade and the geometric region strategies."""

from types import SimpleNamespace
from typing import get_args

import numpy as np
import pytest

from pykmc.atomic_environment import AtomicEnvironment
from pykmc.config import RegionConfig
from pykmc.region import (
    BoxParams,
    CoreShellParams,
    Label,
    LabelName,
    PlaneParams,
    Region,
    RegionStrategy,
    ShellParams,
    SphereParams,
)

POSITIONS = np.array(
    [
        [5.0, 5.0, 5.0],  # 0: center
        [6.5, 5.0, 5.0],  # 1: d = 1.5
        [7.0, 5.0, 5.0],  # 2: d = 2.0 (on the sphere)
        [8.0, 5.0, 5.0],  # 3: d = 3.0
        [5.0, 5.0, 9.0],  # 4: d = 4.0, z above
        [0.5, 5.0, 5.0],  # 5: d = 4.5, 1.5 through the x boundary with L = 6
    ]
)
TYPES = ["Fe", "Fe", "O", "Fe", "C", "Fe"]


def sphere(radius: float = 2.0, center=(5.0, 5.0, 5.0)):
    return SimpleNamespace(center=center, radius=radius)


def test_registered_shapes() -> None:
    assert {"sphere", "shell", "core_shell", "box", "plane"} <= set(
        RegionStrategy._registry
    )


def test_unknown_shape_raises() -> None:
    with pytest.raises(ValueError, match="unknown"):
        Region.create("not_a_shape", config=sphere())


def test_sphere_includes_boundary() -> None:
    region = Region.create("sphere", config=sphere(2.0))
    assert region.compute(POSITIONS).select("inside") == [0, 1, 2]


def test_sphere_invert() -> None:
    region = Region.create("sphere", config=sphere(2.0), invert=True)
    assert region.compute(POSITIONS).select("inside") == [3, 4, 5]


def test_sphere_uses_minimum_image_with_cell() -> None:
    cell = np.diag([6.0, 20.0, 20.0])
    region = Region.create("sphere", config=sphere(2.0))
    # Without the cell, atom 5 is at 4.5; across the x boundary it is at 1.5.
    assert 5 not in region.compute(POSITIONS).select("inside")
    assert 5 in region.compute(POSITIONS, cell=cell).select("inside")


def test_shell() -> None:
    config = SimpleNamespace(center=(5.0, 5.0, 5.0), radius=3.0, inner_radius=2.0)
    # Atom 2 lies exactly on inner_radius: excluded. Atom 3 lies on radius: included.
    assert Region.create("shell", config=config).compute(POSITIONS).select(
        "inside"
    ) == [3]


def test_core_shell_contains_the_whole_sphere() -> None:
    config = SimpleNamespace(
        center=(5.0, 5.0, 5.0), core_radius=2.0, shell_thickness=1.0
    )
    assert Region.create("core_shell", config=config).compute(POSITIONS).select(
        "inside"
    ) == [0, 1, 2, 3]


def test_core_shell_labels() -> None:
    config = SimpleNamespace(
        center=(5.0, 5.0, 5.0), core_radius=2.0, shell_thickness=1.0
    )
    region = Region.create("core_shell", config=config).compute(POSITIONS)
    # Atom 2 lies exactly on core_radius: core. Atom 3 lies on the outer radius: shell.
    assert region.labels.tolist() == [3, 3, 3, 2, 0, 0]
    assert region.select("core") == [0, 1, 2]
    assert region.select("shell") == [3]
    assert region.select("inside") == [0, 1, 2, 3]
    assert region.select("outside") == [4, 5]


def test_core_shell_matches_sphere_and_shell_with_cell() -> None:
    cell = np.diag([6.0, 20.0, 20.0])
    core_shell = Region.create(
        "core_shell",
        config=SimpleNamespace(center_atom=5, core_radius=1.0, shell_thickness=1.0),
    ).compute(POSITIONS, cell=cell)
    sphere_core = Region.create(
        "sphere", config=SimpleNamespace(center_atom=5, radius=1.0)
    ).compute(POSITIONS, cell=cell)
    shell_region = Region.create(
        "shell", config=SimpleNamespace(center_atom=5, radius=2.0, inner_radius=1.0)
    ).compute(POSITIONS, cell=cell)
    assert core_shell.select("core") == sphere_core.select("inside")
    assert core_shell.select("shell") == shell_region.select("inside")


def test_core_shell_zero_thickness_gives_empty_shell() -> None:
    config = SimpleNamespace(center_atom=0, core_radius=2.0, shell_thickness=0.0)
    region = Region.create("core_shell", config=config).compute(POSITIONS)
    assert region.select("core") == [0, 1, 2]
    assert region.select("shell") == []


def test_single_zone_shape_gives_inside_and_outside_only() -> None:
    region = Region.create("sphere", config=sphere(2.0)).compute(POSITIONS)
    assert region.labels.tolist() == [1, 1, 1, 0, 0, 0]
    assert region.select("shell") == []
    assert region.select("core") == []


def test_shell_shape_gives_inside_not_shell_label() -> None:
    config = SimpleNamespace(center=(5.0, 5.0, 5.0), radius=3.0, inner_radius=2.0)
    region = Region.create("shell", config=config).compute(POSITIONS)
    assert region.select("inside") == [3]
    assert region.select("shell") == []


@pytest.mark.parametrize("label", ["shell", "SHELL", "Shell", Label.SHELL])
def test_select_accepts_name_in_any_case_and_member(label) -> None:
    config = SimpleNamespace(
        center=(5.0, 5.0, 5.0), core_radius=2.0, shell_thickness=1.0
    )
    region = Region.create("core_shell", config=config).compute(POSITIONS)
    assert region.select(label) == [3]


def test_select_rejects_unknown_label() -> None:
    region = Region.create("sphere", config=sphere(2.0)).compute(POSITIONS)
    with pytest.raises(ValueError, match="unknown region label"):
        region.select("buffer")


def test_label_names_match_label_members() -> None:
    assert set(get_args(LabelName)) == {m.name.lower() for m in Label}


def test_select_requires_compute() -> None:
    region = Region.create("sphere", config=sphere(2.0))
    with pytest.raises(RuntimeError, match="compute"):
        region.select("inside")


def test_compute_returns_the_region_and_replaces_labels() -> None:
    region = Region.create("sphere", config=SimpleNamespace(center_atom=0, radius=2.0))
    assert region.compute(POSITIONS) is region
    assert region.select("inside") == [0, 1, 2]
    moved = POSITIONS.copy()
    moved[0] = [8.0, 5.0, 5.0]
    region.compute(moved)
    assert region.select("inside") == [0, 1, 2, 3]


def test_first_shape_of_the_list_gives_the_label() -> None:
    core_shell = RegionStrategy.create(
        "core_shell",
        config=SimpleNamespace(
            center=(5.0, 5.0, 5.0), core_radius=2.0, shell_thickness=1.0
        ),
    )
    box = RegionStrategy.create(
        "box", config=SimpleNamespace(lo=(4.0, 4.0, 4.0), hi=(9.0, 6.0, 10.0))
    )
    # The box contains atoms 0 to 4: 0-2 are core and 3 is shell for core_shell.
    first = Region(strategy=[core_shell, box]).compute(POSITIONS)
    assert first.labels.tolist() == [3, 3, 3, 2, 1, 0]
    second = Region(strategy=[box, core_shell]).compute(POSITIONS)
    assert second.labels.tolist() == [1, 1, 1, 1, 1, 0]


def test_invert_drops_sub_zones() -> None:
    config = SimpleNamespace(
        center=(5.0, 5.0, 5.0), core_radius=2.0, shell_thickness=1.0
    )
    region = Region.create("core_shell", config=config, invert=True).compute(POSITIONS)
    assert region.labels.tolist() == [0, 0, 0, 0, 1, 1]


def test_types_and_indices_do_not_override_a_shape_label() -> None:
    config = SimpleNamespace(
        center=(5.0, 5.0, 5.0), core_radius=2.0, shell_thickness=1.0
    )
    region = Region.create("core_shell", config=config, indices=[0, 5]).compute(
        POSITIONS
    )
    # Atom 0 keeps its core label; atom 5, outside the shape, becomes INSIDE.
    assert region.labels.tolist() == [3, 3, 3, 2, 0, 1]
    assert region.select("inside") == [0, 1, 2, 3, 5]


def test_box() -> None:
    config = SimpleNamespace(lo=(4.0, 4.0, 4.0), hi=(7.0, 6.0, 6.0))
    assert Region.create("box", config=config).compute(POSITIONS).select("inside") == [
        0,
        1,
        2,
    ]


def test_box_wraps_positions_with_cell() -> None:
    config = SimpleNamespace(lo=(0.0, 0.0, 0.0), hi=(1.0, 1.0, 1.0))
    positions = np.array([[10.5, 0.5, 0.5], [5.0, 0.5, 0.5]])
    region = Region.create("box", config=config)
    assert region.compute(positions).select("inside") == []
    cell = np.diag([10.0, 10.0, 10.0])
    assert region.compute(positions, cell=cell).select("inside") == [0]


@pytest.mark.parametrize(
    ("side", "expected"), [("above", [4]), ("below", [0, 1, 2, 3, 5])]
)
def test_plane(side, expected) -> None:
    config = SimpleNamespace(normal="z", threshold=6.0, side=side)
    assert (
        Region.create("plane", config=config).compute(POSITIONS).select("inside")
        == expected
    )


def test_plane_rejects_inside_side() -> None:
    config = SimpleNamespace(normal="z", threshold=6.0, side="inside")
    with pytest.raises(ValueError, match="above"):
        Region.create("plane", config=config)


def test_union_of_types_indices_and_shape() -> None:
    region = Region.create(
        "sphere", config=sphere(1.0), types=["C"], indices=[3, 100, -1]
    )
    # 0 from the sphere, 3 from indices (100 and -1 ignored), 4 from types.
    assert region.compute(POSITIONS, TYPES).select("inside") == [0, 3, 4]


def test_invert_does_not_apply_to_types_and_indices() -> None:
    region = Region.create(
        "sphere", config=sphere(2.0), types=["O"], indices=[1], invert=True
    )
    assert region.compute(POSITIONS, TYPES).select("inside") == [1, 2, 3, 4, 5]


def test_list_of_shapes_is_a_union() -> None:
    near = RegionStrategy.create("sphere", config=sphere(0.5))
    far = RegionStrategy.create("sphere", config=sphere(0.5, center=(8.0, 5.0, 5.0)))
    assert Region(strategy=[near, far]).compute(POSITIONS).select("inside") == [0, 3]
    assert Region(strategy=[near, far], invert=True).compute(POSITIONS).select(
        "inside"
    ) == [1, 2, 4, 5]


def test_empty_list_of_shapes_selects_nothing() -> None:
    assert Region(strategy=[]).compute(POSITIONS).select("inside") == []


def test_types_require_atom_types() -> None:
    region = Region(types=["Fe"])
    with pytest.raises(ValueError, match="atom_types"):
        region.compute(POSITIONS)


def test_no_criteria_selects_nothing() -> None:
    assert Region().compute(POSITIONS, TYPES).select("inside") == []


@pytest.mark.parametrize(
    ("ini", "expected"),
    [
        (
            {"region_type": "sphere", "region_center": "5 5 5", "region_radius": 2.0},
            [0, 1, 2],
        ),
        (
            {
                "region_type": "sphere",
                "region_center": "5 5 5",
                "region_radius": 2.0,
                "side": "outside",
            },
            [3, 4, 5],
        ),
        (
            {
                "region_type": "shell",
                "region_center": "5 5 5",
                "region_radius": 3.0,
                "region_inner_radius": 2.0,
            },
            [3],
        ),
        (
            {
                "region_type": "plane",
                "region_normal": "z",
                "region_threshold": 6.0,
                "side": "above",
            },
            [4],
        ),
        ({"types": "O C"}, [2, 4]),
        ({"indices": "1 5"}, [1, 5]),
    ],
)
def test_region_config(ini, expected) -> None:
    config = RegionConfig(**ini)
    ae = AtomicEnvironment(
        style="region", region=config, positions=POSITIONS, atom_types=TYPES
    )
    assert ae.get_atoms_with_id("in") == expected


def test_atomic_environment_region_style_delegates_to_region() -> None:
    config = RegionConfig(region_type="sphere", center=[5, 5, 5], radius=2.0)
    ae = AtomicEnvironment(
        style="region", region=config, positions=POSITIONS, atom_types=TYPES
    )
    assert ae.atomic_environment_list == ["in", "in", "in", "out", "out", "out"]
    assert ae.get_atoms_with_id("in") == [0, 1, 2]


def test_sphere_centered_on_atom_follows_it() -> None:
    region = Region.create("sphere", config=SimpleNamespace(center_atom=0, radius=2.0))
    assert region.compute(POSITIONS).select("inside") == [0, 1, 2]
    moved = POSITIONS.copy()
    moved[0] = [8.0, 5.0, 5.0]
    assert region.compute(moved).select("inside") == [0, 1, 2, 3]


def test_shell_centered_on_atom_with_cell() -> None:
    config = SimpleNamespace(center_atom=5, radius=2.0, inner_radius=1.0)
    cell = np.diag([6.0, 20.0, 20.0])
    # Atom 5 at x = 0.5: atoms 0 (x = 5.0) and 3 (x = 8.0) are 1.5 away through
    # the x boundary, atom 2 (x = 7.0) is 0.5 away, inside the hole.
    assert Region.create("shell", config=config).compute(POSITIONS, cell=cell).select(
        "inside"
    ) == [0, 3]


@pytest.mark.parametrize(
    "config",
    [
        SimpleNamespace(radius=2.0),
        SimpleNamespace(center=(0.0, 0.0, 0.0), center_atom=0, radius=2.0),
    ],
)
def test_sphere_requires_exactly_one_center(config) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        Region.create("sphere", config=config)


@pytest.mark.parametrize(
    ("shape", "config", "match"),
    [
        ("sphere", SimpleNamespace(center_atom=0), "radius > 0"),
        ("sphere", SimpleNamespace(center_atom=0, radius=0.0), "radius > 0"),
        ("shell", SimpleNamespace(center_atom=0, radius=2.0), "inner_radius"),
        (
            "shell",
            SimpleNamespace(center_atom=0, radius=2.0, inner_radius=2.0),
            "inner_radius",
        ),
        (
            "core_shell",
            SimpleNamespace(center_atom=0, shell_thickness=1.0),
            "core_radius > 0",
        ),
        (
            "core_shell",
            SimpleNamespace(center_atom=0, core_radius=0.0, shell_thickness=1.0),
            "core_radius > 0",
        ),
        (
            "core_shell",
            SimpleNamespace(center_atom=0, core_radius=2.0, shell_thickness=-1.0),
            "shell_thickness >= 0",
        ),
        (
            "core_shell",
            SimpleNamespace(core_radius=2.0, shell_thickness=1.0),
            "exactly one",
        ),
        ("box", SimpleNamespace(lo=(0, 0, 0)), "3 values"),
        ("box", SimpleNamespace(lo=(0, 0), hi=(1, 1, 1)), "3 values"),
        ("box", SimpleNamespace(lo=(0, 2, 0), hi=(1, 1, 1)), "lo <= hi"),
        ("plane", SimpleNamespace(normal="w", threshold=1.0, side="above"), "normal"),
        ("plane", SimpleNamespace(normal="z", side="above"), "threshold"),
        ("plane", SimpleNamespace(normal="z", threshold=1.0), "side"),
    ],
)
def test_shape_rejects_invalid_parameters(shape, config, match) -> None:
    with pytest.raises(ValueError, match=match):
        Region.create(shape, config=config)


@pytest.mark.parametrize(
    ("shape", "params", "expected"),
    [
        ("sphere", SphereParams(center=(5.0, 5.0, 5.0), radius=2.0), [0, 1, 2]),
        ("sphere", SphereParams(center_atom=0, radius=2.0), [0, 1, 2]),
        (
            "shell",
            ShellParams(center=(5.0, 5.0, 5.0), radius=3.0, inner_radius=2.0),
            [3],
        ),
        (
            "core_shell",
            CoreShellParams(center_atom=0, core_radius=2.0, shell_thickness=1.0),
            [0, 1, 2, 3],
        ),
        ("box", BoxParams(lo=(4.0, 4.0, 4.0), hi=(7.0, 6.0, 6.0)), [0, 1, 2]),
        ("plane", PlaneParams(normal="z", threshold=6.0, side="above"), [4]),
    ],
)
def test_params_dataclasses(shape, params, expected) -> None:
    assert (
        Region.create(shape, config=params).compute(POSITIONS).select("inside")
        == expected
    )


def test_center_atom_out_of_range() -> None:
    region = Region.create("sphere", config=SimpleNamespace(center_atom=6, radius=1.0))
    with pytest.raises(IndexError, match="center_atom=6"):
        region.compute(POSITIONS)


def test_config_center_atom() -> None:
    config = RegionConfig(region_type="sphere", region_center_atom=4, region_radius=1.0)
    assert config.center_atom == 4
    region = Region.create(config.region_type, config=config)
    assert region.compute(POSITIONS).select("inside") == [4]


@pytest.mark.parametrize(
    "ini",
    [
        {"region_type": "sphere", "region_radius": 1.0},
        {
            "region_type": "shell",
            "region_center": "0 0 0",
            "region_center_atom": 1,
            "region_radius": 2.0,
            "region_inner_radius": 1.0,
        },
    ],
)
def test_config_requires_exactly_one_center(ini) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        RegionConfig(**ini)


def test_config_rejects_negative_center_atom() -> None:
    with pytest.raises(ValueError):
        RegionConfig(region_type="sphere", region_center_atom=-1, region_radius=1.0)
