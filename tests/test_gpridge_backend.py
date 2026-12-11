"""gpridge saddle-search backend.

The EMT search is skipped when gpridge is not importable. The configuration
tests always run.
"""

from __future__ import annotations

import builtins
import importlib.util
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from pykmc.config import Config
from pykmc.saddle.gpridge import require_gpridge


def test_missing_gpridge_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing install raises ImportError and names the optional extra."""
    real_import = builtins.__import__

    def blocked(
        name: str,
        globals: dict[str, object] | None = None,
        locals: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        if name == "gpridge" or name.startswith("gpridge."):
            raise ImportError("blocked")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(ImportError, match="pykmc\\[gpridge\\]"):
        require_gpridge()


def test_example_config_selects_gpridge() -> None:
    """The example INI parses and selects the gpridge backend."""
    config = Config.from_ini_file("examples/gpridge/input.in.template")
    assert config.eventsearch.style == "gpridge"
    assert config.gpridge is not None
    assert config.gpridge.max_oracle_calls == 200
    assert config.gpridge.fmax == pytest.approx(0.05)
    assert config.partn is None


def test_gpridge_section_is_required(tmp_path: Path) -> None:
    """Style gpridge without a [gpridge] section is rejected."""
    text = (
        "[Control]\n"
        "initial_config = ./initial.xyz\n"
        "n_steps = 1\n"
        "engine = lammps\n"
        "[Lammps]\n"
        "pair_style = eam/alloy\n"
        "pair_coeff = * * pot.eam Cu\n"
        "[AtomicEnvironment]\n"
        "style = cna\n"
        "rnei = 2.6\n"
        "rcut = 5.0\n"
        "[EventSearch]\n"
        "style = gpridge\n"
        "nsearch = 1\n"
        "[RateConstant]\n"
        "style = constant\n"
        "[PSR]\n"
        "style = ira\n"
        "[IRA]\n"
    )
    path = tmp_path / "input.in"
    path.write_text(text)
    with pytest.raises(ValueError, match="gpridge"):
        Config.from_ini_file(str(path))


def _adatom_curvatures(
    energy_and_forces: Callable[[np.ndarray], tuple[float, np.ndarray]],
    positions: np.ndarray,
    adatom: int,
    step: float = 1.0e-3,
) -> np.ndarray:
    """Eigenvalues of the adatom block of the force Hessian."""
    hessian = np.zeros((3, 3))
    for axis in range(3):
        plus = np.array(positions, copy=True)
        minus = np.array(positions, copy=True)
        plus[adatom, axis] += step
        minus[adatom, axis] -= step
        force_plus = np.asarray(energy_and_forces(plus)[1][adatom], dtype=float)
        force_minus = np.asarray(energy_and_forces(minus)[1][adatom], dtype=float)
        hessian[:, axis] = -(force_plus - force_minus) / (2.0 * step)
    hessian = 0.5 * (hessian + hessian.T)
    return np.linalg.eigvalsh(hessian)


@pytest.mark.skipif(
    importlib.util.find_spec("gpridge") is None,
    reason="gpridge is not installed",
)
def test_emt_adatom_saddle_has_one_negative_mode() -> None:
    """One GP-dimer search on an EMT adatom hop converges to a first-order saddle."""
    from ase.build import add_adsorbate, fcc100
    from ase.calculators.emt import EMT
    from ase.constraints import FixAtoms
    from ase.optimize import FIRE

    from pykmc.config import GpridgeConfig
    from pykmc.rate_constant import compute_rate_Eyring
    from pykmc.saddle.gpridge import search_event

    slab = fcc100("Al", size=(2, 2, 2), vacuum=6.0)
    add_adsorbate(slab, "Au", 1.9, "hollow")
    slab.pbc = [True, True, False]
    adatom = len(slab) - 1
    slab.set_constraint(FixAtoms(indices=list(range(adatom))))
    slab.calc = EMT()
    assert FIRE(slab, logfile=None).run(fmax=0.02, steps=40)

    start = np.array(slab.get_positions(), dtype=float, copy=True)
    # Hollow-to-hollow spacing. The bridge sits halfway. 0.6 of a spacing
    # is just past that bridge, the start the gpridge EMT tutorial uses.
    spacing = float(slab.cell[0, 0]) / 2.0

    def energy_and_forces(positions: np.ndarray) -> tuple[float, np.ndarray]:
        slab.positions = np.array(positions, dtype=float, copy=True)
        energy = float(slab.get_potential_energy())
        forces = np.array(slab.get_forces(), dtype=float, copy=True)
        return energy, forces

    bridge = spacing / 2.0
    settings = GpridgeConfig(
        seed=2,
        push_mode="list",
        push_step_size=0.6 * spacing,
        fmax=0.05,
        steps=60,
        max_oracle_calls=120,
        mobile_radius=1.5,
        relax_step=0.7,
        minimize_fmax=0.05,
        minimize_steps=80,
        verbose=False,
    )
    result = search_event(
        positions=start,
        symbols=slab.get_chemical_symbols(),
        cell=np.array(slab.cell),
        pbc=[bool(flag) for flag in slab.pbc],
        central_atom=adatom,
        energy_and_forces=energy_and_forces,
        settings=settings,
        delr_threshold=0.5,
        rcut=4.0,
        push_direction=np.array([1.0, 0.0, 0.0]),
    )
    assert result.is_ok(), result.err_value()
    event = result.ok_value()
    assert event.converged is True
    assert event.termination_reason == "force_converged"
    assert event.n_force_calls is not None
    assert 0 < event.n_force_calls <= settings.max_oracle_calls
    assert event.dE_forward > 0.0
    assert event.dE_backward > 0.0
    assert event.curvature is not None and event.curvature < 0.0
    assert event.mode is not None
    assert event.move_atom_index == adatom
    np.testing.assert_allclose(event.saddle_positions[:-1], start[:-1], atol=1e-6)
    shift = float(event.saddle_positions[adatom, 0] - start[adatom, 0])
    assert abs(shift - bridge) < 0.05

    curvatures = _adatom_curvatures(energy_and_forces, event.saddle_positions, adatom)
    assert int(np.count_nonzero(curvatures < -1.0e-3)) == 1

    config = Config.from_ini_file("examples/gpridge/input.in.template")
    rate = compute_rate_Eyring(event.dE_forward, config)
    assert 0.0 < rate < config.rateconstant.k0
