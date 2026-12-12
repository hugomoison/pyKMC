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

from pykmc.config import Config, GpridgeConfig
from pykmc.info_simulation import info_reference_event_searches, info_refinements
from pykmc.refinement import Refinement
from pykmc.result import (
    Err,
    ErrorInfo,
    ErrorType,
    EventRefinementOutput,
    EventSearchOutput,
    Ok,
)
from pykmc.saddle import gpridge as gpridge_backend
from pykmc.saddle.gpridge import (
    _distances,
    _run_dimer,
    require_active_volume_supported,
    require_gpridge,
)


def _minimal_ini(extra_control: str = "", extra_sections: str = "") -> str:
    return (
        "[Control]\n"
        "initial_config = ./initial.xyz\n"
        "n_steps = 1\n"
        "engine = lammps\n"
        f"{extra_control}"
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
        f"{extra_sections}"
    )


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
    path = tmp_path / "input.in"
    path.write_text(_minimal_ini())
    with pytest.raises(ValueError, match="gpridge"):
        Config.from_ini_file(str(path))


def test_empty_gpridge_section_uses_defaults(tmp_path: Path) -> None:
    """An empty [gpridge] section parses with defaults and accepts blank/none radius."""
    empty_path = tmp_path / "empty.in"
    empty_path.write_text(_minimal_ini(extra_sections="[gpridge]\n"))
    config = Config.from_ini_file(str(empty_path))
    assert config.gpridge is not None
    assert config.gpridge == GpridgeConfig()
    assert config.gpridge.mobile_radius is None
    assert config.gpridge.verbose is False

    for radius_line in ("mobile_radius = none\n", "mobile_radius =\n"):
        rad_path = tmp_path / "radius.in"
        rad_path.write_text(_minimal_ini(extra_sections=f"[gpridge]\n{radius_line}"))
        parsed = Config.from_ini_file(str(rad_path))
        assert parsed.gpridge is not None
        assert parsed.gpridge.mobile_radius is None


def test_gpridge_rejects_active_volume(tmp_path: Path) -> None:
    """Active volume is rejected when eventsearch.style is gpridge."""
    path = tmp_path / "av.in"
    path.write_text(
        _minimal_ini(
            extra_control="active_volume = true\n",
            extra_sections="[ActiveVolume]\n[gpridge]\n",
        )
    )
    with pytest.raises(ValueError, match="active_volume"):
        Config.from_ini_file(str(path))

    cfg = Config.from_ini_file("examples/gpridge/input.in.template")
    cfg.control.active_volume = True
    with pytest.raises(ValueError, match="active_volume"):
        require_active_volume_supported(cfg)


def test_dimer_orientation_avoids_rigid_translation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Initial dimer axis aligns with push targets and skips rigid translations."""
    seen_orients: list[np.ndarray | None] = []

    class FakeGP:
        def __init__(self, uncertainty: str = "map") -> None:
            self.uncertainty = uncertainty

    class FakeDimer:
        def __init__(
            self,
            atoms: object,
            *,
            oracle: object,
            gp: object,
            orient: np.ndarray | None,
            seed: int,
            verbose: bool,
        ) -> None:
            seen_orients.append(None if orient is None else np.array(orient, copy=True))
            self.atoms = atoms
            self.oracle_calls = 3
            self.termination_reason = "force_converged"
            positions = np.array(atoms.get_positions(), dtype=np.float64, copy=True)
            self.final_orientation = np.zeros_like(positions)
            self.final_orientation[0, 0] = 1.0
            self.curvature = -1.0
            self.absolute_energy_eV = 0.0

        def run(
            self,
            *,
            fmax: float,
            steps: int,
            max_oracle_calls: int | None,
        ) -> bool:
            return True

    monkeypatch.setattr(gpridge_backend, "require_gpridge", lambda: (FakeGP, FakeDimer))

    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 2.0],
        ]
    )
    cell = np.diag([10.0, 10.0, 10.0])

    def dummy_ef(pos: np.ndarray) -> tuple[float, np.ndarray]:
        return 0.0, np.zeros_like(pos)

    search_settings = GpridgeConfig(seed=3, push_mode="list", mobile_radius=None)
    stopped = _run_dimer(
        positions,
        ["Cu"] * 4,
        cell,
        [True, True, True],
        1,
        dummy_ef,
        search_settings,
        np.array([1.0, 0.0, 0.0]),
    )
    assert not isinstance(stopped, Err)
    assert seen_orients[0] is not None
    np.testing.assert_allclose(seen_orients[0][1], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(seen_orients[0][[0, 2, 3]], 0.0)

    refine_settings = GpridgeConfig(seed=3, push_step_size=0.0, mobile_radius=None)
    stopped_refine = _run_dimer(
        positions,
        ["Cu"] * 4,
        cell,
        [True, True, True],
        1,
        dummy_ef,
        refine_settings,
        None,
    )
    assert not isinstance(stopped_refine, Err)
    assert seen_orients[1] is None

    # Open z-axis must not wrap across the vacuum.
    slab_pos = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 9.0]])
    dists = _distances(
        slab_pos, slab_pos[0], np.diag([5.0, 5.0, 10.0]), np.array([True, True, False])
    )
    assert dists[1] == pytest.approx(8.0)


def test_force_call_summaries_aggregate_and_omit_when_absent() -> None:
    """Step summaries sum reported force calls and stay None for pARTn."""
    pos = np.zeros((1, 3))
    partn_search = Ok(EventSearchOutput(0, pos, pos, pos, 0.5, 0.5, 0))
    assert info_reference_event_searches([partn_search]).n_force_calls is None

    gp_ok = Ok(EventSearchOutput(0, pos, pos, pos, 0.5, 0.5, 0, n_force_calls=12))
    gp_err = Err(
        ErrorInfo(
            type=ErrorType.EVENT_NOT_FOUND,
            message="no saddle found",
            variables={"n_force_calls": 8},
        )
    )
    assert info_reference_event_searches([gp_ok, gp_err]).n_force_calls == 20

    ref_ok = Ok(EventRefinementOutput(0, pos, 1.0, n_force_calls=7))
    ref_rejected = Refinement.check_refinement_energy(
        None,  # type: ignore[arg-type]
        Ok(EventRefinementOutput(0, pos, 1.0, n_force_calls=5)),
        energy_mismatch=0.5,
        refined_energy_thr=0.05,
    )
    assert info_refinements([ref_ok, ref_rejected]).n_force_calls == 12
    assert (
        info_refinements([Ok(EventRefinementOutput(0, pos, 1.0))]).n_force_calls is None
    )


class _FakeGP:
    """Gaussian process stand-in. The search never fits it."""

    def __init__(self, uncertainty: str = "map") -> None:
        self.uncertainty = uncertainty


def _zero_force(
    calls: list[np.ndarray],
) -> Callable[[np.ndarray], tuple[float, np.ndarray]]:
    """Record each geometry and return a flat zero-force surface."""

    def energy_and_forces(positions: np.ndarray) -> tuple[float, np.ndarray]:
        pos = np.array(positions, dtype=np.float64, copy=True)
        calls.append(pos)
        return 0.0, np.zeros_like(pos)

    return energy_and_forces


class _PublishingDimer:
    """Stand-in dimer whose result attributes the backend must read."""

    def __init__(
        self,
        atoms: object,
        *,
        oracle: object,
        gp: object,
        orient: np.ndarray | None,
        seed: int,
        verbose: bool,
        publish: bool = True,
        converged: bool = True,
        reason: str = "force_converged",
        curvature: float = -2.5,
    ) -> None:
        self.atoms = atoms
        self.oracle_calls = 4
        self.termination_reason = reason
        self._converged = converged
        positions = np.array(atoms.get_positions(), dtype=np.float64, copy=True)  # type: ignore[attr-defined]
        if publish:
            mode = np.zeros_like(positions)
            mode[0, 0] = 1.0
            self.final_orientation = mode
            self.curvature = curvature
            self.absolute_energy_eV = 1.5

    def run(
        self,
        *,
        fmax: float,
        steps: int,
        max_oracle_calls: int | None,
    ) -> bool:
        return self._converged


def test_search_uses_published_mode_without_a_hessian(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The event comes from the dimer mode, curvature, and absolute energy.

    A finite-difference Hessian on the mobile atoms would call the callback
    again at a small step off the saddle. This surface is already at zero
    force, so the only evaluations are the two minimizations.
    """
    calls: list[np.ndarray] = []
    monkeypatch.setattr(
        gpridge_backend,
        "require_gpridge",
        lambda: (_FakeGP, _PublishingDimer),
    )
    positions = np.zeros((1, 3))
    result = gpridge_backend.search_event(
        positions=positions,
        symbols=["Cu"],
        cell=np.diag([10.0, 10.0, 10.0]),
        pbc=[False, False, False],
        central_atom=0,
        energy_and_forces=_zero_force(calls),
        settings=GpridgeConfig(seed=1, push_step_size=0.0, relax_step=0.6),
        delr_threshold=1.0,
        rcut=4.0,
    )
    assert result.is_ok(), result.err_value()
    event = result.ok_value()
    assert event.curvature == pytest.approx(-2.5)
    assert event.dE_forward == pytest.approx(1.5)
    assert event.dE_backward == pytest.approx(1.5)
    np.testing.assert_allclose(event.mode, [[1.0, 0.0, 0.0]])
    assert len(calls) == 2
    saddle = event.saddle_positions
    for pos in calls:
        delta = np.abs(pos - saddle)
        assert not np.any(np.isclose(delta, 1.0e-3))


def test_search_rejects_a_dimer_without_a_certified_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing mode attributes and an uncertified stop are not saddles.

    Neither case may fall back to a finite-difference Hessian.
    """

    def install(**kwargs: object) -> None:
        monkeypatch.setattr(
            gpridge_backend,
            "require_gpridge",
            lambda: (
                _FakeGP,
                lambda *args, **kw: _PublishingDimer(*args, **kw, **kwargs),
            ),
        )

    positions = np.zeros((1, 3))
    cell = np.diag([10.0, 10.0, 10.0])

    def run_once(**kwargs: object) -> tuple[object, list[np.ndarray]]:
        install(**kwargs)
        calls: list[np.ndarray] = []
        result = gpridge_backend.search_event(
            positions=positions,
            symbols=["Cu"],
            cell=cell,
            pbc=[False, False, False],
            central_atom=0,
            energy_and_forces=_zero_force(calls),
            settings=GpridgeConfig(seed=1, push_step_size=0.0),
            delr_threshold=1.0,
            rcut=4.0,
        )
        return result, calls

    missing, missing_calls = run_once(publish=False)
    assert isinstance(missing, Err)
    assert missing_calls == []

    uncertified, uncertified_calls = run_once(
        converged=False, reason="uncertified_force_stop"
    )
    assert isinstance(uncertified, Err)
    assert uncertified.err_value().message == "no saddle found"
    assert uncertified_calls == []

    reported_true, reported_calls = run_once(
        converged=True, reason="uncertified_force_stop"
    )
    assert isinstance(reported_true, Err)
    assert reported_true.err_value().message == "no saddle found"
    assert reported_calls == []


def test_refine_accepts_certified_saddle_without_negative_mode_curvature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Refinement uses the certified stop and absolute energy, not the mode.

    When a saddle guess is already under fmax, GPDimer certifies index 1 with
    its force-stop stencil without rotating its random initial orientation,
    so the published curvature along that unrotated vector can be positive.
    """

    def install(**kwargs: object) -> None:
        monkeypatch.setattr(
            gpridge_backend,
            "require_gpridge",
            lambda: (
                _FakeGP,
                lambda *args, **kw: _PublishingDimer(*args, **kw, **kwargs),
            ),
        )

    positions = np.zeros((1, 3))
    cell = np.diag([10.0, 10.0, 10.0])

    def run_refine(**kwargs: object) -> tuple[object, list[np.ndarray]]:
        install(**kwargs)
        calls: list[np.ndarray] = []
        result = gpridge_backend.refine_saddle(
            positions=positions,
            symbols=["Cu"],
            cell=cell,
            pbc=[False, False, False],
            central_atom=0,
            energy_and_forces=_zero_force(calls),
            settings=GpridgeConfig(seed=1),
        )
        return result, calls

    already_at_saddle, ok_calls = run_refine(curvature=2.0)
    assert isinstance(already_at_saddle, Ok)
    assert already_at_saddle.ok_value().E_saddle == pytest.approx(1.5)
    assert ok_calls == []

    missing_energy, missing_calls = run_refine(publish=False)
    assert isinstance(missing_energy, Err)
    assert missing_calls == []

    uncertified, uncertified_calls = run_refine(
        converged=True, reason="uncertified_force_stop"
    )
    assert isinstance(uncertified, Err)
    assert uncertified.err_value().message == "no saddle found"
    assert uncertified_calls == []


@pytest.mark.skipif(
    importlib.util.find_spec("gpridge") is None,
    reason="gpridge is not installed",
)
def test_installed_dimer_publishes_saddle_attributes() -> None:
    """The installed dimer exposes the mode, curvature, and absolute energy."""
    from ase import Atoms

    from gpridge import AtomicDimer, GaussianProcess
    from gpridge.dimer import GPDimer

    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    dimer = GPDimer(atoms, oracle=object(), gp=GaussianProcess(), verbose=False)
    assert dimer.final_orientation.shape == (1, 3)
    assert hasattr(dimer, "curvature")
    assert hasattr(dimer, "absolute_energy_eV")
    assert callable(AtomicDimer.get_final_orientation)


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

    from pykmc.saddle.gpridge import refine_saddle

    guess = np.array(start, copy=True)
    guess[adatom, 0] += 0.55 * spacing
    refined = refine_saddle(
        positions=guess,
        symbols=slab.get_chemical_symbols(),
        cell=np.array(slab.cell),
        pbc=[bool(flag) for flag in slab.pbc],
        central_atom=adatom,
        energy_and_forces=energy_and_forces,
        settings=settings,
    )
    assert refined.is_ok(), refined.err_value()
    polished = refined.ok_value()
    assert polished.refined == "T"
    assert polished.converged is True
    assert polished.n_force_calls is not None and polished.n_force_calls > 0
    assert (
        abs(float(polished.saddle_positions[adatom, 0] - start[adatom, 0]) - bridge)
        < 0.05
    )

    at_saddle = refine_saddle(
        positions=event.saddle_positions,
        symbols=slab.get_chemical_symbols(),
        cell=np.array(slab.cell),
        pbc=[bool(flag) for flag in slab.pbc],
        central_atom=adatom,
        energy_and_forces=energy_and_forces,
        settings=settings,
    )
    assert at_saddle.is_ok(), at_saddle.err_value()
    assert at_saddle.ok_value().converged is True
    assert at_saddle.ok_value().termination_reason == "force_converged"
    assert at_saddle.ok_value().E_saddle == pytest.approx(
        polished.E_saddle, abs=1.0e-3
    )
