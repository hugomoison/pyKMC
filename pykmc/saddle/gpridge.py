"""Optional gpridge dimer backend for event finding.

The backend is imported only when a search runs. Energy and forces come from
a caller-supplied callback, which the LAMMPS session fills from the same
engine pARTn uses. gpridge does not replace that engine.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.constraints import FixAtoms
from ase.optimize import FIRE

from ..config import Config, GpridgeConfig
from ..result import (
    ErrorInfo,
    ErrorType,
    Err,
    EventRefinementOutput,
    EventSearchOutput,
    Ok,
    Result,
)
from ..utils.geometry import compute_delr

EnergyAndForces = Callable[[np.ndarray], tuple[float, np.ndarray]]
"""``(positions) -> (energy_eV, forces_eV_per_Angstrom)`` with ASE force sign."""

_MISSING = (
    "gpridge is not installed, so [EventSearch] style = gpridge cannot run. "
    "Install the optional extra with `pip install 'pykmc[gpridge]'`, or "
    "install gpridge itself, and leave it off the hard dependency list."
)

_ACTIVE_VOLUME = (
    "eventsearch.style = gpridge does not support control.active_volume. "
    "Keep style = partn for active-volume searches."
)


def _callback_calculator(energy_and_forces: EnergyAndForces) -> Calculator:
    """Build an ASE calculator around ``energy_and_forces``."""
    from ase.calculators.calculator import all_changes

    class CallbackCalculator(Calculator):
        """Evaluate energy and forces through a pyKMC callback."""

        implemented_properties = ["energy", "forces"]

        def __init__(self) -> None:
            super().__init__()
            self._energy_and_forces = energy_and_forces

        def calculate(
            self,
            atoms: Atoms | None = None,
            properties: tuple[str, ...] = ("energy", "forces"),
            system_changes: list[str] | None = None,
        ) -> None:
            """Write the callback energy and forces into ``self.results``."""
            if system_changes is None:
                system_changes = all_changes
            super().calculate(atoms, properties, system_changes)
            positions = np.array(self.atoms.positions, dtype=np.float64, copy=True)
            energy, forces = self._energy_and_forces(positions)
            self.results["energy"] = float(energy)
            self.results["forces"] = np.array(forces, dtype=np.float64, copy=True)

    return CallbackCalculator()


def require_gpridge() -> tuple[type, type]:
    """Import gpridge's dimer entry points, or raise a clear install error.

    Returns
    -------
    tuple[type, type]
        ``(GaussianProcess, GPDimer)``.

    Raises
    ------
    ImportError
        If gpridge is not importable. The message names the optional extra.

    """
    try:
        from gpridge import GaussianProcess
        from gpridge.dimer import GPDimer
    except ImportError as exc:
        raise ImportError(_MISSING) from exc
    return GaussianProcess, GPDimer


def require_active_volume_supported(config: Config) -> None:
    """Reject active-volume runs, which this backend does not drive.

    Parameters
    ----------
    config : Config
        Simulation configuration.

    Raises
    ------
    ValueError
        If ``control.active_volume`` is set.

    """
    if config.control.active_volume:
        raise ValueError(_ACTIVE_VOLUME)


def search_event(
    positions: np.ndarray,
    symbols: np.ndarray | list[str],
    cell: np.ndarray,
    pbc: np.ndarray | list[bool],
    central_atom: int,
    energy_and_forces: EnergyAndForces,
    settings: GpridgeConfig,
    delr_threshold: float,
    rcut: float,
    push_direction: np.ndarray | None = None,
) -> Result[EventSearchOutput, ErrorInfo]:
    """Find one event with a gpridge dimer search starting from a minimum.

    The geometry in ``positions`` is the reactant minimum. A short push,
    controlled by ``settings``, moves the search off that minimum. The dimer
    result is turned into the same minima, saddle, and barriers pARTn returns,
    so the reference table and the constant prefactor use it unchanged.

    Parameters
    ----------
    positions : np.ndarray
        Reactant positions, shape ``(N, 3)``, in Angstrom.
    symbols : np.ndarray or list[str]
        Chemical symbols, length ``N``.
    cell : np.ndarray
        Simulation cell, shape ``(3, 3)``.
    pbc : np.ndarray or list[bool]
        Periodic boundary flags, length 3.
    central_atom : int
        Atom the initial push is built around.
    energy_and_forces : callable
        ``(positions) -> (energy, forces)`` in eV and eV/Angstrom.
    settings : GpridgeConfig
        Dimer and push settings.
    delr_threshold : float
        Maximum displacement, in Angstrom, between the reactant minimum and
        the minimum reached by relaxing back from the saddle.
    rcut : float
        Displacements larger than this are ignored when choosing the atom
        that moves the most, matching the pARTn post-processing.
    push_direction : np.ndarray, optional
        Cartesian direction of the initial push. The default is a random
        unit vector drawn from ``settings.seed``.

    Returns
    -------
    Result[EventSearchOutput, ErrorInfo]
        The event, or an error of the same kinds pARTn reports.

    """
    stopped = _run_dimer(
        positions,
        symbols,
        cell,
        pbc,
        central_atom,
        energy_and_forces,
        settings,
        push_direction,
    )
    if isinstance(stopped, Err):
        return stopped

    mode, curvature, n_negative = _unstable_mode(
        stopped.positions,
        stopped.mobile,
        energy_and_forces,
        settings.hessian_step,
        settings.curvature_threshold,
    )
    if n_negative != 1 or mode is None or curvature is None:
        return _not_found(
            "the force Hessian at the dimer stop does not have exactly "
            "one negative curvature",
            stopped.n_force_calls,
            stopped.termination_reason,
            extra={"n_negative": n_negative},
        )

    reactant_side = stopped.positions - settings.relax_step * mode
    product_side = stopped.positions + settings.relax_step * mode
    min_back, energy_back, ok_back = _minimize(
        reactant_side,
        stopped.symbols,
        stopped.cell,
        stopped.pbc,
        stopped.frozen,
        energy_and_forces,
        settings.minimize_fmax,
        settings.minimize_steps,
    )
    min_forward, energy_forward, ok_forward = _minimize(
        product_side,
        stopped.symbols,
        stopped.cell,
        stopped.pbc,
        stopped.frozen,
        energy_and_forces,
        settings.minimize_fmax,
        settings.minimize_steps,
    )
    if not ok_back or not ok_forward:
        return _not_found(
            "relaxation from the saddle did not reach a minimum",
            stopped.n_force_calls,
            stopped.termination_reason,
        )

    delr_back = float(compute_delr(stopped.origin, min_back, stopped.cell))
    delr_forward = float(compute_delr(stopped.origin, min_forward, stopped.cell))
    if delr_back <= delr_forward:
        min1, energy1, min2, energy2 = (
            min_back,
            energy_back,
            min_forward,
            energy_forward,
        )
        matched = delr_back
    else:
        min1, energy1, min2, energy2 = (
            min_forward,
            energy_forward,
            min_back,
            energy_back,
        )
        matched = delr_forward
        mode = -mode

    if matched > delr_threshold:
        return Err(
            ErrorInfo(
                type=ErrorType.EVENT_MINIMA_NOT_MATCH_POSITIONS,
                message="neither relaxed minimum is within {} of the reactant".format(
                    delr_threshold
                ),
                variables={
                    "delr": matched,
                    "n_force_calls": stopped.n_force_calls,
                    "termination_reason": stopped.termination_reason,
                },
            )
        )

    saddle_energy = float(energy_and_forces(stopped.positions)[0])
    d_e_forward = saddle_energy - energy1
    d_e_backward = saddle_energy - energy2
    if d_e_forward <= 0.0 or d_e_backward <= 0.0:
        return _not_found(
            "the dimer stop is not above both minima",
            stopped.n_force_calls,
            stopped.termination_reason,
            extra={"dE_forward": d_e_forward, "dE_backward": d_e_backward},
        )

    # Point the mode from the reactant, through the saddle, toward the product.
    climb = (stopped.positions - min1).reshape(-1)
    if float(np.dot(mode.reshape(-1), climb)) < 0.0:
        mode = -mode

    return Ok(
        EventSearchOutput(
            central_atom_index=central_atom,
            min1_positions=_wrap(min1, stopped.cell, stopped.pbc),
            saddle_positions=_wrap(stopped.positions, stopped.cell, stopped.pbc),
            min2_positions=_wrap(min2, stopped.cell, stopped.pbc),
            dE_forward=d_e_forward,
            dE_backward=d_e_backward,
            move_atom_index=_moving_atom(min1, stopped.positions, rcut),
            mode=mode,
            n_force_calls=stopped.n_force_calls,
            converged=True,
            curvature=curvature,
            termination_reason=stopped.termination_reason,
        )
    )


def refine_saddle(
    positions: np.ndarray,
    symbols: np.ndarray | list[str],
    cell: np.ndarray,
    pbc: np.ndarray | list[bool],
    central_atom: int,
    energy_and_forces: EnergyAndForces,
    settings: GpridgeConfig,
    push_direction: np.ndarray | None = None,
) -> Result[EventRefinementOutput, ErrorInfo]:
    """Polish a guessed saddle with gpridge and return its absolute energy.

    Parameters
    ----------
    positions : np.ndarray
        Saddle guess, shape ``(N, 3)``.
    symbols : np.ndarray or list[str]
        Chemical symbols.
    cell : np.ndarray
        Simulation cell, shape ``(3, 3)``.
    pbc : np.ndarray or list[bool]
        Periodic boundary flags.
    central_atom : int
        Atom the refinement is associated with.
    energy_and_forces : callable
        ``(positions) -> (energy, forces)``.
    settings : GpridgeConfig
        Dimer settings. The initial push size is ignored: refinement starts
        at ``positions``.
    push_direction : np.ndarray, optional
        Initial dimer orientation. The default is drawn from ``settings.seed``.

    Returns
    -------
    Result[EventRefinementOutput, ErrorInfo]
        Absolute saddle energy in ``E_saddle``, matching a pARTn refinement
        that is not using an active volume.

    """
    parked = settings.model_copy(update={"push_step_size": 0.0})
    stopped = _run_dimer(
        positions,
        symbols,
        cell,
        pbc,
        central_atom,
        energy_and_forces,
        parked,
        push_direction,
    )
    if isinstance(stopped, Err):
        return stopped
    saddle = _wrap(stopped.positions, stopped.cell, stopped.pbc)
    energy = float(energy_and_forces(saddle)[0])
    return Ok(
        EventRefinementOutput(
            central_atom_index=central_atom,
            saddle_positions=saddle,
            E_saddle=energy,
            refined="T",
            n_force_calls=stopped.n_force_calls,
            converged=True,
            termination_reason=stopped.termination_reason,
        )
    )


@dataclass
class _DimerStop:
    """Geometry and cost of one finished dimer search."""

    positions: np.ndarray
    symbols: list[str]
    cell: np.ndarray
    pbc: np.ndarray
    origin: np.ndarray
    mobile: np.ndarray
    frozen: list[int]
    n_force_calls: int
    termination_reason: str


def _run_dimer(
    positions: np.ndarray,
    symbols: np.ndarray | list[str],
    cell: np.ndarray,
    pbc: np.ndarray | list[bool],
    central_atom: int,
    energy_and_forces: EnergyAndForces,
    settings: GpridgeConfig,
    push_direction: np.ndarray | None,
) -> _DimerStop | Err[ErrorInfo]:
    """Run GPDimer from a pushed copy of ``positions``."""
    gaussian_process, gp_dimer = require_gpridge()
    origin, symbol_list, box, periodic = _checked_geometry(
        positions, symbols, cell, pbc, central_atom
    )
    mobile = _mobile_indices(
        origin, central_atom, settings.mobile_radius, box, periodic
    )
    frozen = np.setdiff1d(np.arange(len(origin)), mobile).astype(int).tolist()
    seed = _resolve_seed(settings.seed)
    step_size = float(settings.push_step_size)
    targets = _push_targets(origin, central_atom, mobile, settings, box, periodic)
    pushed = np.array(origin, copy=True)
    if push_direction is not None or step_size > 0.0:
        direction = (
            _unit(push_direction)
            if push_direction is not None
            else _random_unit(np.random.default_rng(seed))
        )
        if step_size > 0.0:
            pushed[targets] += direction * step_size
        # Align the initial dimer axis with the pushed atoms unless pushing all
        # atoms in a multi-atom system, where a uniform vector would be a rigid
        # translation zero-mode.
        if len(targets) < len(origin) or len(origin) == 1:
            orient = np.zeros_like(origin)
            orient[targets] = direction
            orient_norm = float(np.linalg.norm(orient))
            orient_arg = orient / orient_norm if orient_norm > 0.0 else None
        else:
            orient_arg = None
    else:
        orient_arg = None

    atoms = _make_atoms(symbol_list, pushed, box, periodic, frozen)
    oracle = _callback_calculator(energy_and_forces)
    gp = gaussian_process(uncertainty=settings.uncertainty)
    dimer = gp_dimer(
        atoms,
        oracle=oracle,
        gp=gp,
        orient=orient_arg,
        seed=seed,
        verbose=settings.verbose,
    )
    budget = int(settings.max_oracle_calls)
    try:
        converged = bool(
            dimer.run(
                fmax=float(settings.fmax),
                steps=int(settings.steps),
                max_oracle_calls=budget if budget > 0 else None,
            )
        )
    except Exception as exc:
        return _not_found(
            "gpridge dimer search failed: {}".format(exc),
            _calls(dimer),
            "not_run",
        )
    calls = _calls(dimer)
    reason = str(dimer.termination_reason)
    if not converged:
        return _not_found("no saddle found", calls, reason)
    final = np.array(dimer.atoms.get_positions(), dtype=np.float64, copy=True)
    return _DimerStop(
        positions=final,
        symbols=symbol_list,
        cell=box,
        pbc=periodic,
        origin=origin,
        mobile=mobile,
        frozen=frozen,
        n_force_calls=calls,
        termination_reason=reason,
    )


def _calls(dimer: object) -> int:
    """Read gpridge's true-potential count, or zero if the run never started."""
    raw = getattr(dimer, "oracle_calls", 0)
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 0


def _checked_geometry(
    positions: np.ndarray,
    symbols: np.ndarray | list[str],
    cell: np.ndarray,
    pbc: np.ndarray | list[bool],
    central_atom: int,
) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Copy and validate the arrays the dimer and the minimizer share."""
    origin = np.array(positions, dtype=np.float64, copy=True)
    if origin.ndim != 2 or origin.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3)")
    symbol_list = [str(symbol) for symbol in symbols]
    if len(symbol_list) != len(origin):
        raise ValueError("symbols and positions must describe the same atoms")
    box = np.array(cell, dtype=np.float64, copy=True).reshape(3, 3)
    periodic = np.array(pbc, dtype=bool, copy=True).reshape(3)
    if not 0 <= int(central_atom) < len(origin):
        raise ValueError("central_atom is outside the system")
    return origin, symbol_list, box, periodic


def _mobile_indices(
    positions: np.ndarray,
    central_atom: int,
    radius: float | None,
    cell: np.ndarray,
    pbc: np.ndarray | None = None,
) -> np.ndarray:
    """Atoms allowed to move. ``radius`` None leaves every atom mobile."""
    if radius is None or float(radius) <= 0.0:
        return np.arange(len(positions), dtype=int)
    distances = _distances(positions, positions[central_atom], cell, pbc)
    mobile = np.flatnonzero(distances <= float(radius)).astype(int)
    if central_atom not in set(mobile.tolist()):
        mobile = np.append(mobile, central_atom)
    return mobile


def _push_targets(
    positions: np.ndarray,
    central_atom: int,
    mobile: np.ndarray,
    settings: GpridgeConfig,
    cell: np.ndarray,
    pbc: np.ndarray | None = None,
) -> np.ndarray:
    """Mobile atoms that receive the initial push."""
    if settings.push_mode == "list":
        return np.array([central_atom], dtype=int)
    distances = _distances(positions, positions[central_atom], cell, pbc)
    chosen = mobile[distances[mobile] <= float(settings.push_dist_thr)]
    if chosen.size == 0:
        return np.array([central_atom], dtype=int)
    return chosen


def _distances(
    positions: np.ndarray,
    origin: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray | None = None,
) -> np.ndarray:
    """Orthorhombic minimum-image distances along periodic axes."""
    delta = positions - origin.reshape(1, 3)
    lengths = np.linalg.norm(cell, axis=1)
    for axis in range(3):
        if pbc is not None and not bool(pbc[axis]):
            continue
        length = float(lengths[axis])
        if length > 0.0:
            delta[:, axis] -= length * np.round(delta[:, axis] / length)
    return np.linalg.norm(delta, axis=1)


def _unstable_mode(
    positions: np.ndarray,
    mobile: np.ndarray,
    energy_and_forces: EnergyAndForces,
    step: float,
    threshold: float,
) -> tuple[np.ndarray | None, float | None, int]:
    """Finite-difference Hessian on the mobile atoms.

    gpridge's Python dimer does not return the unstable mode, only a
    certificate that one negative curvature exists. This rebuilds that
    direction from the same force callback.
    """
    n_mobile = int(len(mobile))
    if n_mobile == 0:
        return None, None, 0
    hessian = np.zeros((3 * n_mobile, 3 * n_mobile), dtype=np.float64)
    column = 0
    for atom in mobile:
        for axis in range(3):
            plus = np.array(positions, copy=True)
            minus = np.array(positions, copy=True)
            plus[int(atom), axis] += step
            minus[int(atom), axis] -= step
            force_plus = np.asarray(energy_and_forces(plus)[1], dtype=np.float64)[
                mobile
            ]
            force_minus = np.asarray(energy_and_forces(minus)[1], dtype=np.float64)[
                mobile
            ]
            # Forces are minus the gradient, so H = -dF/dx.
            hessian[:, column] = (-(force_plus - force_minus) / (2.0 * step)).reshape(
                -1
            )
            column += 1
    hessian = 0.5 * (hessian + hessian.T)
    eigenvalues, eigenvectors = np.linalg.eigh(hessian)
    negative = eigenvalues < -float(threshold)
    n_negative = int(np.count_nonzero(negative))
    lowest = int(np.argmin(eigenvalues))
    mode = np.zeros_like(positions)
    mode[mobile] = eigenvectors[:, lowest].reshape(n_mobile, 3)
    norm = float(np.linalg.norm(mode))
    if norm == 0.0:
        return None, None, n_negative
    mode /= norm
    return mode, float(eigenvalues[lowest]), n_negative


def _minimize(
    positions: np.ndarray,
    symbols: list[str],
    cell: np.ndarray,
    pbc: np.ndarray,
    frozen: list[int],
    energy_and_forces: EnergyAndForces,
    fmax: float,
    steps: int,
) -> tuple[np.ndarray, float, bool]:
    """Relax one side of the saddle with the same callback the dimer used."""
    atoms = _make_atoms(symbols, positions, cell, pbc, frozen)
    atoms.calc = _callback_calculator(energy_and_forces)
    optimizer = FIRE(atoms, logfile=None)
    converged = bool(optimizer.run(fmax=float(fmax), steps=int(steps)))
    final = np.array(atoms.get_positions(), dtype=np.float64, copy=True)
    energy = float(atoms.get_potential_energy())
    return final, energy, converged


def _make_atoms(
    symbols: list[str],
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    frozen: list[int],
) -> Atoms:
    """Build one ASE image, freezing atoms the dimer is not allowed to move."""
    atoms = Atoms(
        symbols=symbols,
        positions=np.array(positions, dtype=np.float64, copy=True),
        cell=np.array(cell, dtype=np.float64, copy=True),
        pbc=np.array(pbc, dtype=bool, copy=True),
    )
    if frozen:
        atoms.set_constraint(FixAtoms(indices=frozen))
    return atoms


def _wrap(positions: np.ndarray, cell: np.ndarray, pbc: np.ndarray) -> np.ndarray:
    """Wrap coordinates into the cell the rest of pyKMC stores."""
    import ase.geometry

    wrapped = ase.geometry.wrap_positions(
        np.array(positions, dtype=np.float64, copy=True),
        cell,
        pbc=pbc.tolist(),
    )
    return np.array(wrapped, dtype=np.float64, copy=True)


def _moving_atom(min1: np.ndarray, saddle: np.ndarray, rcut: float) -> int:
    """Index of the atom that moves the most, ignoring hops across the cell."""
    distance = np.linalg.norm(min1 - saddle, axis=1)
    distance[distance > rcut] = 0.0
    return int(np.argmax(distance))


def _resolve_seed(seed: int) -> int:
    """Match pARTn: a seed of 0 draws a fresh seed."""
    if int(seed) != 0:
        return int(seed)
    return int.from_bytes(os.urandom(4), "little") % (2**31 - 1)


def _random_unit(rng: np.random.Generator) -> np.ndarray:
    """Draw a unit vector in 3D."""
    vector = rng.standard_normal(3)
    return _unit(vector)


def _unit(vector: np.ndarray) -> np.ndarray:
    """Return a unit copy of a 3-vector."""
    raw = np.array(vector, dtype=np.float64, copy=True).reshape(3)
    norm = float(np.linalg.norm(raw))
    if norm == 0.0:
        raise ValueError("push_direction must be non-zero")
    return raw / norm


def _not_found(
    message: str,
    n_force_calls: int,
    termination_reason: str,
    extra: dict[str, float | int | str] | None = None,
) -> Err[ErrorInfo]:
    """Record a failed search that still reports gpridge's force-call count."""
    variables: dict[str, float | int | str] = {
        "n_force_calls": n_force_calls,
        "termination_reason": termination_reason,
    }
    if extra is not None:
        variables.update(extra)
    return Err(
        ErrorInfo(
            type=ErrorType.EVENT_NOT_FOUND,
            message=message,
            variables=variables,
        )
    )
