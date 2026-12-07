"""LAMMPS engine extension computing HTST prefactors.

Each Hessian comes from `dynamical_matrix` (PHONON package) in a serial scratch
LAMMPS built on the session leader for one event. The session engine is not used.
"""

import contextlib
import os
import re
import tempfile
from collections.abc import Callable
from typing import Any, Optional

import ase.geometry
import numpy as np
from ase.cell import Cell
from mpi4py import MPI

from pykmc._core.result import Err, ErrorInfo, Ok, Result
from pykmc.constants import ESKM_METAL_CONVERSION
from pykmc.engine.base import Engine, EngineExtension
from pykmc.engine.lammps import LammpsEngine

from .errors import PrefactorError
from .modes import minimum_error, saddle_error, spectrum, vineyard_thz


def _engine_failure(message: str) -> Err:
    return Err(ErrorInfo(type=PrefactorError.ENGINE_FAILURE, message=message))


def _atoms_lost(got: int, want: int) -> Err:
    return _engine_failure(
        f"scratch box holds {got} of {want} atoms "
        "(atoms outside a non-periodic boundary)"
    )


def _remove(path: Optional[str]) -> None:
    if path is not None:
        # LAMMPS keeps the file open when dynamical_matrix fails: empty it, so
        # that its disk space is freed even then.
        with contextlib.suppress(OSError):
            os.truncate(path, 0)
        with contextlib.suppress(FileNotFoundError):
            os.remove(path)


def _prefactors(
    spectrum_of: Callable[[np.ndarray, str], Result],
    saddle: np.ndarray,
    minima: list[np.ndarray],
) -> list[Result[float, ErrorInfo]]:
    """Return nu0 (THz) or the reason for each minimum; `spectrum_of` runs a Hessian."""
    n = len(minima)
    saddle_spectrum = spectrum_of(saddle, "saddle")
    if isinstance(saddle_spectrum, Err):
        return [saddle_spectrum] * n
    error = saddle_error(saddle_spectrum.ok_value())
    if error is not None:
        return [Err(error)] * n

    results: list[Result[float, ErrorInfo]] = []
    for i, minimum in enumerate(minima):
        minimum_spectrum = spectrum_of(minimum, f"min{i + 1}")
        if isinstance(minimum_spectrum, Err):
            failure = minimum_spectrum.err_value().type
            if failure == PrefactorError.ENGINE_FAILURE:
                # the scratch engine is unusable for the next minima
                return results + [minimum_spectrum] * (n - i)
            results.append(minimum_spectrum)
            continue
        error = minimum_error(minimum_spectrum.ok_value())
        if error is not None:
            results.append(Err(error))
            continue
        results.append(
            vineyard_thz(minimum_spectrum.ok_value(), saddle_spectrum.ok_value())
        )
    return results


class HTSTLammpsExtension(EngineExtension):
    """HTST operations of a `LammpsEngine`.

    Only the engine's configuration, rank and id are used. Both operations run on
    the leader of the engine's communicator and return `None` on its other ranks.
    """

    def __init__(self, engine: Engine) -> None:
        super().__init__(engine)
        self._jobs = 0

    def compute_htst_prefactors(
        self,
        config: Any,
        saddle: np.ndarray,
        minima: list[np.ndarray],
        types: list[str],
        species: list[str],
        cell: np.ndarray,
        pbc: tuple[bool, bool, bool],
        displaced: np.ndarray,
        n_zero_modes: int,
    ) -> Optional[list[Result[float, ErrorInfo]]]:
        """Compute the Vineyard prefactor from each minimum to the saddle.

        `saddle` and each of `minima` hold the present atoms, shape (n_present, 3),
        with chemical symbols `types`; `species` lists every species in LAMMPS type
        order. `displaced` indexes the present atoms the Hessian displaces; the
        others stay fixed. `n_zero_modes` is 3 when the displaced atoms are the
        whole system, else 0. `cell` is the simulation cell, shape (3, 3), and
        `pbc` the periodic boundary conditions of the scratch box.
        `config.rateconstant` gives `fd_step` and `hessian_dir`. It never raises.

        Returns
        -------
        list[Result[float, ErrorInfo]] or None
            One entry per minimum: `Ok` with nu0 (THz), or `Err` with the reason
            there is none (`ENGINE_FAILURE` for every entry when the scratch engine
            fails). `None` on ranks other than the leader.

        """
        if self.engine.rank != 0:
            return None
        self._jobs += 1
        n = len(minima)
        try:
            n_atoms = len(types)
            if n_zero_modes == 0 and len(displaced) == n_atoms:
                return [
                    Err(
                        ErrorInfo(
                            type=PrefactorError.NO_FROZEN_BOUNDARY,
                            message="every present atom is displaced but the region "
                            "is not the whole system",
                        )
                    )
                ] * n
            scratch = self._scratch()
            try:
                scratch.start()
                scratch.initialize_parameters()
                scratch.initialize_system(
                    types, saddle, Cell(cell), pbc, species=species
                )
                # create_atoms skips the atoms outside a non-periodic boundary
                got = scratch.lmp.get_natoms()
                if got != n_atoms:
                    return [_atoms_lost(got, n_atoms)] * n
                scratch.initialize_potential()

                if len(displaced) == n_atoms:
                    group = "all"
                else:
                    group = "htst_displaced"
                    ids = " ".join(str(i + 1) for i in displaced)
                    scratch.command(f"group {group} id {ids}")
                sqrt_masses = None
                if n_zero_modes == 3:
                    # masses as LAMMPS uses them (the potential may set them)
                    mass = scratch.lmp.numpy.extract_atom("mass")
                    sqrt_masses = np.sqrt(
                        [mass[species.index(atom_type) + 1] for atom_type in types]
                    )[displaced]

                def spectrum_of(positions: np.ndarray, label: str) -> Result:
                    hessian = self._dynmat(
                        scratch, config, positions, label, group, len(displaced)
                    )
                    if isinstance(hessian, Err):
                        return hessian
                    body = None
                    if n_zero_modes == 3:
                        # every atom is displaced: the atoms as one body, around the
                        # first one
                        body, _ = ase.geometry.find_mic(
                            positions - positions[0], cell, pbc=pbc
                        )
                    return spectrum(hessian.ok_value(), n_zero_modes, sqrt_masses, body)

                return _prefactors(spectrum_of, saddle, minima)
            finally:
                scratch.close()
        except Exception as exc:
            return [
                _engine_failure(f"scratch LAMMPS failed: {type(exc).__name__}: {exc}")
            ] * n

    def htst_capability_check(
        self, config: Any, species: list[str], read_cutoff: bool = False
    ) -> Optional[dict[str, Any]]:
        """Check that this engine can write Hessians, before the simulation.

        It checks that `config.rateconstant.hessian_dir` (created if missing) can be
        written and that LAMMPS has the PHONON package. With `read_cutoff` it also
        reads the force cutoff, on a box with one atom of each of `species` (in
        LAMMPS type order).

        Returns
        -------
        dict or None
            `force_cutoff` (A, `None` if not read or unreadable), `lammps_version`
            and `hessian_dir` (absolute path). `None` on ranks other than the leader.

        Raises
        ------
        RuntimeError
            If a check fails. The message says which and what to do.

        """
        if self.engine.rank != 0:
            return None
        rc = config.rateconstant
        hessian_dir = os.path.abspath(rc.hessian_dir or tempfile.gettempdir())
        prefix = f"pykmc_htst_{os.getpid()}_{self.engine.engine_id}_0_"
        # LAMMPS writes nothing, without an error, to a path it cannot open.
        try:
            os.makedirs(hessian_dir, exist_ok=True)
            fd, path = tempfile.mkstemp(
                dir=hessian_dir, prefix=prefix + "probe_", suffix=".bin"
            )
            try:
                with os.fdopen(fd, "wb") as file:
                    file.write(b"\0")
            finally:
                os.remove(path)
        except OSError as exc:
            raise RuntimeError(
                f"HTST: hessian_dir '{hessian_dir}' cannot be used: {exc}. "
                "Give a writable directory."
            ) from exc

        cutoff_path = None
        scratch = self._scratch()
        try:
            scratch.start()
            if not scratch.lmp.has_package("PHONON"):
                raise RuntimeError(
                    "HTST: this LAMMPS build has no PHONON package (needed for "
                    "dynamical_matrix). Rebuild LAMMPS with -DPKG_PHONON=on or set "
                    "[RateConstant] style = constant."
                )
            force_cutoff = None
            if read_cutoff:
                # one atom per species, 3 A apart, in a 40 A periodic cube
                positions = np.full((len(species), 3), 3.0)
                positions[:, 0] += 3.0 * np.arange(len(species))
                try:
                    scratch.initialize_parameters()
                    scratch.initialize_system(
                        species,
                        positions,
                        Cell(40.0 * np.eye(3)),
                        (True, True, True),
                        species=species,
                    )
                    scratch.initialize_potential()
                    fd, cutoff_path = tempfile.mkstemp(
                        dir=hessian_dir, prefix=prefix + "cutoff_", suffix=".txt"
                    )
                    os.close(fd)
                    force_cutoff = self._force_cutoff(scratch, cutoff_path)
                except Exception:
                    force_cutoff = None
            return {
                "force_cutoff": force_cutoff,
                "lammps_version": int(scratch.lmp.version()),
                "hessian_dir": hessian_dir,
            }
        finally:
            try:
                _remove(cutoff_path)
            finally:
                scratch.close()

    def _scratch(self) -> LammpsEngine:
        """Return a serial engine with the potential of this engine, not started."""
        return LammpsEngine(
            config=self.engine.config,
            comm=MPI.COMM_SELF,
            engine_id=f"{self.engine.engine_id}-htst",
        )

    @staticmethod
    def _force_cutoff(scratch: LammpsEngine, path: str) -> float:
        """Read the largest force cutoff of the potential (A)."""
        # With a zero neighbor skin, the communication cutoff is the largest pair cutoff
        scratch.command("neighbor 0.0 bin")
        scratch.command("run 0 post no")
        scratch.command(f'info communication out overwrite "{path}"')
        with open(path) as file:
            match = re.search(r"Communication cutoff = (\S+)", file.read())
        return float(match.group(1))

    def _dynmat(
        self,
        scratch: LammpsEngine,
        config: Any,
        positions: np.ndarray,
        label: str,
        group: str,
        n_displaced: int,
    ) -> Result[np.ndarray, ErrorInfo]:
        """Return the mass-weighted Hessian of `group` in eV / (amu A^2), atom order."""
        n_atoms = len(positions)
        scratch.set_positions(positions)
        rc = config.rateconstant
        fd, path = tempfile.mkstemp(
            dir=os.path.abspath(rc.hessian_dir or tempfile.gettempdir()),
            prefix=(
                f"pykmc_htst_{os.getpid()}_{self.engine.engine_id}_{self._jobs}_"
                f"{label}_"
            ),
            suffix=".bin",
        )
        os.close(fd)
        try:
            scratch.command(
                f'dynamical_matrix {group} eskm {rc.fd_step!r} file "{path}" binary yes'
            )
            # The command drops the atoms outside a non-periodic boundary and
            # lowers nlocal only; the file keeps its size if a fixed atom is lost.
            got = scratch.lmp.extract_setting("nlocal")
            if got != n_atoms:
                return _atoms_lost(got, n_atoms)
            h = np.fromfile(path, dtype=np.float64)
        finally:
            _remove(path)
        size = 3 * n_displaced
        if h.size != size * size:
            return _engine_failure(
                f"Hessian file holds {h.size} values, expected {size * size}"
            )
        h = h.reshape(size, size)
        h /= ESKM_METAL_CONVERSION
        h += h.T
        h *= 0.5
        return Ok(h)
