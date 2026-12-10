"""Manages rate constant computation methods."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

from pykmc import constants
from pykmc._core.result import Err, ErrorInfo, Ok, Result

from .request import RateRequest
from .result import RateConstantOutput
from .strategies import RateConstantStrategy

if TYPE_CHECKING:
    from pykmc.config import Config
    from pykmc.engine.base import EngineExtension
    from pykmc.log import LogKMC
    from pykmc.manager import Manager
    from pykmc.system import System


class RateConstant:
    r"""Compute the rate constant of events, using a pluggable strategy.

    Every rate constant has the same functional form,
    $$
    k = k_{0} \, e^{-\frac{dE}{k_{b}T}}
    $$
    The Boltzmann factor is computed here, the strategy only provides the
    prefactor `k0`.

    Parameters
    ----------
    strategy : RateConstantStrategy
        The strategy that computes the prefactors.
    T : float
        The temperature (K).

    """

    def __init__(self, strategy: RateConstantStrategy, T: float) -> None:
        self._strategy = strategy
        self.T = T

    @property
    def engine_extensions(self) -> tuple[type[EngineExtension], ...]:
        """Engine extensions every session must load for the strategy."""
        return self._strategy.engine_extensions

    def setup(
        self, config: Config, manager: Manager, system: System, loggers: LogKMC
    ) -> None:
        """Give the strategy what it needs beyond its own config, once the engines exist.

        Parameters
        ----------
        config : Config
            The full simulation configuration.
        manager : Manager
            The engine session pool.
        system : System
            The simulated system.
        loggers : LogKMC
            The simulation loggers.

        """
        self._strategy.setup(config, manager, system, loggers)

    def compute(
        self, requests: list[RateRequest]
    ) -> list[Result[RateConstantOutput, ErrorInfo]]:
        """Compute the rate constants of several events in one call.

        Every request is sent to the strategy, which chooses its prefactor.

        Parameters
        ----------
        requests : list[RateRequest]
            The required data.

        Returns
        -------
        list[Result[RateConstantOutput, ErrorInfo]]
            One result per request, in the same order: `Ok` with the rate
            constant and its prefactor, or `Err` with the reason it could not be
            computed and, in `variables["backup"]`, a backup computed with the
            backup prefactor given by the strategy.

        Raises
        ------
        ValueError
            If the strategy does not return one result per request, or returns
            an `Err` without `variables["backup_prefactor"]`.

        """
        prefactors = self._strategy.compute_prefactors(requests)
        if len(prefactors) != len(requests):
            raise ValueError(
                f"{type(self._strategy).__name__}.compute_prefactors returned "
                f"{len(prefactors)} results for {len(requests)} requests"
            )

        results = []
        for request, prefactor in zip(requests, prefactors, strict=True):
            boltzmann = self._boltzmann_factor(request.dE)
            if isinstance(prefactor, Ok):
                k0 = prefactor.ok_value()
                results.append(Ok(RateConstantOutput(k=k0 * boltzmann, prefactor=k0)))
                continue

            error = prefactor.err_value()
            variables = error.variables or {}
            if "backup_prefactor" not in variables:
                raise ValueError(
                    f"{type(self._strategy).__name__}.compute_prefactors returned "
                    "an Err without variables['backup_prefactor']"
                )
            k0 = variables["backup_prefactor"]
            backup = RateConstantOutput(k=k0 * boltzmann, prefactor=k0)
            results.append(
                Err(replace(error, variables={**variables, "backup": backup}))
            )
        return results

    def _boltzmann_factor(self, dE: float) -> float:
        r"""Return $e^{-\frac{dE}{k_{b}T}}$."""
        return math.exp(-dE / (constants.KB * self.T))

    @classmethod
    def create(cls, style: str, T: float, **kwargs) -> "RateConstant":
        """Build a RateConstant wired with the requested strategy.

        Parameters
        ----------
        style : str
            Name of the registered strategy (e.g. "constant").
        T : float
            The temperature (K).
        **kwargs
            Forwarded to the strategy's constructor (e.g. ``config=config.rateconstant``).

        """
        return cls(strategy=RateConstantStrategy.create(style, **kwargs), T=T)
