"""Base class for rate constant strategies."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

from pykmc._core import Registrable
from pykmc._core.result import ErrorInfo, Result

from ..request import RateRequest

if TYPE_CHECKING:
    from pykmc.config import Config
    from pykmc.engine.base import EngineExtension
    from pykmc.log import LogKMC
    from pykmc.manager import Manager
    from pykmc.system import System


class RateConstantStrategy(Registrable, root=True):
    r"""Base class for the prefactor computation methods.

    A strategy only provides the prefactor `k0` of
    $$
    k = k_{0} \, e^{-\frac{dE}{k_{b}T}}
    $$
    the Boltzmann factor is computed by `RateConstant`.
    """

    @property
    def engine_extensions(self) -> tuple[type[EngineExtension], ...]:
        """Engine extensions every session must load for this strategy.

        A property, so that a strategy imports its extensions, and the engine they
        need, only when it is the one configured. Default: none.
        """
        return ()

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

        Notes
        -----
        Default: nothing. A strategy that sends work to the engines overrides it,
        and checks there that it can run.

        """

    @abstractmethod
    def compute_prefactors(
        self, requests: list[RateRequest]
    ) -> list[Result[float, ErrorInfo]]:
        """Compute the prefactors of several events in one call.

        The strategy chooses how to use each request, including its `prefactor`.

        Parameters
        ----------
        requests : list[RateRequest]
            The required data.

        Returns
        -------
        list[Result[float, ErrorInfo]]
            One result per request, in the same order: `Ok` with the prefactor
            (ps^-1), or `Err` with the reason it could not be computed and, in
            `variables["backup_prefactor"]`, the prefactor to use instead (ps^-1).

        """
