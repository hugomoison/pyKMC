"""Base class for rate constant strategies."""

from abc import abstractmethod

from pykmc._core import Registrable
from pykmc._core.result import ErrorInfo, Result

from ..request import RateRequest


class RateConstantStrategy(Registrable, root=True):
    r"""Base class for the prefactor computation methods.

    A strategy only provides the prefactor `k0` of
    $$
    k = k_{0} \, e^{-\frac{dE}{k_{b}T}}
    $$
    the Boltzmann factor is computed by `RateConstant`.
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
