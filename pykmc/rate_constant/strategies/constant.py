"""Constant prefactor rate constant strategy."""

from typing import Protocol

from pykmc._core.result import ErrorInfo, Ok, Result

from ..request import RateRequest
from .base import RateConstantStrategy


class ConstantConfig(Protocol):
    """Configuration required by `ConstantStrategy`."""

    k0: float  # ps^-1


class ConstantStrategy(RateConstantStrategy):
    """Same prefactor `k0` for every event, unless the request gives one."""

    name = "constant"

    def __init__(self, config: ConstantConfig) -> None:
        self.config = config

    def compute_prefactors(
        self, requests: list[RateRequest]
    ) -> list[Result[float, ErrorInfo]]:
        """Return the `prefactor` of each request when given, `k0` otherwise.

        Parameters
        ----------
        requests : list[RateRequest]
            The required data.

        Returns
        -------
        list[Result[float, ErrorInfo]]
            One `Ok` with the prefactor (ps^-1) per request, in the same order;
            it never fails.

        """
        return [
            Ok(self.config.k0 if request.prefactor is None else request.prefactor)
            for request in requests
        ]
