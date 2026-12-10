"""Outputs and error codes for the rate constant."""

from dataclasses import dataclass
from enum import auto

from pykmc._core.result import ErrorCode


class RateConstantError(ErrorCode):
    """Failures the rate constant module can report.

    Every error returned by `RateConstant.compute` carries a backup in
    `ErrorInfo.variables["backup"]`: a `RateConstantOutput` computed with the
    `variables["backup_prefactor"]` given by the strategy.
    """

    COMPUTATION_FAILED = auto()


@dataclass
class RateConstantOutput:
    """Store the rate constant of one hop.

    Attributes
    ----------
    k : float
        The rate constant (ps^-1).
    prefactor : float
        The pre-exponential factor used to compute `k` (ps^-1).

    """

    k: float
    prefactor: float
