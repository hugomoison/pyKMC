"""Tests for the rate constant facade and the constant strategy."""

import math

import pytest

from pykmc import constants
from pykmc.config import RateConstantConfig
from pykmc._core.result import Err, ErrorInfo, Ok, Result
from pykmc.rate_constant import (
    RateConstant,
    RateConstantError,
    RateConstantStrategy,
    RateRequest,
)
from pykmc.rate_constant.strategies.constant import ConstantConfig


class DoublingStrategy(RateConstantStrategy):
    """Test strategy: twice `k0` for every event."""

    name = "doubling_test_strategy"

    def __init__(self, config: ConstantConfig) -> None:
        self.config = config

    def compute_prefactors(
        self, requests: list[RateRequest]
    ) -> list[Result[float, ErrorInfo]]:
        """Return twice `k0` for every request."""
        return [Ok(2.0 * self.config.k0) for _ in requests]


class FailingStrategy(RateConstantStrategy):
    """Test strategy: every computation fails, the backup is the request's prefactor or `k0`."""

    name = "failing_test_strategy"

    def __init__(self, config: ConstantConfig) -> None:
        self.config = config

    def compute_prefactors(
        self, requests: list[RateRequest]
    ) -> list[Result[float, ErrorInfo]]:
        """Fail for every request."""
        return [
            Err(
                ErrorInfo(
                    type=RateConstantError.COMPUTATION_FAILED,
                    message="test",
                    variables={
                        "backup_prefactor": self.config.k0
                        if request.prefactor is None
                        else request.prefactor
                    },
                )
            )
            for request in requests
        ]


class NoBackupStrategy(RateConstantStrategy):
    """Test strategy: fails without giving a backup prefactor."""

    name = "no_backup_test_strategy"

    def __init__(self, config: ConstantConfig) -> None:
        self.config = config

    def compute_prefactors(
        self, requests: list[RateRequest]
    ) -> list[Result[float, ErrorInfo]]:
        """Fail for every request, without `backup_prefactor`."""
        return [
            Err(ErrorInfo(type=RateConstantError.COMPUTATION_FAILED, message="test"))
            for _ in requests
        ]


def _boltzmann_rate(k0: float, dE: float, T: float) -> float:
    return k0 * math.exp(-dE / (constants.KB * T))


def _create(style: str, config: RateConstantConfig) -> RateConstant:
    return RateConstant.create(style, T=config.T, config=config)


def test_constant_prefactor_is_k0_or_the_given_one() -> None:
    """The constant strategy returns the request's prefactor when given, `k0` otherwise."""
    config = RateConstantConfig(style="constant", k0=10.0, T=300.0)
    strategy = RateConstantStrategy.create("constant", config=config)

    results = strategy.compute_prefactors(
        [RateRequest(dE=0.5), RateRequest(dE=0.5, prefactor=3.0)]
    )

    assert [result.ok_value() for result in results] == [config.k0, 3.0]


def test_create_sets_the_temperature() -> None:
    """`create` gives its temperature to the facade."""
    config = RateConstantConfig(style="constant", k0=10.0, T=450.0)

    assert _create("constant", config).T == config.T


def test_compute_returns_one_ok_per_request_in_order() -> None:
    """`compute` returns one `Ok(k, prefactor)` per request, in the same order."""
    config = RateConstantConfig(style="constant", k0=10.0, T=300.0)
    rate_constant = _create("constant", config)
    barriers = (1.2, 0.0, 0.5)

    results = rate_constant.compute([RateRequest(dE=dE) for dE in barriers])

    assert len(results) == len(barriers)
    for dE, result in zip(barriers, results, strict=True):
        assert isinstance(result, Ok)
        output = result.ok_value()
        assert output.k == pytest.approx(_boltzmann_rate(config.k0, dE, config.T))
        assert output.prefactor == config.k0


def test_compute_uses_the_strategy_prefactor() -> None:
    """`compute` multiplies the strategy's prefactor by the Boltzmann factor."""
    config = RateConstantConfig(style="constant", k0=10.0, T=500.0)
    rate_constant = _create("doubling_test_strategy", config)

    for dE in (0.0, 0.5, 1.2):
        (result,) = rate_constant.compute([RateRequest(dE=dE)])
        assert isinstance(result, Ok)
        expected = _boltzmann_rate(2.0 * config.k0, dE, config.T)
        assert result.ok_value().k == pytest.approx(expected)


def test_compute_given_prefactor_is_passed_to_the_strategy() -> None:
    """The strategy, not the facade, decides how to use a given prefactor."""
    config = RateConstantConfig(style="constant", k0=10.0, T=300.0)

    (result,) = _create("doubling_test_strategy", config).compute(
        [RateRequest(dE=0.5, prefactor=3.0)]
    )

    assert result.ok_value().prefactor == 2.0 * config.k0


def test_compute_failure_carries_the_backup_of_the_strategy() -> None:
    """A failure gives an `Err` with a backup computed with the strategy's backup prefactor."""
    config = RateConstantConfig(style="constant", k0=10.0, T=300.0)
    rate_constant = _create("failing_test_strategy", config)
    dE = 0.5

    without, given = rate_constant.compute(
        [RateRequest(dE=dE), RateRequest(dE=dE, prefactor=3.0)]
    )

    for result, prefactor in ((without, config.k0), (given, 3.0)):
        assert isinstance(result, Err)
        backup = result.err_value().variables["backup"]
        assert backup.prefactor == prefactor
        assert backup.k == pytest.approx(_boltzmann_rate(prefactor, dE, config.T))


def test_compute_failure_without_backup_prefactor_raises() -> None:
    """A strategy failure without `backup_prefactor` is a bug of the strategy."""
    config = RateConstantConfig(style="constant", k0=10.0, T=300.0)

    with pytest.raises(ValueError, match="backup_prefactor"):
        _create("no_backup_test_strategy", config).compute([RateRequest(dE=0.5)])


def test_compute_of_no_request_is_empty() -> None:
    """`compute` of an empty list is an empty list."""
    config = RateConstantConfig(style="constant", k0=10.0, T=300.0)

    assert _create("constant", config).compute([]) == []


def test_strategy_without_compute_prefactors_is_abstract() -> None:
    """A strategy must implement `compute_prefactors`."""
    with pytest.raises(TypeError):
        RateConstantStrategy()  # type: ignore[abstract]
