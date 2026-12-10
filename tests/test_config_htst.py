"""Tests for the [RateConstant] keys of style = htst."""

import pytest
from pydantic import ValidationError

from pykmc.config import RateConstantConfig


def test_htst_defaults() -> None:
    config = RateConstantConfig(style="htst")

    assert config.rmov == 8.0
    assert config.rbuff is None
    assert config.hessian_dir is None
    assert config.fd_step == 0.01


@pytest.mark.parametrize(
    ("key", "value"),
    [("rmov", value) for value in ["0", "-1", "nan", "inf", "full", "av"]]
    + [(key, value) for key in ("rbuff", "fd_step") for value in ["0", "nan", "inf"]],
)
def test_radii_and_fd_step_are_positive_and_finite(key: str, value: str) -> None:
    assert RateConstantConfig(style="htst", rmov="6.5").rmov == 6.5
    with pytest.raises(ValidationError, match=key):
        RateConstantConfig(style="htst", **{key: value})


@pytest.mark.parametrize("value", [1e13, 0.0, -1.0, float("nan")])
def test_htst_refuses_a_k0_in_hz_or_not_positive(value: float) -> None:
    assert RateConstantConfig(style="constant", k0=1e13).k0 == 1e13
    with pytest.raises(ValidationError, match="k0"):
        RateConstantConfig(style="htst", k0=value)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("premin", "1"),
        ("nu0_zone_radius", "1"),
        ("nu0_min_THz", "1"),
        ("free_radius", "6"),
        ("shell_width", "6"),
    ],
)
def test_removed_keys_are_refused_by_name(key: str, value: str) -> None:
    with pytest.raises(ValidationError, match=key):
        RateConstantConfig(style="htst", **{key: value})
    with pytest.raises(ValidationError, match="rpa"):
        RateConstantConfig(style="rpa")
