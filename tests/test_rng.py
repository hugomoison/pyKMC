"""Tests for the seeding helpers in pykmc.rng."""

import numpy as np

from pykmc.rng import draw_seed, resolve_seed, step_rng


def test_resolve_seed_keeps_nonzero_seed() -> None:
    assert resolve_seed(12345) == 12345


def test_resolve_seed_draws_positive_seed_for_zero() -> None:
    seed = resolve_seed(0)
    assert isinstance(seed, int)
    assert 1 <= seed < 2**31


def test_step_rng_depends_only_on_seed_and_step() -> None:
    """Same (seed, step) gives the same draws, so a restart at step N replays them."""
    a = step_rng(42, 7).random(5)
    b = step_rng(42, 7).random(5)
    np.testing.assert_array_equal(a, b)


def test_step_rng_differs_between_steps_and_seeds() -> None:
    ref = step_rng(42, 7).random()
    assert step_rng(42, 8).random() != ref
    assert step_rng(43, 7).random() != ref


def test_draw_seed_range() -> None:
    rng = np.random.default_rng(0)
    seeds = [draw_seed(rng) for _ in range(1000)]
    assert all(isinstance(s, int) for s in seeds)
    assert min(seeds) >= 1
    assert max(seeds) < 2**30


def test_draw_seed_changes_at_each_call() -> None:
    """Successive tasks of a step get different seeds."""
    rng = np.random.default_rng(0)
    seeds = [draw_seed(rng) for _ in range(100)]
    assert len(set(seeds)) == len(seeds)
