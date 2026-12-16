"""Random number generation and seeding for reproducible simulations.

A single integer seed ([Control] seed) drives every random draw of a run:
each KMC step gets its own generator derived from (seed, step), and every
task sent to the engine receives an integer seed drawn from that generator.
"""

import numpy as np


def resolve_seed(seed: int) -> int:
    """Return ``seed``, or a freshly drawn one if ``seed`` is 0."""
    if seed != 0:
        return seed
    return int(np.random.default_rng().integers(1, 2**31))


def step_rng(seed: int, step: int) -> np.random.Generator:
    """Return the generator for one KMC step.

    It depends only on (seed, step), so a restart at step N draws the same
    numbers as the original run.
    """
    return np.random.default_rng([seed, step])


def draw_seed(rng: np.random.Generator) -> int:
    """Seed for an external code, in [1, 2**30).

    Never 0, and far enough below the int32 limit that the caller can
    derive further seeds with a small offset.
    """
    return int(rng.integers(1, 2**30))
