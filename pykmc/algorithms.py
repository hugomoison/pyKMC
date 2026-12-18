"""Provide functions for different Kinetic Monte Carlo (KMC) algorithms."""

import numpy as np
import math as m


def rejection_free(
    l_k: list[float] | np.ndarray, rng: np.random.Generator | None = None
) -> tuple[int, float, float]:
    """Select an event index and calculates time step using the rejection-free KMC algorithm.

    Parameters
    ----------
    l_k : list of float or np.ndarray of float
        List or array of individual event rate constants
    rng : np.random.Generator, optional
        Random number generator. A fresh unseeded one is used if None.

    Returns
    -------
    tuple[int, float, float]
        - idx_selected_event : int
            The index of of l_k of the selected event.
        - delta_t : float
            The time step update
        - ktot : float
            The total rate constant (sum of l_k)

    """
    if rng is None:
        rng = np.random.default_rng()
    # compute cumulative rate constant
    k_cumulative = [np.sum(l_k[:i]) for i in range(1, len(l_k) + 1)]
    rand = rng.random()
    # find event index satisfy ki-1<rand1ktot<ki
    idx_selected_event = np.searchsorted(
        k_cumulative, rand * k_cumulative[-1], side="left"
    )

    # compute associated update time:
    # rng.random() draws from [0, 1); use 1 - u to get (0, 1] so log() never
    # receives 0 (an exact 0.0 draw would raise a math domain error)
    delta_t = -m.log(1.0 - rng.random()) / k_cumulative[-1]
    return idx_selected_event, delta_t, k_cumulative[-1]
