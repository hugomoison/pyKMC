"""The seed of a run is saved in the restart file and reused on restart."""

from unittest.mock import Mock

import pytest

from pykmc.kmc import KMC


@pytest.mark.parametrize(
    "input_seed, expected_seed, n_warnings",
    [
        (0, 4242, 0),  # seed = 0: reuse the seed of the original run
        (4242, 4242, 0),  # same seed: nothing to report
        (7, 7, 1),  # other seed: the input wins, with a warning
    ],
)
def test_restart_seed(
    config_Cu, tmp_path, monkeypatch, input_seed, expected_seed, n_warnings
):
    monkeypatch.chdir(tmp_path)
    config_Cu.control.recycle = False
    sim = KMC(config_Cu)
    sim.loggers = Mock(_start_wall_time=0.0)
    sim.seed = 4242
    sim._save_restart_file(3, 0.0)

    config_Cu.control.seed = input_seed
    config_Cu.control.restart_file = "restart_3.npz"
    assert sim._get_seed() == expected_seed
    assert sim.loggers.warning.call_count == n_warnings
