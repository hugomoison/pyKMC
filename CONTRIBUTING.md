# Contributing to pyKMC

Thanks for your interest in pyKMC. Bug reports, questions and pull requests are welcome.

## Reporting a bug

Open an [issue](https://github.com/hugomoison/pyKMC/issues) with:

- the version, branch and commit of pyKMC, printed at the top of `pykmc.log`:

    ```
    pyKMC version : 1.0.0
    Git branch    : main
    Git commit    : v1.0.0-3-g2ede390
    ```

- the random seed, also printed in `pykmc.log` (`Random seed = ...`), so the run can be
  replayed,
- the input file and, if possible, the initial configuration,
- the command used to run pyKMC, with the number of MPI ranks,
- the error message, or the relevant part of `pykmc.log`.

## Suggesting a change

For a new feature or a larger change, open an issue first to discuss it.

## Contributing code

1. Install pyKMC with the development tools (see the
   [installation guide](docs/install/installation.md) for LAMMPS, pARTn and IRA):

    ```bash
    pip install -e ".[dev]"
    ```

2. Work on a branch and open a pull request.

3. Before opening the pull request, run the tests, format and lint the code:

    ```bash
    pytest
    mpirun -n 8 python -m pytest tests/manager tests/engine
    ruff format .
    ruff check .
    ```

    Formatting and linting are checked by the CI on every pull request.

The [developer guide](https://hugomoison.github.io/pyKMC) describes the design of the code.
