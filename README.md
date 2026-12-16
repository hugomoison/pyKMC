# pyKMC

Python framework for adaptive kinetic Monte Carlo (aKMC) simulations.  
Full documentation: [LINK](https://hugomoison.github.io/pyKMC)

## Requirements

pyKMC currently requires LAMMPS, pARTn and IRA (no alternative implementations exist yet).

- Python ≥ 3.10
- MPI and [mpi4py](https://mpi4py.readthedocs.io) (linked against the MPI you run with)
- [LAMMPS](https://github.com/lammps/lammps) : built with cmake as a shared library, with `PKG_PLUGIN`, `PKG_EXTRA-COMPUTE` and the pair-style packages your potentials need (e.g. `MANYBODY` for EAM)
- [pARTn](https://gitlab.com/mammasmias/artn-plugin/-/tree/v1.1.0) `v1.1.0` : LAMMPS plugin for saddle point searches
- [IRA](https://github.com/mammasmias/IterativeRotationsAssignments) : shape matching library

## Installation

The full guide (using an existing LAMMPS, mpi4py, clusters, troubleshooting) is in [docs/install/installation.md](docs/install/installation.md).

### Automated install

One-shot scripts build the whole stack (pyKMC + LAMMPS + pARTn + IRA) into a `pykmc_install/` folder under the current directory: [`install_pykmc_linux.sh`](scripts/installation/install_pykmc_linux.sh), [`install_pykmc_mac.sh`](scripts/installation/install_pykmc_mac.sh).

### Manual install

<!-- --8<-- [start:manual-install] -->
1. **pyKMC**, in a dedicated virtual environment (the default branch `main` holds the latest release. To install a given release, clone its tag, e.g. `git clone -b v1.0.0 ...`):

    ```bash
    git clone https://github.com/hugomoison/pyKMC.git
    python3 -m venv /path/to/pykmc_env
    source /path/to/pykmc_env/bin/activate
    cd pyKMC
    pip install -e .
    ```

2. **LAMMPS** (tested with `stable_22Jul2025_update3`), built with cmake (the make build no longer supports the PLUGIN package), then installed into the venv:

    ```bash
    git clone -b stable_22Jul2025_update3 --depth 1 https://github.com/lammps/lammps.git
    cd lammps && mkdir build && cd build
    cmake ../cmake \
      -DBUILD_SHARED_LIBS=on -DLAMMPS_EXCEPTIONS=on \
      -DPKG_KSPACE=on -DPKG_MANYBODY=on -DPKG_MOLECULE=on -DPKG_RIGID=on \
      -DPKG_EXTRA-COMPUTE=on -DPKG_PLUGIN=on \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_C_COMPILER=mpicc -DCMAKE_Fortran_COMPILER=mpif90 \
      -DPython_EXECUTABLE=$(which python)
    make -j$(nproc)
    make install-python
    ```

3. **pARTn** `v1.1.0` (later versions may introduce breaking changes), which installs the `pypARTn` module into the venv:

    ```bash
    git clone -b v1.1.0 --depth 1 https://gitlab.com/mammasmias/artn-plugin.git
    cd artn-plugin
    cmake -B build -DWITH_LAMMPS=ON -DLAMMPS_PATH=/path/to/lammps/build -DARTN_INSTALL_PYTHON=ON \
          -DCMAKE_CXX_FLAGS_INIT="-std=c++17"
    cmake --build build && cmake --install build
    ```

4. **IRA**, at the revision validated with pyKMC (IRA has no usable release tag):

    ```bash
    git clone https://github.com/mammasmias/IterativeRotationsAssignments.git
    cd IterativeRotationsAssignments
    git checkout 3cb0c299e2e664f8131948b90f9926869d42459c
    pip install .
    ```
<!-- --8<-- [end:manual-install] -->

Check the installation:

```bash
python -c "from lammps import lammps; import ase, pykmc, ira_mod, pypARTn; print('All imports OK')"
```

## Usage

Running pyKMC requires MPI and an input file. Use at least `n_sessions + 1` ranks (rank 0 runs the KMC loop, the others drive the LAMMPS sessions). See the [documentation](https://hugomoison.github.io/pyKMC) and [`examples/`](examples/) for the input file format and examples.

```bash
mpirun -n 8 python -m pykmc -in input.in
```

## Running the tests

```bash
pip install -e ".[test]"
pytest
mpirun -n 8 python -m pytest tests/manager tests/engine
```

In serial, the MPI tests are skipped. The second command runs them. The pARTn tests are skipped when pARTn is not installed.

## Checking the installation on an example

The `cSi_511at_monovacancy` example runs 10 KMC steps and is the fastest way to check that the whole installation works:

```bash
cd examples/cSi_511at_monovacancy
cp input.in.template input.in
# Edit input.in if needed, for example n_sessions to run on fewer ranks (n_sessions + 1 ranks are needed)
mpirun -n 8 python -m pykmc -in input.in
# Should take less than a minute
python ../compare_outputs.py
```

`compare_outputs.py` compares `pykmc.out`, `pykmc.events` and `pykmc.info` with the reference in `expected_outputs/`. The two runs match only with the same seed and the same MPI layout as the reference (8 ranks, `n_sessions = 7`). pyKMC appends to its output files, so remove them before running the example again.

## How to cite

If you use pyKMC in your work, please cite it using the metadata in [`CITATION.cff`](CITATION.cff).

## Package structure

```
pyKMC/
├── pykmc/          Source package (entry point: python -m pykmc); modules are described in the API reference
├── examples/       Ready-to-run systems (Ni, Cu, Fe, cSi) with input templates and expected outputs
├── tests/          pytest suite, its test data, and regression systems run by hand (tests/regression/)
├── docs/           Documentation sources (MkDocs); install guides in docs/install/
├── scripts/        Install scripts (scripts/installation/) and developer scripts (parameters doc generation, validation)
├── pyproject.toml  Package metadata and dependencies
└── mkdocs.yml      Documentation site configuration
```
