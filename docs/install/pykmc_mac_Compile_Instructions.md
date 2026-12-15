# pyKMC macOS Installation Instructions

**Tested on:** macOS (Apple Silicon M-series), March 2026
**Python:** 3.10–3.13
**LAMMPS:** `stable_22Jul2025_update3`

> **Tip:** The quickest way is the automated install below: [`install_pykmc_mac.sh`](https://github.com/hugomoison/pyKMC/blob/main/scripts/installation/install_pykmc_mac.sh) does everything. To install manually, install the [system prerequisites](#0-system-prerequisites), then follow the [manual install](installation.md#manual-install).

---

## Automated install (recommended)

`install_pykmc_mac.sh` creates a `pykmc/` directory **inside your current working directory** and installs everything there. Choose where you want the install to live before running it.

Before running, make sure Xcode Command Line Tools and Homebrew are installed (the script checks for them and exits with a message if either is missing):

```bash
xcode-select --install
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
eval "$(/opt/homebrew/bin/brew shellenv)"   # Apple Silicon
```

Then:

1. Create (or choose) the folder where the install should live, and `cd` into it. Replace `/path/to/your/install-folder` with wherever you want the install to live (the script will create a `pykmc/` subfolder inside it):

   ```bash
   mkdir -p /path/to/your/install-folder
   cd /path/to/your/install-folder
   ```

2. Download the script and make it executable:

   ```bash
   curl -O https://raw.githubusercontent.com/hugomoison/pyKMC/main/scripts/installation/install_pykmc_mac.sh
   chmod +x install_pykmc_mac.sh
   ```

3. Run it from the folder you chose in step 1:

   ```bash
   ./install_pykmc_mac.sh
   ```

   To save a log for troubleshooting, tee the output:

   ```bash
   ./install_pykmc_mac.sh 2>&1 | tee install.log
   ```

The script uses Homebrew to install any missing packages (`gcc`, `cmake`, `fftw`, `open-mpi`), so no `sudo` is required. It then runs unattended for roughly 10–20 minutes while LAMMPS compiles.

To use a specific Python interpreter, set `PYTHON_BIN` before running:

```bash
PYTHON_BIN=/opt/homebrew/bin/python3.12 ./install_pykmc_mac.sh
```

The script installs the latest pyKMC release (`main`). To install a given release, e.g. the one used in a publication, set `PYKMC_REF` to its tag:

```bash
PYKMC_REF=v1.0.0 ./install_pykmc_mac.sh
```

When it finishes you'll have `pykmc/pykmc_env/`, `pykmc/lammps/`, `pykmc/IterativeRotationsAssignments/`, `pykmc/artn-plugin/`, and `pykmc/activate.sh` under the folder you chose.

---

## 0. System prerequisites

Install Xcode Command Line Tools (C/C++ compilers, `git`, `make`):

```bash
xcode-select --install
```

Install [Homebrew](https://brew.sh):

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

Add Homebrew to `PATH` (Apple Silicon):

```bash
eval "$(/opt/homebrew/bin/brew shellenv)"
```

Install required packages:

```bash
brew install gcc open-mpi cmake fftw
```

Python 3.10–3.13 is required. If you don't already have one:

```bash
brew install python@3.13
```

Verify compilers:

```bash
gfortran --version
mpicc --version
mpicxx --version
cmake --version
```

---

## 1. Manual install

Follow the [manual install](installation.md#manual-install). On macOS, use `make -j$(sysctl -n hw.ncpu)`
instead of `make -j$(nproc)` when building LAMMPS, and rebuild `mpi4py` from source against your
local Open MPI (the pip binary wheel causes segfaults with `mpirun`):

```bash
export CC=mpicc CXX=mpicxx FC=mpif90
python -m pip install --no-binary mpi4py mpi4py --force-reinstall
```

---

## 2. Running pyKMC

Every time you run pyKMC, activate the environment and set these paths:

```bash
source pykmc_env/bin/activate
export DYLD_LIBRARY_PATH="$(brew --prefix)/lib:${DYLD_LIBRARY_PATH}"
```

Or simply source the activation script created by the installer:

```bash
source activate.sh
```

Run with MPI. Use at least `n_sessions + 1` ranks: rank 0 runs the main KMC loop and
the remaining ranks are split among the `n_sessions` LAMMPS instances (`[Control]`
section of the input file):

```bash
mpirun -n 8 python -m pykmc -in input.in
```
