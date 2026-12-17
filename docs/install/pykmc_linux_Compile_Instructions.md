# pyKMC Linux Installation Instructions

**Tested for:** Ubuntu/Debian and RHEL/CentOS-based systems
**Python:** 3.10–3.13
**LAMMPS:** `stable_22Jul2025_update3`

> **Tip:** The quickest way is the automated install below: [`install_pykmc_linux.sh`](https://github.com/hugomoison/pyKMC/blob/main/scripts/installation/install_pykmc_linux.sh) does everything. To install manually, install the [system prerequisites](#0-system-prerequisites), then follow the [manual install](installation.md#manual-install).

---

## Automated install (recommended)

`install_pykmc_linux.sh` creates a `pykmc_install/` directory **inside your current working directory** and installs everything there. Choose where you want the install to live before running it.

1. Create (or choose) the folder where the install should live, and `cd` into it. Replace `/path/to/your/install-folder` with wherever you want the install to live (the script will create a `pykmc_install/` subfolder inside it):

   ```bash
   mkdir -p /path/to/your/install-folder
   cd /path/to/your/install-folder
   ```

2. Download the script and make it executable:

   ```bash
   curl -O https://raw.githubusercontent.com/hugomoison/pyKMC/main/scripts/installation/install_pykmc_linux.sh
   chmod +x install_pykmc_linux.sh
   ```

3. Run it from the folder you chose in step 1:

   ```bash
   ./install_pykmc_linux.sh
   ```

   To save a log for troubleshooting, tee the output:

   ```bash
   ./install_pykmc_linux.sh 2>&1 | tee install.log
   ```

The script will prompt **once** for your `sudo` password so it can `apt`/`dnf` install any missing system packages (`build-essential`, `gfortran`, `cmake`, `libopenmpi-dev`, `openmpi-bin`, `libfftw3-dev`, `liblapack-dev`, `python3-venv`, `python3-dev` on Debian/Ubuntu). After that it runs unattended for roughly 10–20 minutes while LAMMPS compiles.

> **DRAC/Alliance HPC clusters:** there is **no** `sudo` prompt. The script auto-detects the
> cluster and skips the package-install stage entirely. Load the toolchain modules **before**
> running it (see the [cluster notes](#drac-alliance-hpc-clusters)), run it on a **login node**
> (compute nodes have no internet), and run it from a directory under `$SCRATCH`.

To use a specific Python interpreter, set `PYTHON_BIN` before running:

```bash
PYTHON_BIN=/usr/bin/python3.12 ./install_pykmc_linux.sh
```

The script installs the latest pyKMC release (`main`). To install a given release, e.g. the one used in a publication, set `PYKMC_REF` to its tag:

```bash
PYKMC_REF=v1.0.0 ./install_pykmc_linux.sh
```

When it finishes you'll have `pykmc_install/pykmc_env/`, `pykmc_install/lammps/`, `pykmc_install/IterativeRotationsAssignments/`, `pykmc_install/artn-plugin/`, and `pykmc_install/activate.sh` under the folder you chose.

---

## 0. System prerequisites

### Ubuntu / Debian

```bash
sudo apt update
sudo apt install -y build-essential gfortran cmake git \
    libopenmpi-dev openmpi-bin libfftw3-dev liblapack-dev \
    python3 python3-venv python3-dev
```

### RHEL / CentOS / Rocky / Alma

```bash
sudo dnf groupinstall -y "Development Tools"
sudo dnf install -y gcc-gfortran cmake git \
    openmpi openmpi-devel fftw-devel lapack-devel \
    python3 python3-devel

# Load MPI module (RHEL-based distros require this):
module load mpi/openmpi-x86_64
# or:
export PATH=/usr/lib64/openmpi/bin:$PATH
```

### DRAC / Alliance HPC clusters

> Validated end-to-end on **Trillium** (2026-06). Module versions below are Trillium's.
> Check yours with `module spider <name>`.

```bash
module load StdEnv/2023
module load gcc/12.3        # must come first: openmpi/mpi4py are hidden until a compiler is loaded
module load openmpi/4.1.5
module load python/3.12.4
module load mpi4py/4.1.0    # pyKMC needs mpi4py >= 4.0.2 (mpi4py/4.0.0 is too old)
module load cmake/3.31.0
```

Cluster ground rules (they shape every install step):

- **Login vs compute nodes:** login nodes have internet, compute nodes do **not**. All `git clone`
  and `pip` steps (including `make install-python`, which downloads build tools) must run on a
  **login node**. Only the pure compile (`make` / `cmake --build`) benefits from a compute node.
- **Filesystems:** install under **`$SCRATCH`** on Trillium, since `$HOME` and `$PROJECT` are read-only
  from compute jobs, and jobs must also *run* from `$SCRATCH`.
- **Fresh job shells are empty:** `salloc`/`debugjob` shells start with no modules, no venv, no
  exported variables. Re-run the module loads + `source .../activate` in every new job shell.
- **Accounts differ per cluster:** e.g. `rrg-xxxx_cpu` on Narval/Beluga but plain `rrg-xxxx` on
  Trillium. Check yours with `sshare -U $USER`.
- **Do not test MPI imports bare on a compute node:** `python -c "from mpi4py import MPI"` (or
  creating a `lammps()` object) hangs in an allocation unless launched via `srun --ntasks=1 …`.
  On login nodes it works as a singleton.

### Verify compilers

```bash
gfortran --version
mpicc --version
mpicxx --version
cmake --version
```

---

## 1. Manual install

Follow the [manual install](installation.md#manual-install). On DRAC/Alliance clusters, two steps
differ:

> **Virtual environment and mpi4py:** do **not** pip-install mpi4py. The `mpi4py` module provides
> an ABI-matched build (the Alliance wheelhouse deliberately has no real mpi4py wheel). Load the
> module **before** creating the venv, and create the venv with `virtualenv --no-download` so
> the module's mpi4py is visible inside it:
>
> ```bash
> virtualenv --no-download ./pykmc_env
> source pykmc_env/bin/activate
> python -m pip install --no-index --upgrade pip
> python -c "from mpi4py import MPI; print(MPI.Get_library_version())"   # login node only
> ```
>
> The check must print the Open MPI version of the loaded `openmpi` module (e.g. 4.1.5).
> If it shows a different MPI, the venv was created before the module load: recreate it.
> `pip install -e ./pyKMC` then resolves most dependencies from the Alliance wheelhouse and
> reports mpi4py as already satisfied by the module.

> **LAMMPS:** run the compile (`make -j`) on a compute node if you like (`debugjob` gives a full
> node), but **`make install-python` must run on a login node**: it creates an isolated build
> environment and downloads `build`/`wheel` from PyPI, which fails on compute nodes
> (`Network is unreachable` after long retries that look like a hang). The build directory under
> `$SCRATCH` is shared, so compiling on a compute node and then running `make install-python`
> from a login shell works seamlessly.

---

## 2. Running pyKMC

### Local Linux workstation

```bash
source pykmc_env/bin/activate
export LD_LIBRARY_PATH=$(pwd)/lammps/build:${LD_LIBRARY_PATH}

mpirun -n 8 python -m pykmc -in input.in
```

Or source the activation script created by the installer:

```bash
source activate.sh
```

### DRAC / Alliance HPC cluster (sbatch script)

The Slurm geometry differs per cluster:

**Trillium (whole-node scheduling, no partial nodes, no `--mem*` flags).**
The install was validated on Trillium (2026-06) with an 8-task smoke test
(`srun --ntasks=8 --cpu-bind=cores python -m pykmc -in input.in` for `n_sessions = 7`).
The template below scales the same pattern to a full node:

```bash
#!/bin/bash
#SBATCH --account=rrg-xxxx           # no _cpu suffix on Trillium; check `sshare -U $USER`
#SBATCH --nodes=1                    # whole node = 192 cores
#SBATCH --ntasks-per-node=192
#SBATCH --time=01:00:00

module purge
module load StdEnv/2023 gcc/12.3 openmpi/4.1.5 python/3.12.4 mpi4py/4.1.0 cmake/3.31.0
source "$SCRATCH/pykmc_install/pykmc_env/bin/activate"
export LD_LIBRARY_PATH="$SCRATCH/pykmc_install/lammps/build:${LD_LIBRARY_PATH:-}"

cd "$SCRATCH/your_run_dir"           # run from $SCRATCH ($HOME/$PROJECT are read-only in jobs)

srun --ntasks=$SLURM_NTASKS --distribution=block:block \
     --cpu-bind=cores --mem-bind=local \
     python -m pykmc -in input.in
```

Set `n_sessions` (the number of parallel LAMMPS instances, `[Control]` section) to at
most `ntasks − 1`: rank 0 runs the main KMC loop and the remaining ranks are split
among the instances. With `n_sessions = ntasks − 1` each instance gets a single rank
(e.g. the example input with `n_sessions = 7` runs as `srun --ntasks=8`, and a full
Trillium node supports up to `n_sessions = 191`).

**Narval / Beluga (per-core scheduling).** This is the pattern used by existing production
sbatch scripts (not re-exercised in the Trillium validation):

```bash
#!/bin/bash
#SBATCH --account=rrg-xxxx_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=24
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2048M

module load StdEnv/2023 python/3.12.4 openmpi mpi4py
source /home/$USER/pykmc_install/pykmc_env/bin/activate

srun --ntasks=$SLURM_NTASKS --distribution=block:block \
     --cpu-bind=cores --mem-bind=local \
     python -m pykmc -in input.in
```
