# Output files

A simulation writes the following files in the directory where it is launched.

| File | Content |
|---|---|
| `pykmc.log` | Main log: parameters of the run, pyKMC version and git commit, seed, and the progress of each KMC step. |
| `pykmc.out` | One line per KMC step, see the columns below. |
| `pykmc.events` | Table of the applicable events at each step, with the index of the selected event. |
| `pykmc.info` | Statistics of each step in YAML: atomic environments, event searches, rejected events, refinements. |
| `trajkmc.xyz` | Configuration after each step (`trajectory_output`). |
| `reference_table.pickle` | Reference event table, a pandas DataFrame (`reference_table_output`). |
| `visited_environments.pickle` | Atomic environments already explored (`visited_environments_output`). |
| `restart_<step>.npz` | Restart file written at the end of the run, see [How to restart a simulation](user_guide.md#how-to-restart-a-simulation). |
| `basin_connectivity_<step>.pickle` | Connectivity between the states of a basin, written when basin acceleration is on. |
| `lammps.log.<N>` | LAMMPS log of instance N. Not written with `verbosity = 0`. |
| `artn.out.<N>` | pARTn output of instance N. |

## `pykmc.out`

| Column | Meaning |
|---|---|
| `Step` | KMC step. Step 0 is the initial configuration. |
| `dT(s)` | Time elapsed during this step. |
| `T(s)` | Total simulated time. |
| `E(eV)` | Energy of the system. |
| `Ea(eV)` | Energy barrier of the selected event. |
| `Ref` | Index of the selected event in the reference table. |
| `k_evt(ps-1)` | Rate constant of the selected event. |
| `k_tot(ps-1)` | Sum of the rate constants of all applicable events. |
| `drmax(A)` | Largest atomic displacement since the previous step. |
| `drtot(A)` | Sum of the displacements of the atoms that moved by more than `disp_thr` since the previous step. |
| `Nmoved` | Number of atoms that moved by more than `disp_thr` since the previous step. |
| `dWall(s)` | Wall time of this step. |
| `Wall(s)` | Total wall time. |
| `CPU(s)` | Total CPU time, the wall time multiplied by the number of MPI ranks. |

## `pykmc.events`

For each step, the applicable events are listed with the type and index of their central atom, the index of their reference event, the forward and backward energy barriers, the rate constant, and the displacements between the saddle point and the initial and final minima. The `Refined` column tells how the event was obtained:

- `T`: refined in the current configuration,
- `F`: not refined, the values of the reference event are used,
- `RT` / `RF`: same as `T` / `F`, for an event recycled from the previous step (see [Event Recycling](recycling.md)).
