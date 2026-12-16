# Output files

A simulation writes its output files in the directory where it is launched. The examples below come from `examples/Ni_fcc_2047at_monovacancy`.

## `pykmc.out`

One line per KMC step, to follow the simulated time, the energy and the selected events. The header explains each column.

```
# Column Details:
#   Step        : Simulation step number.
#   dT(s)       : Time elapsed for this specific step.
#   T(s)        : Total time since simulation start.
#   E(eV)       : Energy of the system.
#   Ea(eV)      : Activation energy barrier of the selected event.
#   Ref         : Index in the reference table of the selected event.
#   k_evt(ps-1) : Rate constant of the selected event.
#   k_tot(ps-1) : Total rate constant of all possible events at this step.
#   drmax(A)    : Maximum atomic displacement since the previous step.
#   drtot(A)    : Sum of displacements of atoms displaced by more than 0.05 A since the previous step.
#   Nmoved      : Number of atoms displaced by more than 0.05 A since the previous step.
#   dWall(s)    : Wall time of this step.
#   Wall(s)     : Total wall time since simulation start.
#   CPU(s)      : Total CPU time (Wall(s) x 8 CPUs).

Step     dT(s)         T(s)          E(eV)             Ea(eV)      Ref   k_evt(ps-1)   k_tot(ps-1)   drmax(A)  drtot(A)  Nmoved  dWall(s)   Wall(s)      CPU(s)
---------------------------------------------------------------------------------------------------------------------------------------------------------------
0        0.000000e+00  0.000000e+00                                                                                                         0.49         3.94
1        1.127534e+06  1.127534e+06  -9107.5785784     1.1880506   0     1.100580e-19  1.320696e-18  2.43      2.43      1       16.19      17.16        137.27
2        8.720308e+05  1.999565e+06  -9107.5785784     1.1880500   0     1.100605e-19  1.320717e-18  2.43      2.43      1       3.15       20.56        164.47
```

## `pykmc.events`

The applicable events of each step and the index of the selected one. The `Refined` column is `T` for an event refined in the current configuration, `F` for an event that keeps the values of its reference event, and `RT` / `RF` for the same cases when the event is recycled from the previous step (see [Event Recycling](recycling.md)).

```
#Step: 1
========== Applicable Events (Selected=11) ==========
   Types  Central Atom  Ref Event  dE forward  dE backward   dE asym             k     dra_i     dra_f Refined
0     Ni          1165          0    1.188051     1.188128  0.000078  1.100580e-19  1.214003  1.214003       T
1     Ni          1170          0    1.188051     1.188128  0.000078  1.100580e-19  1.214003  1.214003       T
2     Ni          1139          0    1.188051     1.188128  0.000078  1.100580e-19  1.214003  1.214003       T
...
```

## `pykmc.info`

Statistics of each step in YAML: new atomic environments, event searches, events rejected from the reference table and why, refinements. Useful to tune the event search parameters.

```yaml
---
step: 1
atomic_environment_info:
  total_atomic_environments_encounter: 2
  n_current_atomic_environments: 2
  n_new_atomic_environments: 1
reference_event_searches_info:
  total_event_searches: 10
  n_successes: 4
  n_fails:
    no_event_found: 4
    minima_not_matching_positions: 2
valid_event_info:
  n_valid_events: 1
  invalid_events:
    dE > emax_event: 1
    dE < emin_event: 0
    dE inverse < emin_event: 0
    Event asymmetric: 0
    Event already in reference table: 2
refinements_info:
  n_attempts: 12
  n_sucesses: 12
  ...
```

## `pykmc.log`

The main log: pyKMC version and git commit, number of MPI ranks, parameters of the run, random seed, and what happens at each step.

```
Step : 1
	 :=> 1 new atomic environments found
	 :=> Searching 10 reference events
	 :=> Adding 1 events to the reference table
	 :=> Refining 12 events
	 :=> 12 active events after removing duplicates.
	 :=> Event Reconstruction
```

## `trajkmc.xyz`

The configuration after each step, in extended XYZ format, readable with `ase.io.read("trajkmc.xyz", index=":")`. The file name is set by `trajectory_output`.

## `reference_table.pickle`

The reference event table, a pandas DataFrame with one row per generic event. Each event is stored together with its backward event. The file name is set by `reference_table_output`, and the file can be given back with `reference_table` to reuse the events in a new simulation.

```python
import pandas as pd

table = pd.read_pickle("reference_table.pickle")
print(table[["idx_ref", "event_id", "energy_barrier", "k", "idx_backward"]])
```

Besides these columns, each row holds the initial, saddle and final positions of the atoms within `rcut` of the central atom (the atom that moves the most), their `types`, the symmetries of the event (`sym_matrix`, `sym_perm`) and the prefactor `k_pref`. Energies are in eV and rates in ps$^{-1}$.

## Other files

- `visited_environments.pickle`: the atomic environments already explored (`visited_environments_output`), to give back with `visited_environments`.
- `restart_<step>.npz`: written at the end of the run, see [How to restart a simulation](user_guide.md#how-to-restart-a-simulation).
- `basin_connectivity_<step>.pickle`: connectivity between the states of a basin, written when basin acceleration is on.
- `lammps.log.<N>` and `artn.out.<N>`: LAMMPS and pARTn output of instance N. The LAMMPS log is not written with `verbosity = 0`.
