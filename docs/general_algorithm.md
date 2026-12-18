# General algorithm

pyKMC is an on-the-fly kinetic Monte Carlo program. Events are not given in advance: they are found during the simulation with saddle point searches, stored in a reference event table, and reused each time the same local atomic environment appears again.

This page follows one simulation from start to end and names the classes and methods involved. Each name links to its page in the API reference.

```
Initialization
     │
     ▼
┌─► 1. Find the new atomic environments
│   2. Search events around atoms in these environments
│   3. Add the valid events to the reference table
│   4. Refine the reference events on every matching atom  ──► active event table
│   5. Select an event and reconstruct it
│   6. Basin acceleration (optional)
│   7. Apply the event, advance the clock, write outputs
│   8. Update neighbors lists and atomic environments
└── next step, until a stop condition is met
```

## Code organization

| Module | Role |
|---|---|
| `run.py`, `__main__.py` | Entry point: reads the input file, starts the engines and the manager, runs the KMC loop. |
| `config.py` | Input file sections and their parameters, validated with pydantic. |
| `initializer.py` | Sets up the `KMC` object before the first step. |
| `kmc.py` | The KMC loop. |
| `system.py` | Atomic positions, types, cell and periodic boundary conditions. |
| `neighbors_list.py` | Neighbors lists within `rnei` and `rcut`. |
| `atomic_environment.py`, `environments/` | Atomic environment IDs (CNA, graph, coordination). |
| `region/` | Geometric regions used to select atoms (active volume, frozen and inactive atoms). |
| `eventsearch.py` | Saddle point searches. |
| `event_table.py` | Reference event table and active event table. |
| `refinement.py` | Refinement of reference events on the current configuration. |
| `psr/`, `symmetries.py` | Point set registration (IRA) and event symmetries. |
| `reconstruction.py` | Reconstruction of the selected event. |
| `event_recycling.py` | Event recycling between steps. |
| `rate_constant/` | Rate constants. |
| `algorithms.py` | Rejection-free event selection. |
| `bias.py` | Biased event selection. |
| `basins/` | Basin detection, exploration and exit. |
| `activevolume/` | Active volume for pARTn searches and refinements. |
| `engine/` | Engine interface and its LAMMPS implementation. |
| `manager/`, `factory.py` | Distribution of the engine jobs over MPI. |
| `log.py`, `info_simulation.py` | Output files. |
| `result.py`, `_core/` | Result types, strategy registration. |
| `rng.py` | Random number generators. |

## Parallel layout

pyKMC runs under MPI. Rank 0 runs the KMC loop described below. The other ranks run the LAMMPS instances, one per session (`n_sessions`). The [`Manager`](api/manager.md) sends them the event searches, refinements and minimizations and collects the results, so that the searches and refinements of one step run in parallel. See [Manager and Parallelization](dev_parallelization_manager.md).

## Initialization

`python -m pykmc` ([`run.main`](api/run.md)) reads the input file into a [`Config`](api/config.md), starts the LAMMPS instances and the manager, and creates a [`KMC`](api/kmc.md) object. [`Initializer.initialize`](api/initializer.md) then sets up, in this order:

- the loggers ([`LogKMC`](api/log.md)),
- the [`System`](api/system.md), read from `initial_config`,
- the engine,
- the [`NeighborsList`](api/neighbors_list.md) and the [`AtomicEnvironment`](api/atomic_environment.md),
- the [`RateConstant`](api/rate_constant.md),
- the [`ReferenceEventTable`](api/event_table.md), loaded from `reference_table` if given,
- the set of visited environments, loaded from `visited_environments` if given,
- the bias, if enabled ([`Bias`](api/bias.md)).

[`KMC.run`](api/kmc.md) then minimizes the system, builds the neighbors lists and atomic environments of the minimized configuration, sends the positions to all LAMMPS instances, reads the restart file if one is given, and sets the random seed (see [Reproducing a simulation](user_guide.md#reproducing-a-simulation)).

## One KMC step

### 1. New atomic environments

Each atom has an atomic environment ID computed from its neighbors (see [Atomic Environment](atomic_environments.md)). `KMC.get_new_environments` returns the IDs of the current configuration that are not in the set of visited environments.

### 2. Event searches

For each new environment, `KMC.central_atoms_research` draws `nsearch` atoms having that environment. [`EventSearch.execute`](api/eventsearch.md) runs one pARTn saddle point search around each of these atoms, distributed over the LAMMPS instances. A successful search gives the initial minimum, the saddle point and the final minimum of an event.

### 3. Reference event table

`ReferenceEventTable.add_events` keeps a found event only if it is valid:

- its energy barrier is between `emin_event` and `emax_event`,
- its backward barrier is not lower than `emin_event`,
- it is not highly asymmetric,
- it is not already in the table.

The valid events are stored as generic events, with the atomic environment of their central atom, their symmetries (see [Symmetries](symmetries.md)) and their rate constant. If the reference table is still empty, the simulation stops. The new environments are then added to the visited environments.

### 4. Refinement

`ReferenceEventTable.has_id_subset_table` selects the reference events whose environment is present in the current configuration. [`Refinement.execute`](api/refinement.md) applies each of them to every atom that has this environment:

- [`PointSetRegistration`](api/point_set_registration.md) finds the rotation, translation and permutation that map the reference event onto the local neighborhood of the atom. The symmetric variants of the event are generated the same way.
- Events that contribute most to the total rate (`refine_thr`) are refined: pARTn converges the saddle point again in the current configuration, so the barrier includes the local elastic deformation.
- Other events keep the barrier of the reference event.

The results form the [`ActiveEventTable`](api/event_table.md) of the step. With event recycling, the active events that the previous step did not affect are kept instead of being refined again (see [Event Recycling](recycling.md)).

### 5. Selection and reconstruction

Each active event $i$ has the rate constant

$$
k_i = k_i^0 \exp\left(-\frac{E_i}{k_B T}\right)
$$

where $E_i$ is its energy barrier in eV, $T$ the temperature in K, $k_B = 8.6173303 \times 10^{-5}$ eV/K, and $k_i^0$ the prefactor in ps$^{-1}$. With `style = constant` in `[RateConstant]`, $k_i^0 = k_0$ for every event (see [`RateConstant`](api/rate_constant.md)).

`KMC.reconstruction` selects an event with the rejection-free algorithm ([`rejection_free`](api/algorithms.md)), or with the bias if one is enabled. This is the Bortz-Kalos-Lebowitz (BKL) algorithm. With $k_\mathrm{tot} = \sum_i k_i$ and two uniform random numbers $u_1, u_2 \in [0, 1)$, the selected event $q$ satisfies

$$
\sum_{i=1}^{q-1} k_i < u_1 \, k_\mathrm{tot} \le \sum_{i=1}^{q} k_i
$$

so that event $q$ is selected with probability $k_q / k_\mathrm{tot}$. The simulated time advances by

$$
\Delta t = -\frac{\ln(1 - u_2)}{k_\mathrm{tot}}
$$

in ps, written in seconds in `pykmc.out`.

[`Reconstruction.reconstruct`](api/reconstruction.md) checks that the selected event really happens in the current configuration. Starting from the saddle point, it pushes the atoms toward each minimum, minimizes, and compares the result with the expected initial and final positions. If the reconstruction fails, the event is removed, its reference event is removed from the reference table, its environment is removed from the visited environments so that it will be searched again, and another event is selected.

### 6. Basin acceleration

When `basin` is enabled and the selected event is part of a basin of low barriers ([`DetectorThreshold`](api/basins.md)), `BasinsGenericEvents.execute` explores the states of the basin, computes the exit time and selects an exit event. The system then leaves the basin through that event instead of flickering between its states. See [Basins](basins.md).

### 7. Apply the event

The system takes the positions of the final minimum given by the reconstruction, and the simulated time advances by the time increment. The new positions are sent to all LAMMPS instances. The step is written to `pykmc.out`, `pykmc.events` and `pykmc.info` (see [Output Files](output_files.md)).

### 8. Update

With event recycling, the active table is pruned to keep only the events that can be reused at the next step. The neighbors lists and atomic environments are rebuilt for the new configuration. The reference table, the visited environments and the trajectory are saved.

## End of the simulation

The simulation stops:

- after `n_steps` steps, and writes a restart file (see [How to restart a simulation](user_guide.md#how-to-restart-a-simulation)),
- when the simulated time reaches `max_physical_time`,
- when all atoms have a crystalline environment, since no event is left to search,
- when no event is found at all, or when the reconstruction of every active event fails.
