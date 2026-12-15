# Random numbers and reproducibility

[TOC]

A pyKMC run is driven by a single integer seed, `[Control] seed`. Running the same input twice with the same seed and the same MPI layout gives the same trajectory. All seeding logic lives in `pykmc/rng.py`.

## Why this module exists

Several parts of a KMC step are random:

- the choice of the atoms on which event searches are centered (`KMC.central_atoms_research`);
- the initial push and the Lanczos vectors of every pARTn search and refinement (`zseed`);
- the selected event and the time step (`rejection_free`);
- the exit time and the exit state of a basin (`FPTASelector`).

If any of these draws is not controlled by the seed, the run cannot be reproduced, and a bug seen once cannot be replayed.

## Architecture

```mermaid
graph LR;
A("[Control] seed") --> B("resolve_seed()<br>0 → random seed, written in the log");
B --> C("step_rng(seed, step)<br>one Generator per KMC step");
C --> D["rejection_free"];
C --> E["central_atoms_research"];
C --> F["FPTASelector"];
C --> G["EventSearch<br>Refinement<br>BasinsGenericEvents"];
G --> H("draw_seed(rng)<br>one int per task");
H --> I["Engine<br>partn_search / partn_refine<br>(zseed: int)"];
```

```
pykmc/rng.py
  resolve_seed(seed)       # 0 → draw a seed; other values are returned unchanged
  step_rng(seed, step)     # np.random.default_rng([seed, step])
  draw_seed(rng)           # int in [1, 2**30) for a task sent to the engine
```

At the start of `KMC.run()` the seed is resolved and written in the log (`:=> Random seed = ...`). At the start of every step, `KMC` creates `self.rng = step_rng(self.seed, step)` and passes it to every component that draws random numbers during that step.

## Rules for developers

### 1. Never use the global generators

Do not call `random.random()`, `random.choice()`, `np.random.random()` or any other `np.random.<function>()`. They are not seeded by `[Control] seed`.

A class or function that needs random numbers takes a generator:

```python
def __init__(self, ..., rng: np.random.Generator | None = None) -> None:
    self.rng = rng if rng is not None else np.random.default_rng()
```

The `None` default (a fresh unseeded generator) keeps the class usable on its own, for example in tests. In a simulation, `KMC` always passes the step generator.

### 2. Send a seed to the engine, not the generator

A task executed by the engine (search, refinement) receives an integer seed drawn on the submitting side:

```python
future = self.manager.partn_search(
    config=self.config,
    central_atom_idx=atom,
    ...,
    zseed=draw_seed(self.rng),
)
```

Never send the `Generator` itself. Tasks are serialized to the MPI workers: each task would receive a copy of the generator in the same state, all tasks would draw the same numbers, and the generator on rank 0 would never advance.

`draw_seed` never returns 0 and stays far below the int32 limit, so the engine can derive further seeds with a small offset. `partn_refine` uses `zseed + attempt` for its retries.

### 3. Keep the order deterministic

The order of the draws is part of the trajectory. If two runs iterate over the same items in a different order, they consume the random numbers differently and diverge.

The main trap is iterating over a `set` of `str`: its order depends on `PYTHONHASHSEED` and changes at every Python run. Atomic environment ids are `str`, so sort them before iterating:

```python
new_environments = sorted(set(environment_list).difference(visited))
```

Results of tasks must also be read in submission order (`for f in futures: f.result()`), not in completion order.

### 4. Adding a draw is local to a step

Each step has its own generator, derived only from `(seed, step)`. Adding or removing a draw changes the following draws of the same step, but not the other steps.

## Restart

Because the generator of step N depends only on `(seed, N)`, a run restarted at step N draws exactly the same numbers as the original run, provided the restored state (positions, tables) is identical. No generator state needs to be saved: the restart file only stores the resolved seed.

On restart, `KMC._get_seed()` reuses the saved seed when the input has `seed = 0`. A non-zero input seed always wins, with a warning if it differs from the saved one.

## Limits

Exact reproduction requires the same seed **and** the same MPI layout: number of ranks, `n_sessions` and `group_size`. The engine sums forces in an order that depends on its domain decomposition. Floating-point additions are not associative, so a different layout gives differences at the last bit, which a minimization or a saddle search can amplify into a different event.

Reproduction at the bit level is not guaranteed across machines, compilers, LAMMPS versions, or with OpenMP, KOKKOS or GPU acceleration.

## Testing

Pass a seeded generator to get deterministic draws:

```python
idx, delta_t, ktot = rejection_free(rates, rng=np.random.default_rng(42))
```

To force a given value, pass any object with the needed method:

```python
class _ConstantRng:
    def __init__(self, value):
        self.value = value

    def random(self):
        return self.value


rejection_free(rates, rng=_ConstantRng(0.0))
```

See `tests/test_rng.py` and `tests/test_algorithms.py`.
