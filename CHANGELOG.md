# Changelog

All notable changes to pyKMC are listed in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and version numbers follow
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-17

First public release.

pyKMC is an adaptive kinetic Monte Carlo (aKMC) code. At each step, it identifies the
local atomic environment of every atom. Around atoms whose environment has not been seen
before, it searches new events and stores them as generic events in a reference
catalogue. On later steps, the catalogue is reused: generic events are reconstructed and
refined on the current configuration, and one event is selected with a rejection-free
algorithm.

pyKMC relies on external codes for three tasks. In this version:

- energies and forces are computed by an engine, currently
  [LAMMPS](https://github.com/lammps/lammps),
- saddle points are searched and refined with
  [pARTn](https://gitlab.com/mammasmias/artn-plugin) `v1.1.0`,
- generic events are mapped onto the current configuration by point set registration,
  with [IRA](https://github.com/mammasmias/IterativeRotationsAssignments).

### Features

- Atomic environments: common neighbor analysis, graphs (nauty), coordination, and their
  combinations (`cna/graph`, `diamond/graph`, `coordination/graph`).
- Event search and refinement, with symmetry detection of generic events.
- Rate constants with a constant prefactor.
- Basin acceleration with first passage time analysis.
- Recycling of events between steps.
- Active volumes, to run searches and refinements on a subset of the system.
- Regions (sphere, shell, box, plane) to define inactive and frozen atoms.
- Biased event selection (direction, point, topology).
- MPI parallelism: searches and refinements are distributed over several engine instances.
- Reproducible runs with a global seed (`[Control] seed`), and restart files.
- `pykmc.log` records the pyKMC version, git branch and commit of each run.
