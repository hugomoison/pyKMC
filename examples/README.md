# Examples : 

This directory contains example atomistic systems used to test and illustrate the code.  

Each example is provided as a separate subdirectory.

## How to run an example

Each example directory contains an `input.in.template` file.

To run a simulation:
1. Copy the template input file:
```bash
cp input.in.template input.in
``` 
`input.in` files are user-specific and are not tracked. Do not modify input.in.template.

2. Edit ```input.in``` if needed. 
3. Run the simulation. Default template values are intended to be run in parallel with mpi using at least 8 cores. For example : 
```bash
mpirun -n 8 python -m pykmc -in input.in 
``` 

## Failed refinements in the output

The `expected_outputs/` files come from earlier runs and do not show the
newer `refinements_info` keys. Each failed refinement now adds a record to
`refinements_info.failures` in `pykmc.info`. For example, one step of
`Cu_fcc_2047at_monovacancy` with `r_nevalf_max = 60` and `r_max_attempts = 1`
gives:

```yaml
- type: EVENT_NOT_FOUND
  ref_event: 2
  central_atom: 883
  sym: 0
  dE_reference: 0.675093344340894
  partn_code: -10
  partn_message: NUMBER OF STEPS EXCEEDS THE LIMIT
```

`dE_reference` is the reference barrier (eV); `partn_code` and `partn_message`
are the error of the last pARTn attempt. The matching line in `pykmc.log` is:

```text
:=> Refinements accepted: 0/12 (0.0%), 0 PSR rejections, 0 generic events
```

# Nickel systems : 

Nickel systems are the simplest examples provided. 
Nickel has relatively weak elastic effects and is well suited for basic testing and validation 

- `./Ni_fcc_2047at_monovacancy` : 
Simplest example, system with 1 vacancy. 

- `./Ni_fcc_4001at_sia`: 
Isolated SIA, test of intersitial handling and symmetries.

- `./Ni_fcc_4000at_monovacancy+sia` : 
Vacancy-SIA recombination test.


# Iron system : 

- `Fe_bcc_6746at_bivacancies` : 
4 vacancies in a 2x1NN initial configuration. Well suited to study basins and flickering.

# Copper system : 

- `Cu_fc `: 
Vacancy-SIA recombination test. Stronger elastic effects than in Nickel systems.

# Nickel-Chromium alloy system : 

- `./NiCr_fcc_447at_slab_monovacancy` : 
First alloy example: an FCC(100) surface slab with 1 top-surface vacancy, ~15% random
Cr, and an alternating Cr/Ni shell around the vacancy. A hands-on demonstration of
`atom_coloring_mode`: with the default species-resolved `full` the run is clean, while
species-blind `grey` mis-reconstructs catalogued events onto sites of the wrong species
(`Reconstruction fails (reference event N)` in `pykmc.log`). The system is intentionally
constructed to make this happen, so it doubles as a regression check for the coloring
feature. Keep basin acceleration on for the contrast to appear -- the header of
`input.in.template` walks you through it.
