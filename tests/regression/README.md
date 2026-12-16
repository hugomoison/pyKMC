# Regression systems

Systems developers run by hand to check that a change does not break a given feature. They have no reference outputs and are not documented.

- `Ni_fcc_4000at_monovacancy+sia`: vacancy and SIA recombination.
- `Cu_fcc_sia`: vacancy and SIA recombination, with stronger elastic effects than in Ni.
- `Fe_bcc_6746at_bivacancies`: 4 vacancies in a 2x1NN configuration, for basins and flickering.
- `NiCr_fcc_447at_slab_monovacancy`: alloy slab built so that `atom_coloring_mode = grey` mis-reconstructs events while `full` does not. See the header of `input.in.template`. Also used by `tests/test_active_volume_reset.py`.
- `NiSi_Surface`: NiSi surface with an MTP potential. Requires LAMMPS built with the MLIP package.

Run them like the examples, from their directory: `mpirun -n 8 python -m pykmc -in input.in`.
