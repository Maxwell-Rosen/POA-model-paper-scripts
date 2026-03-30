Packages needed are matplotlib, numpy, and JAX. I used a mamba environment based on the pgkyl repo https://github.com/ammarhakim/postgkyl, then added JAX to it.

Modules have the prefix "module_*.py". These are the different files to import for the different equations to solve. 

Test cases start with "test_*.py". These are single scripts to plot and use the different modules.

Files that are used to produce figures in the paper have the prefix "paper_*".

Figure 1: Run paper_plot_hamiltonian_contours.py
Figure 2: Run paper_oneD-toy-diffusion-analytic.py
Figure 3: Run paper_oneD-numerical-solve-compare.ipynb
Figure 4: Run paper_oneD-numerical-solve-compare.ipynb
Figure 5: Run paper_trapped_phase_space.py
Figure 6: Run paper_fiveeq_time_evolution_demonstration.ipynb
Figure 7: Run paper_fiveeq_time_evolution_demonstration.ipynb
Figure 8: First run fiveeq_POA_noise_vs_tau_per_phase.py, then run paper_fiveeq_optimize_plotting.py
Figure 9: Run paper_directly_compare_models_inside.ipynb and paper_directly_compare_models_outside.ipynb
Figure A.10: This one is more tricky. There is a bash script to generate the figure that's not here. I should add it. I used a python script to plot the csv file.
Figure B.11: Run paper_fiveeq_time_evolution_demonstration_localized.ipynb
Figure B.12: Run paper_fiveeq_time_evolution_demonstration_localized.ipynb
Figure C.13: Run paper_pareto-front.py
Figure C.14: First run fiveeq_POA_converge_without_orbit_average.py, then run paper_fiveeq_optimize_plotting_without_orbit_average.py
Figure D.15: Run paper_continuum_trapped_line.py
