import module_fiveeq_exact as feq_e
import module_fiveeq_POA as feq_m
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import module_oneD_numerical_funcs as oD

matplotlib.rcParams.update({
    'text.usetex': True,
    'font.family': 'serif',
    'font.size': 12,
    'axes.titlesize': 18,
    'axes.labelsize': 18,
    'legend.fontsize': 12,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
})

# Modulated time stepping parameters
N_regular_per_accelerated = 12  # Regular steps before acceleration
alpha = 0.1  # Acceleration factor
# Parameters
D = .1                      # Diffusion coefficient
nu_parallel = 1000.0         # Loss coefficient
a = 0.5                      # Threshold for Heaviside
v_min, v_max = 0.0, 1.0      # Domain in v
Nv = 100                     # Number of spatial points
# T = 10000                      # Final time
S = .15                      # Source term (constant)

out_history = True  # Set to True to output history for comparison
Nt = 750000
N_regular_per_accelerated = 12  # Regular steps before acceleration
alpha = 0.1  # Acceleration factor

f_final_m, f_history_m, t_final_m, t_history_m, v_m = oD.oneD_diffusion_modulated_advance(D, nu_parallel, a, v_min, v_max, Nv, Nt, S, alpha, N_regular_per_accelerated, Nt, out_history=out_history)

f_final_e, f_history_e, t_final_e, t_history_e, v_e = oD.oneD_diffusion_exact_advance(D, nu_parallel, a, v_min, v_max, Nv, Nt, S, Nt/N_regular_per_accelerated*2, out_history=out_history)

# Must not run the block above. jupyter notebook context is stupid
# Define the parameters
S = 1.0       # source
nu_c = 1.0    # collisional frequency
nu_par = 1e3  # parallel transit frequency
dt_safety = 2.3 # How many steps per cycle
num_cycles = 10 # Number of cycles to run
alpha = 0.1     # alpha parameter
N_exact_per_trapped = 12 # Number of exact steps per trapped step

# In latex, we will write
# Here, we choose $S = 1$, $\nu_c = 1$, $\nu_{||} = 10^3$, $\alpha = 0.01$, and $N_{exact} = 100$.

feq_m.fiveeq_modulated_init(
  source_rate=S,
  collision_frequency=nu_c,
  bounce_frequency=nu_par,
  rk4_steps_per_cycle=dt_safety,
  N_exact_per_trapped=N_exact_per_trapped,
  num_cycles=num_cycles,
  modulated_step_size = alpha
)
t_vals_m, y_vals_m = feq_m.fiveeq_modulated_advance()

feq_e.fiveeq_exact_init(
  source_rate=S,
  collision_frequency=nu_c,
  bounce_frequency=nu_par,
  rk4_steps_per_cycle=dt_safety,
  num_cycles=num_cycles,
)
t_vals_e, y_vals_e = feq_e.fiveeq_exact_advance()

plt.figure(figsize=(10, 6))


plt.plot(t_vals_e, y_vals_e[:, 3], label='5Eq model $f_{t1}$', color='blue')

plt.plot(t_history_e[:], f_history_e[:, 51], 'k--', label='1D model $f(0.4)$')

plt.plot(t_vals_m, y_vals_m[:, 3], 'b.', label='5Eq model $f_{o3}$')

plt.plot(t_history_m[:], f_history_m[:, 51], 'k.', label='1D model $f(0.4)$')

plt.legend()
plt.xlabel('Time')
plt.ylabel('Distribution Function')
plt.title('Comparison of 5Eq and 1D Models pseudo orbit aveeraged')
plt.grid()
plt.tight_layout()
plt.show()
