import module_fiveeq_exact as feq_e
import module_fiveeq_POA as feq_m
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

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

# S = 1.0       # source
# nu_c = 1.0    # collisional frequency
# nu_par = 1e5  # parallel transit frequency
# alpha = 1e-5     # alpha parameter
# dt_safety = 2.3 # How many steps per cycle
# end_time = 100 # end time in seconds
tau_OAP_nuC = 5.5  # Time constant for OAP phase
tau_FDP_nupar = 8.1  # Time constant for FDP phase


# Define the parameters
S = 1.0       # source
nu_c = 1.0    # collisional frequency
nu_par = 1e5  # parallel transit frequency
alpha = nu_c/nu_par/np.sqrt(3)     # alpha parameter
dt_safety = 2.3 # How many steps per cycle
end_time = 100 # end time in seconds

# In latex, we will write
# Here, we choose $S = 1$, $\nu_c = 1$, $\nu_{||} = 10^3$, $\alpha = 0.01$, and $N_{exact} = 100$.

model = feq_m.feq_m(
  source_rate=S,
  collision_frequency=nu_c,
  bounce_frequency=nu_par,
  rk4_steps_per_cycle=dt_safety,
  tau_OAP_nuC= tau_OAP_nuC,
  tau_FDP_nupar= tau_FDP_nupar,
  end_time=end_time,
  modulated_step_size=alpha,
  end_after_converged=True,
)

t_vals_m, y_vals_m = model.advance()

np.set_printoptions(threshold=np.inf)
print(t_vals_m)
plt.plot(np.diff(t_vals_m), '-')
plt.show()

plt.figure(figsize=(10, 4))
plt.subplot(1,2,1)
# plt.plot(t_vals_e, y_vals_e[:, 0], 'r.', label='Exact $f_{o1}$')
# plt.plot(t_vals_e, y_vals_e[:, 1], 'm.', label='Exact $f_{o2}$')
# plt.plot(t_vals_e, y_vals_e[:, 2], 'y.', label='Exact $f_{o3}$')
plt.plot(t_vals_m, y_vals_m[:, 0], 'b-.', label='Modulated $f_{o1}$')
plt.plot(t_vals_m, y_vals_m[:, 1], 'g-', label='Modulated $f_{o2}$')
plt.plot(t_vals_m, y_vals_m[:, 2], 'c-', label='Modulated $f_{o3}$')

plt.hlines(model.f_1infinity, xmin=0, xmax=model.tf, color='b', linestyle='--', label='$f_{o1}^{\\infty}$')
plt.hlines(model.f_2infinity, xmin=0, xmax=model.tf, color='g', linestyle='--', label='$f_{o2}^{\\infty}$')
plt.hlines(model.f_3infinity, xmin=0, xmax=model.tf, color='c', linestyle='--', label='$f_{o3}^{\\infty}$')

plt.xlabel('Time')
plt.ylabel('$f$')
# plt.title('Comparison of Modulated and Exact Solutions')
plt.legend()
plt.grid()

plt.subplot(1,2,2)
# plt.plot(t_vals_e, y_vals_e[:, 3], 'r.', label='Exact $f_{t1}$')
# plt.plot(t_vals_e, y_vals_e[:, 4], 'm.', label='Exact $f_{t2}$')
plt.plot(t_vals_m, y_vals_m[:, 3], 'b.', label='Modulated $f_{t1}$')
plt.plot(t_vals_m, y_vals_m[:, 4], 'g.', label='Modulated $f_{t2}$')
plt.xlabel('Time')
plt.grid()
plt.legend()

plt.tight_layout()

plt.show()