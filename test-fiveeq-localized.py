import module_fiveeq_exact as feq_e
import module_fiveeq_POA_localized as feq_m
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


# Define the parameters
S = 1.0       # source
nu_c = 1.0    # collisional frequency
nu_par = 1e2  # parallel transit frequency
dt_safety = 2.3 # How many steps per cycle
num_cycles = 10 # Number of cycles to run
alpha = nu_c/nu_par/np.sqrt(3)
N_step_OAP = 1 # Number of OAP steps per trapped step
N_step_FDP = 15 # Number of exact steps per trapped step
kappa = 1  # Source nonuniformity parameter

# In latex, we will write
# Here, we choose $S = 1$, $\nu_c = 1$, $\nu_{||} = 10^3$, $\alpha = 0.01$, and $N_{exact} = 100$.

model = feq_m.feq_m(
  source_rate=S,
  collision_frequency=nu_c,
  bounce_frequency=nu_par,
  rk4_steps_per_cycle=dt_safety,
  N_step_FDP=N_step_FDP,
  N_step_OAP=N_step_OAP,
  end_time=num_cycles,
  modulated_step_size=alpha,
  source_nonuniformity=kappa,
  # end_after_converged=True
)
t_vals_m, y_vals_m = model.advance()

# model_exact = feq_e.feq_e(
#   source_rate=S,
#   collision_frequency=nu_c,
#   bounce_frequency=nu_par,
#   rk4_steps_per_cycle=dt_safety,
#   num_cycles=num_cycles,
#   # end_after_converged=True
# )
# t_vals_e, y_vals_e = model_exact.advance()

num_vals_behind = 100
ft1 = y_vals_m[-num_vals_behind:, 0]
ft2 = y_vals_m[-num_vals_behind:, 1]
ft3 = y_vals_m[-num_vals_behind:, 2]
var_f = np.mean([np.var(ft1), np.var(ft2), np.var(ft3)])
print(r"Variance of $f_o = \mathrm{" + str(var_f) + r"}$")


plt.figure(figsize=(10, 4))
plt.subplot(1,2,1)
# plt.plot(t_vals_e, y_vals_e[:, 0], 'r.', label='Exact $f_{o1}$')
# plt.plot(t_vals_e, y_vals_e[:, 1], 'm.', label='Exact $f_{o2}$')
# plt.plot(t_vals_e, y_vals_e[:, 2], 'y.', label='Exact $f_{o3}$')
plt.plot(t_vals_m, y_vals_m[:, 0], 'b.', label='Modulated $f_{o1}$')
plt.plot(t_vals_m, y_vals_m[:, 1], 'g.', label='Modulated $f_{o2}$')
plt.plot(t_vals_m, y_vals_m[:, 2], 'c.', label='Modulated $f_{o3}$')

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