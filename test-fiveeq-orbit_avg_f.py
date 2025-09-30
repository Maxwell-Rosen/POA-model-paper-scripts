import module_fiveeq_exact as feq_e
import module_fiveeq_POA_orbit_avg_f as feq_m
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
# Define the parameters


# Define the parameters
S = 1.0       # source
nu_c = 1.0    # collisional frequency
nu_par = 1e5  # parallel transit frequency
alpha = nu_c/nu_par/np.sqrt(3)
dt_safety = 2.3 # How many steps per cycle
end_time = 100 # end time in seconds

oa_f_lambda = 1.0  # Orbit averaging lambda parameter for implicit step. 1 is no orbit averaging, 0 is full orbit averaging
kappa = 0  # Fixed source nonuniformity parameter. Fully non-uniform source. 1 is nonuniform, 0 is uniform
nu_low_pass = nu_par * np.sqrt(3)  # Low-pass filter frequency. 0 turns it off. Should be nu_par*np.sqrt(3)

tau_OAP_nuC = 5.5
tau_FDP_nupar = 8.1  # Time constant for FDP phase

# In latex, we will write
# Here, we choose $S = 1$, $\nu_c = 1$, $\nu_{||} = 10^3$, $\alpha = 0.01$, and $N_{exact} = 100$.

model = feq_m.feq_m(
  source_rate=S,
  collision_frequency=nu_c,
  bounce_frequency=nu_par,
  rk4_steps_per_cycle=dt_safety,
  tau_OAP_nuC= tau_OAP_nuC,
  tau_FDP_nupar= tau_FDP_nupar,
  oa_f_lambda=oa_f_lambda,
  end_time=end_time,
  modulated_step_size=alpha,
  source_nonuniformity=kappa,
  nu_low_pass=nu_low_pass,
  # exact_integration=True,
  # end_after_converged=True,
)
t_vals_m, y_vals_m = model.advance()

# np.set_printoptions(threshold=np.inf)
# print(y_vals_m)


# plt.figure(figsize=(10, 4))
# plt.subplot(1,2,1)
# # plt.plot(t_vals_e, y_vals_e[:, 0], 'r.', label='Exact $f_{o1}$')
# # plt.plot(t_vals_e, y_vals_e[:, 1], 'm.', label='Exact $f_{o2}$')
# # plt.plot(t_vals_e, y_vals_e[:, 2], 'y.', label='Exact $f_{o3}$')
# plt.plot(t_vals_m, y_vals_m[:, 0], 'b.', label='Modulated $f_{o1}$')
# plt.plot(t_vals_m, y_vals_m[:, 1], 'g.', label='Modulated $f_{o2}$')
# plt.plot(t_vals_m, y_vals_m[:, 2], 'c.', label='Modulated $f_{o3}$')

# plt.hlines(model.f_1infinity, xmin=0, xmax=t_vals_m[-1], color='b', linestyle='--', label='$f_{o1}^{\\infty}$')
# plt.hlines(model.f_2infinity, xmin=0, xmax=t_vals_m[-1], color='g', linestyle='--', label='$f_{o2}^{\\infty}$')
# plt.hlines(model.f_3infinity, xmin=0, xmax=t_vals_m[-1], color='c', linestyle='--', label='$f_{o3}^{\\infty}$')
# plt.xscale('log')
# plt.xlabel('Time')
# plt.ylabel('$f$')
# # plt.title('Comparison of Modulated and Exact Solutions')
# plt.legend()
# plt.grid()

# plt.subplot(1,2,2)
# # plt.plot(t_vals_e, y_vals_e[:, 3], 'r.', label='Exact $f_{t1}$')
# # plt.plot(t_vals_e, y_vals_e[:, 4], 'm.', label='Exact $f_{t2}$')
# plt.plot(t_vals_m, y_vals_m[:, 3], 'b.', label='Modulated $f_{t1}$')
# plt.plot(t_vals_m, y_vals_m[:, 4], 'g.', label='Modulated $f_{t2}$')
# plt.hlines(model.f_Linfinity, xmin=0, xmax=t_vals_m[-1], color='b', linestyle='--', label='$f_{t1}^{\\infty}$')
# plt.xlabel('Time')
# plt.grid()
# plt.legend()

# plt.tight_layout()

# plt.close()

# print("did the simulation converge? ", model.correctly_converged)

skip_every = 1


plt.figure(figsize=(10, 4))
plt.subplot(1,2,1)
# plt.plot(t_vals_e, y_vals_e[:, 0], 'r.', label='Exact $f_{o1}$')
# plt.plot(t_vals_e, y_vals_e[:, 1], 'm.', label='Exact $f_{o2}$')
# plt.plot(t_vals_e, y_vals_e[:, 2], 'y.', label='Exact $f_{o3}$')
plt.plot(y_vals_m[::skip_every, 0], 'b', label='Modulated $f_{o1}$')
plt.plot(y_vals_m[::skip_every, 0], 'bo', markersize=5)
plt.plot(y_vals_m[::skip_every, 1], 'g', label='Modulated $f_{o2}$')
plt.plot(y_vals_m[::skip_every, 1], 'go', markersize=5)
plt.plot(y_vals_m[::skip_every, 2], 'c', markersize=5, label='Modulated $f_{o3}$')
plt.plot(y_vals_m[::skip_every, 2], 'co', markersize=5)

plt.hlines(model.f_1infinity, xmin=0, xmax=len(t_vals_m), color='b', linestyle='--', label='$f_{o1}^{\\infty}$')
plt.hlines(model.f_2infinity, xmin=0, xmax=len(t_vals_m), color='g', linestyle='--', label='$f_{o2}^{\\infty}$')
plt.hlines(model.f_3infinity, xmin=0, xmax=len(t_vals_m), color='c', linestyle='--', label='$f_{o3}^{\\infty}$')
plt.vlines(5.5, ymin=-1.25, ymax=2.25, color='k', linestyle='--', label='FDP phase start')
# plt.ylim([-1.25, 2.25])
plt.xlabel('Step number')
plt.ylabel('$f$')
# plt.title('Comparison of Modulated and Exact Solutions')
plt.legend(loc='lower right')
plt.grid()

plt.subplot(1,2,2)
# plt.plot(t_vals_e, y_vals_e[:, 3], 'r.', label='Exact $f_{t1}$')
# plt.plot(t_vals_e, y_vals_e[:, 4], 'm.', label='Exact $f_{t2}$')
plt.plot(y_vals_m[::skip_every, 3], 'b.', label='Modulated $f_{t1}$')
plt.plot(y_vals_m[::skip_every, 4], 'g.', label='Modulated $f_{t2}$')
plt.hlines(model.f_Linfinity, xmin=0, xmax=len(t_vals_m), color='b', linestyle='--', label='$f_{t1}^{\\infty}$')
plt.vlines(5.5, ymin=0.0, ymax=np.max(y_vals_m[:, 4]), color='k', linestyle='--', label='FDP phase start')
plt.xlabel('Step number')
plt.grid()
plt.legend()

plt.tight_layout()

plt.show()
