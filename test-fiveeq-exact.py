import module_fiveeq_exact as feq_e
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
nu_par = 1e5  # parallel transit frequency
alpha = nu_c/nu_par/np.sqrt(3)
dt_safety = 1 # How many steps per cycle
end_time = 10 # end time in seconds

oa_f_lambda = 1.0  # Orbit averaging lambda parameter for implicit step
kappa = 1.0  # Fixed source nonuniformity parameter. Fully non-uniform source
nu_low_pass = 0 #nu_par * np.sqrt(3)  # Low-pass filter frequency. 0 turns it off. Should be nu_par*np.sqrt(3)

tau_OAP_nuC = 5.5 * 5 
tau_FDP_nupar = 8.1 * 5  # Time constant for FDP phase

model = feq_e.feq_e(
  source_rate=S,
  collision_frequency=nu_c,
  bounce_frequency=nu_par,
  dt_safety=dt_safety,
  end_time=end_time,
  # end_after_converged=True,
)
t_vals_m, y_vals_m = model.advance()

# np.set_printoptions(threshold=np.inf)
# print(y_vals_m)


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
plt.savefig('test-fiveeq-orbit_avg_f.png', dpi=300)
plt.close()
# plt.show()