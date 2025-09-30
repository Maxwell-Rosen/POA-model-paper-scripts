import module_fiveeq_exact as feq_e
import module_eighteq_POA_counterlocLoss as feq_m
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
alpha = 0.001
dt_safety = 1 # How many steps per cycle
end_time = 10 # end time in seconds

oa_f_lambda = 1.0  # Orbit averaging lambda parameter for implicit step. 1 is no orbit averaging, 0 is full orbit averaging
kappa = 0  # Fixed source nonuniformity parameter. Fully non-uniform source. 1 is nonuniform, 0 is uniform
nu_low_pass = 0 #nu_par * np.sqrt(3)  # Low-pass filter frequency. 0 turns it off. Should be nu_par*np.sqrt(3)

tau_OAP_nuC = 0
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
  exact_integration=True,
  # end_after_converged=True,
)
t_vals_m, y_vals_m = model.advance()

skip_every = 100


plt.figure(figsize=(12, 8))

# Individual subplot for ft1
plt.subplot(3, 2, 1)
plt.plot(y_vals_m[::skip_every, 0], 'b-', linewidth=2)
plt.plot(y_vals_m[::skip_every, 0], 'bo', markersize=3)
plt.hlines(model.f_1infinity, xmin=0, xmax=len(y_vals_m[::skip_every]), color='b', linestyle='--', alpha=0.7, label='$f_{o1}^{\\infty}$')
plt.xlabel('Step number')
plt.ylabel('$f_{o1}$')
plt.title('$f_{o1}$ Evolution')
plt.legend()
plt.grid(alpha=0.3)

# Individual subplot for ft2
plt.subplot(3, 2, 2)
plt.plot(y_vals_m[::skip_every, 1], 'g-', linewidth=2)
plt.plot(y_vals_m[::skip_every, 1], 'go', markersize=3)
plt.hlines(model.f_2infinity, xmin=0, xmax=len(y_vals_m[::skip_every]), color='g', linestyle='--', alpha=0.7, label='$f_{o2}^{\\infty}$')
plt.xlabel('Step number')
plt.ylabel('$f_{o2}$')
plt.title('$f_{o2}$ Evolution')
plt.legend()
plt.grid(alpha=0.3)

# Individual subplot for ft3
plt.subplot(3, 2, 3)
plt.plot(y_vals_m[::skip_every, 2], 'c-', linewidth=2)
plt.plot(y_vals_m[::skip_every, 2], 'co', markersize=3)
plt.hlines(model.f_3infinity, xmin=0, xmax=len(y_vals_m[::skip_every]), color='c', linestyle='--', alpha=0.7, label='$f_{o3}^{\\infty}$')
plt.xlabel('Step number')
plt.ylabel('$f_{o3}$')
plt.title('$f_{o3}$ Evolution')
plt.legend()
plt.grid(alpha=0.3)

# Individual subplot for ft4
plt.subplot(3, 2, 4)
plt.plot(y_vals_m[::skip_every, 3], 'r-', linewidth=2)
plt.plot(y_vals_m[::skip_every, 3], 'ro', markersize=3)
plt.hlines(model.f_4infinity, xmin=0, xmax=len(y_vals_m[::skip_every]), color='r', linestyle='--', alpha=0.7, label='$f_{o4}^{\\infty}$')
plt.xlabel('Step number')
plt.ylabel('$f_{o4}$')
plt.title('$f_{o4}$ Evolution')
plt.legend()
plt.grid(alpha=0.3)

# Individual subplot for fL
plt.subplot(3, 2, 5)
plt.plot(y_vals_m[::skip_every, 4], 'b-', linewidth=2)
plt.plot(y_vals_m[::skip_every, 4], 'bs', markersize=3)
plt.hlines(model.f_Linfinity, xmin=0, xmax=len(y_vals_m[::skip_every]), color='b', linestyle='--', alpha=0.7, label='$f_{t1}^{\\infty}$')
plt.xlabel('Step number')
plt.ylabel('$f_{t1}$')
plt.title('$f_{t1}$ Evolution (Loss)')
plt.legend()
plt.grid(alpha=0.3)

# Individual subplot for fe
plt.subplot(3, 2, 6)
plt.plot(y_vals_m[::skip_every, 5], 'g-', linewidth=2)
plt.plot(y_vals_m[::skip_every, 5], 'g^', markersize=3)
plt.hlines(model.f_einfinity, xmin=0, xmax=len(y_vals_m[::skip_every]), color='g', linestyle='--', alpha=0.7, label='$f_{t2}^{\\infty}$')
plt.xlabel('Step number')
plt.ylabel('$f_{t2}$')
plt.title('$f_{t2}$ Evolution (Escape)')
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.show()
