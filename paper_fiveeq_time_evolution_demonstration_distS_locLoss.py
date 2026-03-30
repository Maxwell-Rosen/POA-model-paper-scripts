import module_fiveeq_POA_distS_locLoss as feq_m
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
S = 1.0       # source
nu_c = 1.0    # collisional frequency
nu_par = 1e5  # parallel transit frequency
dt_safety = 2.3 # How many steps per cycle
end_time = 16.59 # Number of cycles to run
tau_OAP_nuC_default = 5.5
tau_FDP_nupar_default = 4.7 * np.sqrt(3)*2  # Time constant for FDP phase

alpha = nu_c/nu_par*np.sqrt(3)  # Modulation parameter
# In latex, we will write
# Here, we choose $S = 1$, $\nu_c = 1$, $\nu_{||} = 10^3$, $\alpha = 0.01$, and $N_{exact} = 100$.

model_feq_m = feq_m.feq_m(
  source_rate=S,
  collision_frequency=nu_c,
  bounce_frequency=nu_par,
  dt_safety=dt_safety,
  tau_OAP_nuC=tau_OAP_nuC_default,
  tau_FDP_nupar=tau_FDP_nupar_default,
  end_time=end_time,
  modulated_step_size=alpha,
  nu_low_pass=np.sqrt(3)*nu_par
  # oa_f_lambda=0,
)
t_vals_m, y_vals_m = model_feq_m.advance()

# Analytical steady state solution
f_1infinity_linalg = model_feq_m.f_1infinity
f_2infinity_linalg = model_feq_m.f_2infinity
f_3infinity_linalg = model_feq_m.f_3infinity
f_Linfinity_linalg = model_feq_m.f_Linfinity

f_1f = y_vals_m[-2,0]
f_2f = y_vals_m[-2,1]
f_3f = y_vals_m[-2,2]
f_Lf = y_vals_m[-2,3]
f_ef = y_vals_m[-2,4]
print("Error in modulated solution:")
print("Error in final f1: ", abs(f_1f - f_1infinity_linalg)/f_1infinity_linalg)
print("Error in final f2: ", abs(f_2f - f_2infinity_linalg)/f_2infinity_linalg)
print("Error in final f3: ", abs(f_3f - f_3infinity_linalg)/f_3infinity_linalg)
print("Error in final fL: ", abs(f_Lf - f_Linfinity_linalg)/f_Linfinity_linalg)
print("Error in final fe: ", abs(f_ef - f_Linfinity_linalg)/f_Linfinity_linalg)

print("Modulated integrator took ", len(t_vals_m)-1, " steps.")

plt.figure(figsize=(10, 4))

plt.subplot(1,2,1)
# plt.title("POA RK4")
plt.plot( y_vals_m[:-2,0], '.--', label=r'$f_{o1}$')
plt.plot( y_vals_m[:-2,1], '.--', label=r'$f_{o2}$')
plt.plot( y_vals_m[:-2,2], '.--', label=r'$f_{o3}$')
plt.axhline(f_1infinity_linalg, color='black', linestyle='--', label=r'$f_{o1,\infty}$')
plt.axhline(f_2infinity_linalg, color='black', linestyle='--', label=r'$f_{o2,\infty}$')
plt.axhline(f_3infinity_linalg, color='black', linestyle='--', label=r'$f_{o3,\infty}$')
# plt.xlabel('Time')
# plt.ylabel(r'$f(t)$')
plt.legend(frameon=False, ncol=2, loc='upper left', bbox_to_anchor=(0.15, 1))
# plt.grid(True)
plt.xlabel(r'Step Number')
plt.text(115, 0, r'\bf (a)', fontsize=16, verticalalignment='bottom', horizontalalignment='left')

# plt.ylim([-0.0025, 0.025])
plt.tight_layout()

plt.subplot(1,2,2)
plt.plot( y_vals_m[:-2,3], '.--', label=r'$f_{t1}$', color='lightcoral')
plt.plot( y_vals_m[:-2,4], '.--', label=r'$f_{t2}$', color='mediumpurple')
plt.axhline(f_Linfinity_linalg, color='black', linestyle='--', label=r'$f_{t1,\infty} = f_{t2,\infty}$')
plt.xlabel(r'Step Number')
# plt.ylabel(r'$f(t)$')
plt.text(115, 0, r'\bf (b)', fontsize=16, verticalalignment='bottom', horizontalalignment='left')
plt.legend(frameon=False)
# plt.grid(True)
# plt.ylim([-0.00001, 0.00012])

plt.tight_layout()

# plt.show()
plt.savefig('../fiveeq_modulated_vs_exact_long_term_distS_locLoss.pdf', bbox_inches='tight')