import module_fiveeq_POA_localized as feq_m
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import os

# Create data directory if it doesn't exist
os.makedirs('data', exist_ok=True)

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
alpha = nu_c/nu_par/np.sqrt(3)/10  # Fixed alpha parameter
dt_safety = 2.3 # How many steps per cycle
t_end = 100 # end time in seconds
kappa = 1.0  # Fixed source nonuniformity parameter

tau_FDP_nup_array = np.round(np.linspace(0.1, 15, 100),1)  # Time for FDP phase per cycle
tau_OAP_nuc_array = np.round(np.linspace(0.1, 10, 100),1)  # Time for OAP phase per cycle

hardreset = False

if ( not hardreset and 
     os.path.exists('data/optimize_FDP_OAP_RMS_noise.npy') and 
     np.load('data/optimize_FDP_OAP_RMS_noise.npy').shape == (len(tau_FDP_nup_array), len(tau_OAP_nuc_array)) and
     np.all(np.load('data/optimize_FDP_OAP_RMS_noise.npy') >= 0)):
  # If the results file already exists and is valid, load it
   results = np.load('data/optimize_FDP_OAP_RMS_noise.npy')
   print("Loading existing results...")
else:
  # Explore the grid of points for the time spent in each phase and measure the RMS error
  # in the final solution compared to analytic steady-state
  results = np.zeros((len(tau_FDP_nup_array), len(tau_OAP_nuc_array)))
  print("Computing RMS error for different time phase durations...")

  for iF in range(len(tau_FDP_nup_array)):
      tau_FDP_nup = tau_FDP_nup_array[iF]
      print(f"Testing tau_FDP nu_parallel = {tau_FDP_nup}")
      for iO in range(len(tau_OAP_nuc_array)):
          tau_OAP_nuc = tau_OAP_nuc_array[iO]
          print(f"Testing tau_OAP nu_C = {tau_OAP_nuc}")
          
          model = feq_m.feq_m(
              source_rate=S,
              collision_frequency=nu_c,
              bounce_frequency=nu_par,
              rk4_steps_per_cycle=dt_safety,
              tau_FDP_nupar=tau_FDP_nup,
              tau_OAP_nuC=tau_OAP_nuc,
              end_time=t_end,
              modulated_step_size=alpha,
              source_nonuniformity=kappa
          )
          t_vals_m, y_vals_m = model.advance()
          
          # Use final third of simulation for steady-state analysis
          len_yvals_m = len(y_vals_m[:, 0])
          num_vals_behind = len_yvals_m // 3
          
          # Compute errors from analytic steady-state values
          ft1_error = y_vals_m[-num_vals_behind:, 0] - model.f_1infinity
          ft2_error = y_vals_m[-num_vals_behind:, 1] - model.f_2infinity
          ft3_error = y_vals_m[-num_vals_behind:, 2] - model.f_3infinity
          
          # Compute RMS error from analytic values across all points and components
          all_errors = np.concatenate([ft1_error, ft2_error, ft3_error])
          rms_error = np.sqrt(np.mean(all_errors**2))

          results[iF, iO] = rms_error
          print(f"    RMS error = {rms_error:.6e}")

  # Save the results to a file
  np.save('data/optimize_FDP_OAP_RMS_noise.npy', results)
  print("Results saved to data/optimize_FDP_OAP_RMS_noise.npy")

plt.figure(figsize=(10, 4))

im = plt.imshow(results, aspect='auto', origin='lower',
        extent=(tau_OAP_nuc_array[0], tau_OAP_nuc_array[-1], tau_FDP_nup_array[0], tau_FDP_nup_array[-1]),
        cmap='inferno', interpolation='nearest', norm=matplotlib.colors.LogNorm())
cbar = plt.colorbar(im, label='RMS error')
cbar.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, p: f'{x:.2f}'))
# cbar.ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda x, p: f'{x:.2f}'))
plt.grid(False)
plt.xlabel(r'$\tau_{OAP} \nu_c$')
plt.ylabel(r'$\tau_{FDP} \nu_\parallel$')

# Put stars over all cells where the RMS error is minimum
min_error = np.min(results)
for iF in range(len(tau_FDP_nup_array)):
    for iO in range(len(tau_OAP_nuc_array)):
        if results[iF, iO] == min_error:
            plt.text(tau_OAP_nuc_array[iO], tau_FDP_nup_array[iF], '*', color='white', ha='center', va='center', fontsize=12)

plt.tight_layout()
plt.savefig('../optimize_FDP_OAP_RMS_noise.pdf', bbox_inches='tight')
plt.show()
