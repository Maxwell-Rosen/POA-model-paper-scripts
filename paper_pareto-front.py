import module_fiveeq_POA_orbit_avg_f as feq_m
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.cm as cm
from matplotlib.lines import Line2D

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
dt_safety = 2.3 # How many steps per cycle
end_time = 100 # Number of cycles to run
oa_f_lambda = 0.01  # Orbit averaging lambda parameter for implicit step

tau_OAP_nuC_default = 5.5
tau_FDP_nupar_default = 8.1  # Time constant for FDP phase

# num_vals_behind = 100
num_alpha = 40
alpha = (np.logspace(-6, 0, num_alpha))  # alpha parameter

c_kappa1    = '#1f77b4'  # blue — kappa = 1.0
c_kappa001  = '#ff7f0e'  # orange — kappa = 0.01
c_kappa0001 = '#2ca02c'  # green — kappa = 0.0001


# Hard reset option - set to True to force recomputation regardless of existing files
HARD_RESET = False

# Define parameter sets to explore
# oa_f_lambda can be a float (e.g. 1.0, 0.0) or the string 'alpha' meaning lambda=alpha_c/sqrt(2) at each step
parameter_sets = [
    # kappa = 1.0
    {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 1.0, 'oa_f_lambda': 1.0,     'color': c_kappa1, 'linestyle': '-',  'marker': 'o'},
    {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 1.0, 'oa_f_lambda': 1e-2,    'color': c_kappa1, 'linestyle': '-.',  'marker': '^'},
    {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 1.0, 'oa_f_lambda': 'alpha', 'color': c_kappa1, 'linestyle': ':',  'marker': 's'},
    {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 1.0, 'oa_f_lambda': 0.0,     'color': c_kappa1, 'linestyle': '--', 'marker': 'x'},

    # kappa = 0.1
    # {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 0.1, 'oa_f_lambda': 1.0,     'color': '#A90000', 'linestyle': '-',  'marker': 'o'},
    # {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 0.1, 'oa_f_lambda': 'alpha', 'color': '#A90000', 'linestyle': ':',  'marker': 's'},
    # {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 0.1, 'oa_f_lambda': 0.0,     'color': '#A90000', 'linestyle': '--', 'marker': 'x'},

    # kappa = 0.01
    {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 0.01, 'oa_f_lambda': 1.0,     'color': c_kappa001, 'linestyle': '-',  'marker': 'o'},
    {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 0.01, 'oa_f_lambda': 'alpha', 'color': c_kappa001, 'linestyle': ':',  'marker': 's'},
    {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 0.01, 'oa_f_lambda': 0.0,     'color': c_kappa001, 'linestyle': '--', 'marker': 'x'},

    # kappa = 0.001
    {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 0.0001, 'oa_f_lambda': 1.0,     'color': c_kappa0001, 'linestyle': '-',  'marker': 'o'},
    {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 0.0001, 'oa_f_lambda': 'alpha', 'color': c_kappa0001, 'linestyle': ':',  'marker': 's'},
    {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 0.0001, 'oa_f_lambda': 0.0,     'color': c_kappa0001, 'linestyle': '--', 'marker': 'x'},

    # Reference / kappa = 0.0: keep distinct (black)
    {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 0.0, 'oa_f_lambda': 1.0, 'color': '#000000', 'linestyle': ':', 'marker': '^'},
]

# Initialize results dictionaries
results_rms = {}

# Check if all result files exist and are valid (unless hard reset is enabled)
all_files_exist = True
if not HARD_RESET:
    for i, param_set in enumerate(parameter_sets):
        # Generate label from parameters including model type
        lambda_val = param_set['oa_f_lambda']
        lambda_str = 'alpha' if lambda_val == 'alpha' else str(lambda_val)
        label = f"OAP{param_set['tau_OAP_nuC']}_FDP{param_set['tau_FDP_nupar']}_kappa{param_set['kappa']}_lambda{lambda_str}"
        filename_rms = f"data/pareto_front_rms_{label}.npy"
        try:
            data_rms = np.load(filename_rms)
            if data_rms.shape != (num_alpha,) or not np.all(data_rms >= 0):
                all_files_exist = False
                break
            results_rms[label] = data_rms
        except FileNotFoundError:
            all_files_exist = False
            break
else:
    all_files_exist = False
    print("Hard reset enabled - forcing recomputation of all parameter sets...")

if not all_files_exist:
    print("Computing parameter sweeps...")
    
    # Main computation loop
    for i, param_set in enumerate(parameter_sets):
        # Generate label from parameters including model type
        lambda_val = param_set['oa_f_lambda']
        lambda_str = 'alpha' if lambda_val == 'alpha' else str(lambda_val)
        label = f"OAP{param_set['tau_OAP_nuC']}_FDP{param_set['tau_FDP_nupar']}_kappa{param_set['kappa']}_lambda{lambda_str}"
        print(f"Computing: tau_OAP_nuC = {param_set['tau_OAP_nuC']}, tau_FDP_nupar = {param_set['tau_FDP_nupar']}, kappa = {param_set['kappa']}, lambda = {lambda_str}...")
        std_err_f_current = np.zeros(len(alpha))

        for ia in range(len(alpha)):
            alpha_c = alpha[ia]

            # For lambda='alpha', set oa_f_lambda to alpha/sqrt(2) at the current step.
            oa_f_lambda_val = alpha_c if lambda_val == 'alpha' else lambda_val

            model = feq_m.feq_m(
                source_rate=S,
                collision_frequency=nu_c,
                bounce_frequency=nu_par,
                dt_safety=dt_safety,
                tau_FDP_nupar=param_set['tau_FDP_nupar'],
                tau_OAP_nuC=param_set['tau_OAP_nuC'],
                end_time=end_time,
                modulated_step_size=alpha_c,
                source_nonuniformity=param_set['kappa'],
                oa_f_lambda=oa_f_lambda_val,
            )
            t_vals_m, y_vals_m = model.advance()

            len_yvals_m = len(y_vals_m[:, 0])
            num_vals_behind = len_yvals_m // 3
            
            # Compute RMS error from analytic steady-state values
            ft1_error = y_vals_m[-num_vals_behind:, 0] - model.f_1infinity
            ft2_error = y_vals_m[-num_vals_behind:, 1] - model.f_2infinity
            ft3_error = y_vals_m[-num_vals_behind:, 2] - model.f_3infinity
            all_errors = np.concatenate([ft1_error, ft2_error, ft3_error])
            rms_error = np.sqrt(np.mean(all_errors**2))
            std_err_f_current[ia] = rms_error

            print(len(t_vals_m), "steps for alpha =", alpha_c, "with RMS error =", rms_error)

        # Store results
        results_rms[label] = std_err_f_current
        
        # Save individual result files
        np.save(f"data/pareto_front_rms_{label}.npy", std_err_f_current)
    
    print("All computations completed!")
else:
    print("Loading existing results...")

# Plotting section - single plot with all parameter sets
plt.figure(figsize=(8, 6))

for param_set in parameter_sets:
    lambda_val = param_set['oa_f_lambda']
    lambda_str = 'alpha' if lambda_val == 'alpha' else str(lambda_val)
    label = f"OAP{param_set['tau_OAP_nuC']}_FDP{param_set['tau_FDP_nupar']}_kappa{param_set['kappa']}_lambda{lambda_str}"

    kappa = param_set['kappa']
    if lambda_val == 'alpha':
        model_name = r'$\lambda=\alpha$'
    elif lambda_val == 1.0:
        model_name = r'$\lambda=1$'
    elif np.isclose(lambda_val, 1e-2):
        model_name = r'$\lambda=10^{-2}$'
    elif lambda_val == 0.0:
        model_name = r'$\lambda=0$'
    else:
        model_name = rf'$\lambda={lambda_val}$'

    if kappa == 0.0:
        kappa_label = '0'
    elif kappa == 1.0:
        kappa_label = '1'
    else:
        mantissa, exponent = f"{kappa:.0e}".split('e')
        kappa_label = rf'10^{{{int(exponent)}}}'

    plot_label = rf'$\kappa = {kappa_label}$, {model_name}'
    color = param_set['color']
    linestyle = param_set.get('linestyle', '-')
    marker = param_set.get('marker', '.')
    markersize = 4 if marker == 'o' else 6

    plt.plot(alpha, results_rms[label],
             label=plot_label,
             marker=marker,
             markersize=markersize,
             color=color,
             linestyle=linestyle)

plt.xscale('log')
plt.yscale('log')
plt.xlabel(r'$\alpha$')
plt.ylabel(r'Mean RMS error in $f_{oi}$')
# plt.legend(frameon=False, loc='lower left')
handles, labels = plt.gca().get_legend_handles_labels()
empty = Line2D([], [], color='none')
handles_padded = handles + [empty] * 2
labels_padded = labels + [''] * 2
plt.legend(handles_padded, labels_padded, frameon=False, loc='lower left', ncols=2, bbox_to_anchor=(0, 0.02))

plt.tight_layout()
plt.savefig('../pareto_front.pdf', bbox_inches='tight')
plt.show()
