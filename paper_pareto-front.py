import module_fiveeq_POA_orbit_avg_f as feq_m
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
dt_safety = 2.3 # How many steps per cycle
end_time = 100 # Number of cycles to run
oa_f_lambda = 0.01  # Orbit averaging lambda parameter for implicit step

tau_OAP_nuC_default = 5.5
tau_FDP_nupar_default = 8.1  # Time constant for FDP phase

# num_vals_behind = 100
num_alpha = 100
alpha = (np.logspace(-6, 0, num_alpha))  # alpha parameter

# Hard reset option - set to True to force recomputation regardless of existing files
HARD_RESET = False

# Define parameter sets to explore
parameter_sets = [
    # kappa = 1.0: darker localized, lighter orbit-averaged
    {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 1.0, 'oa_f_lambda': 1.0, 'color': '#5A006A', 'linestyle': '-', 'marker': 'o'},
    {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 1.0, 'oa_f_lambda': 0.01, 'color': '#B508B5', 'linestyle': '--', 'marker': 'x'},

    # kappa = 0.1: darker localized, lighter orbit-averaged
    {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 0.1, 'oa_f_lambda': 1.0, 'color': "#A90000", 'linestyle': '-', 'marker': 'o'},
    {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 0.1, 'oa_f_lambda': 0.01, 'color': "#DB5252", 'linestyle': '--', 'marker': 'x'},

    # kappa = 0.01: darker localized, lighter orbit-averaged
    {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 0.01, 'oa_f_lambda': 1.0, 'color': '#1F531B', 'linestyle': '-', 'marker': 'o'},
    {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 0.01, 'oa_f_lambda': 0.01, 'color': '#4CAF50', 'linestyle': '--', 'marker': 'x'},

    # kappa = 0.001: darker localized, lighter orbit-averaged
    {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 0.001, 'oa_f_lambda': 1.0, 'color': '#1F2A77', 'linestyle': '-', 'marker': 'o'},
    {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 0.001, 'oa_f_lambda': 0.01, 'color': '#4A91EF', 'linestyle': '--', 'marker': 'x'},

    # Reference / kappa = 0.0: keep distinct (black)
    {'tau_OAP_nuC': tau_OAP_nuC_default, 'tau_FDP_nupar': tau_FDP_nupar_default, 'kappa': 0.0, 'oa_f_lambda': 1.0, 'color': '#000000', 'linestyle': ':', 'marker': '^'},
]

# Initialize results dictionaries
results_rms = {}
results_std = {}

# Check if all result files exist and are valid (unless hard reset is enabled)
all_files_exist = True
if not HARD_RESET:
    for i, param_set in enumerate(parameter_sets):
        # Generate label from parameters including model type
        lambda_val = param_set['oa_f_lambda']
        label = f"OAP{param_set['tau_OAP_nuC']}_FDP{param_set['tau_FDP_nupar']}_kappa{param_set['kappa']}_lambda{lambda_val}"
        filename_rms = f"data/pareto_front_rms_{label}.npy"
        filename_std = f"data/pareto_front_std_{label}.npy"
        try:
            data_rms = np.load(filename_rms)
            data_std = np.load(filename_std)
            if (data_rms.shape != (num_alpha,) or not np.all(data_rms >= 0) or
                data_std.shape != (num_alpha,) or not np.all(data_std >= 0)):
                all_files_exist = False
                break
            results_rms[label] = data_rms
            results_std[label] = data_std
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
        model_type = "oavg" if lambda_val == 0.01 else "loc"
        label = f"OAP{param_set['tau_OAP_nuC']}_FDP{param_set['tau_FDP_nupar']}_kappa{param_set['kappa']}_lambda{lambda_val}"
        model_name = "orbit-averaged" if lambda_val == 0.01 else "localized"
        print(f"Computing {model_name}: tau_OAP_nuC = {param_set['tau_OAP_nuC']}, tau_FDP_nupar = {param_set['tau_FDP_nupar']}, kappa = {param_set['kappa']}, lambda = {lambda_val}...")
        std_err_f_current = np.zeros(len(alpha))
        std_dev_f_current = np.zeros(len(alpha))

        for ia in range(len(alpha)):
            alpha_c = alpha[ia]

            # Use unified model creation with oa_f_lambda from parameter set
            model = feq_m.feq_m(
                source_rate=S,
                collision_frequency=nu_c,
                bounce_frequency=nu_par,
                rk4_steps_per_cycle=dt_safety,
                tau_FDP_nupar=param_set['tau_FDP_nupar'],
                tau_OAP_nuC=param_set['tau_OAP_nuC'],
                end_time=end_time,
                modulated_step_size=alpha_c,
                source_nonuniformity=param_set['kappa'],
                oa_f_lambda=param_set['oa_f_lambda'],
            )
            t_vals_m, y_vals_m = model.advance()

            len_yvals_m = len(y_vals_m[:, 0])  # Get the length of the y-values for the current model
            num_vals_behind = len_yvals_m // 3
            
            # Compute errors from analytic steady-state values
            ft1_error = y_vals_m[-num_vals_behind:, 0] - model.f_1infinity
            ft2_error = y_vals_m[-num_vals_behind:, 1] - model.f_2infinity
            ft3_error = y_vals_m[-num_vals_behind:, 2] - model.f_3infinity
            
            # Compute standard error (RMS error) from analytic values
            # Stack all errors and compute RMS across all points and components
            all_errors = np.concatenate([ft1_error, ft2_error, ft3_error])
            rms_error = np.sqrt(np.mean(all_errors**2))
            std_err_f_current[ia] = rms_error

            ft1 = y_vals_m[-num_vals_behind:, 0]
            std_ft1 = np.std(ft1)
            ft2 = y_vals_m[-num_vals_behind:, 1]
            std_ft2 = np.std(ft2)
            ft3 = y_vals_m[-num_vals_behind:, 2]
            std_ft3 = np.std(ft3)
            std_dev = np.mean([std_ft1, std_ft2, std_ft3])
            std_dev_f_current[ia] = std_dev




            print(len(t_vals_m), "steps for alpha =", alpha_c, "with RMS error =", rms_error)

            # plt.figure(figsize=(10, 6))
            # plt.plot(t_vals_m[-num_vals_behind:], y_vals_m[-num_vals_behind:, 0], 'b.', label='Modulated $f_{o1}$')
            # plt.plot(t_vals_m[-num_vals_behind:], y_vals_m[-num_vals_behind:, 1], 'g.', label='Modulated $f_{o2}$')
            # plt.plot(t_vals_m[-num_vals_behind:], y_vals_m[-num_vals_behind:, 2], 'c.', label='Modulated $f_{o3}$')
            # plt.hlines(model.f_1infinity, xmin=t_vals_m[-num_vals_behind], xmax=model.tf, color='b', linestyle='--', label='$f_{o1}^{\\infty}$')
            # plt.hlines(model.f_2infinity, xmin=t_vals_m[-num_vals_behind], xmax=model.tf, color='g', linestyle='--', label='$f_{o2}^{\\infty}$')
            # plt.hlines(model.f_3infinity, xmin=t_vals_m[-num_vals_behind], xmax=model.tf, color='c', linestyle='--', label='$f_{o3}^{\\infty}$')
            # plt.xlabel('Time')
            # plt.title(f'standard error = {rms_error:.3e} of ({label})')
            # plt.ylabel('$f$')
            # # plt.title(f'Comparison of Modulated and Analytic Solutions ({model_name})')
            # plt.legend()
            # plt.grid()
            # plt.show()

        # Store results
        results_rms[label] = std_err_f_current
        results_std[label] = std_dev_f_current
        
        # Save individual result files
        np.save(f"data/pareto_front_rms_{label}.npy", std_err_f_current)
        np.save(f"data/pareto_front_std_{label}.npy", std_dev_f_current)
    
    print("All computations completed!")
else:
    print("Loading existing results...")

# Plotting section - automatically generate plots from parameter sets
plt.figure(figsize=(12, 6))

plt.subplot(1,2,1)

for param_set in parameter_sets:
    # Generate label from parameters including model type
    lambda_val = param_set['oa_f_lambda']
    label = f"OAP{param_set['tau_OAP_nuC']}_FDP{param_set['tau_FDP_nupar']}_kappa{param_set['kappa']}_lambda{lambda_val}"
    
    # Generate automatic plot label based on parameters
    tau_oap_ratio = param_set['tau_OAP_nuC']  # Convert to ratio with tau_c
    kappa = param_set['kappa']
    model_name = rf"$\lambda={lambda_val}$"
    
    plot_label = rf'$\kappa = {kappa:.3f}$, {model_name}'
    
    # Get plotting parameters
    color = param_set['color']
    linestyle = param_set.get('linestyle', '-')  # Default to solid line
    marker = param_set.get('marker', '.')  # Default to dot marker
    markersize = 4 if marker == 'o' else 6  # Smaller circles, normal size for other markers
    
    # Plot the data
    plt.plot(alpha, results_rms[label], 
             label=plot_label, 
             marker=marker, 
             markersize=markersize,
             color=color, 
             linestyle=linestyle)

plt.xscale('log')
plt.yscale('log')
# plt.ylim(1e-10, 1)
plt.xlabel(r'$\alpha$')
plt.ylabel(r'Mean RMS error in $f_{o1}, f_{o2}, f_{o3}$')
# plt.title(r'RMS error from analytic solution vs $\alpha$')
# plt.legend(frameon=False)
plt.text(.5, 0.1, r'\bf (a)', fontsize=16, verticalalignment='bottom', horizontalalignment='left')
# plt.grid()

plt.subplot(1,2,2)

for param_set in parameter_sets:
    # Generate label from parameters including model type
    lambda_val = param_set['oa_f_lambda']
    label = f"OAP{param_set['tau_OAP_nuC']}_FDP{param_set['tau_FDP_nupar']}_kappa{param_set['kappa']}_lambda{lambda_val}"
    
    # Generate automatic plot label based on parameters
    tau_oap_ratio = param_set['tau_OAP_nuC']  # Convert to ratio with tau_c
    kappa = param_set['kappa']
    model_name = "OAVG" if lambda_val == 0.01 else "LOC"
    
    plot_label = rf'$\kappa = {kappa:.3f}$ ({model_name})'
    
    # Get plotting parameters
    color = param_set['color']
    linestyle = param_set.get('linestyle', '-')  # Default to solid line
    marker = param_set.get('marker', '.')  # Default to dot marker
    markersize = 4 if marker == 'o' else 6  # Smaller circles, normal size for other markers
    
    # Plot the data
    plt.plot(alpha, results_std[label], 
             label=plot_label, 
             marker=marker, 
             markersize=markersize,
             color=color, 
             linestyle=linestyle)

plt.xscale('log')
plt.yscale('log')
# plt.ylim(1e-10, 1)
plt.xlabel(r'$\alpha$')
plt.ylabel(r'Average $\sigma$ of $f_{o1}, f_{o2}, f_{o3}$')
# plt.title(r'RMS error from analytic solution vs $\alpha$')
plt.legend(frameon=False, loc='lower left', bbox_to_anchor=(1e-6, 9e-2))
# plt.grid()
plt.text(.5, 0.1, r'\bf (b)', fontsize=16, verticalalignment='bottom', horizontalalignment='left')

plt.tight_layout()
plt.savefig('../pareto_front.pdf', bbox_inches='tight')
plt.show()
