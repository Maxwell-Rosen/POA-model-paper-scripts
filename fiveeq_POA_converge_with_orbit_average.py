import module_fiveeq_exact as feq_e
import module_fiveeq_POA_orbit_avg_f as feq_m
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from multiprocessing import Pool, cpu_count
import time

matplotlib.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.size": 12,
        "axes.titlesize": 18,
        "axes.labelsize": 18,
        "legend.fontsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    }
)

# Define the parameters
S = 1.0  # source
nu_c = 1.0  # collisional frequency
nu_par = 1e5  # parallel transit frequency
alpha = nu_c / nu_par / np.sqrt(3) * 10
dt_safety = 2.3  # How many steps per cycle
t_end = 100  # end time in seconds

oa_f_lambda = 1.0  # Orbit averaging lambda parameter for implicit step
kappa = 1.0  # Fixed source nonuniformity parameter. Fully non-uniform source
nu_low_pass = nu_par * np.sqrt(3)  # Low-pass filter frequency

tau_FDP_nup_array = np.round(np.linspace(0.1, 30, 100), 1) * np.sqrt(
    3
)  # Number of exact steps per trapped step
tau_OAP_nuc_array = np.round(
    np.linspace(0.1, 10, 100), 1
)  # Number of OAP steps per trapped step

hardreset = True

# Calculate the number of steps to get within 1% of the analytical solution for f_{t2}
model_exact = feq_e.feq_e(
    source_rate=S,
    collision_frequency=nu_c,
    bounce_frequency=nu_par,
    dt_safety=dt_safety,
    end_time=t_end,
    end_after_converged=True,
)
t_vals_e, y_vals_e = model_exact.advance()
N_steps_exact = len(t_vals_e)
print(f"Exact solution took {N_steps_exact} steps to converge.")

if (
    not hardreset
    and np.load("data/optimize_FDP_OAP_Nsteps_with_orbit_avg.npy").shape
    == (len(tau_FDP_nup_array), len(tau_OAP_nuc_array))
    and np.all(np.load("data/optimize_FDP_OAP_Nsteps_with_orbit_avg.npy") >= 0)
):
    # If the results file already exists and is valid, load it
    results = np.load("data/optimize_FDP_OAP_Nsteps_with_orbit_avg.npy")
else:
    # Explore the grid of points for the number of steps in each phase and measure the number of steps
    # needed to reach convergence
    results = np.zeros((len(tau_FDP_nup_array), len(tau_OAP_nuc_array)))
    for iF in range(len(tau_FDP_nup_array)):
        tau_FDP_nup = tau_FDP_nup_array[iF]
        print(f"Testing tau_FDP nu_parallel = {tau_FDP_nup}")
        for iO in range(len(tau_OAP_nuc_array)):
            tau_OAP_nuc = tau_OAP_nuc_array[iO]
            model = feq_m.feq_m(
                source_rate=S,
                collision_frequency=nu_c,
                bounce_frequency=nu_par,
                dt_safety=dt_safety,
                tau_FDP_nupar=tau_FDP_nup,
                tau_OAP_nuC=tau_OAP_nuc,
                end_time=t_end,
                modulated_step_size=alpha,
                end_after_converged=True,
                source_nonuniformity=kappa,
                nu_low_pass=nu_low_pass,
                oa_f_lambda=oa_f_lambda,
                only_big_steps=True,
                use_jax=True,
            )
            t_vals_m, y_vals_m = model.advance()
            N_steps_modulated = len(t_vals_m)
            if model.correctly_converged == 1:
                results[iF, iO] = N_steps_modulated
            else:
                results[iF, iO] = None
            print(f"Testing tau_OAP nu_C = {tau_OAP_nuc}, steps = {results[iF, iO]}")

    # Save the results to a file
    np.save("data/optimize_FDP_OAP_Nsteps_with_orbit_avg.npy", results)

print("Minimum number of steps overall is ", np.nanmin(results))

tau_FDP_nup_array /= np.sqrt(3)

plt.figure(figsize=(10, 6))

im = plt.imshow(
    results,
    aspect="auto",
    origin="lower",
    extent=(
        tau_OAP_nuc_array[0],
        tau_OAP_nuc_array[-1],
        tau_FDP_nup_array[0],
        tau_FDP_nup_array[-1],
    ),
    cmap="inferno",
    interpolation="nearest",
    norm=matplotlib.colors.LogNorm(),
)
cbar = plt.colorbar(im, label="Number of steps")
cbar.ax.yaxis.set_major_formatter(
    matplotlib.ticker.FuncFormatter(lambda x, p: f"{x:.0f}")
)
cbar.ax.yaxis.set_minor_formatter(
    matplotlib.ticker.FuncFormatter(lambda x, p: f"{x:.0f}")
)
plt.grid(False)
plt.xlabel(r"$\tau_{OAP} \nu_c$")
plt.ylabel(r"$\tau_{FDP} \sqrt{3} \nu_\parallel $")
plt.title("Number of steps to reach convergence for the POA scheme")

# Put stars over all cells where the number of steps is minimum
min_steps = np.min(results)
for iF in range(len(tau_FDP_nup_array)):
    for iO in range(len(tau_OAP_nuc_array)):
        if results[iF, iO] == min_steps:
            plt.text(
                tau_OAP_nuc_array[iO],
                tau_FDP_nup_array[iF],
                "*",
                color="white",
                ha="center",
                va="center",
                fontsize=12,
            )

# Log colorbar
plt.tight_layout()
plt.savefig("../optimize_FDP_OAP_Nsteps_with_orbit_avg.pdf", bbox_inches="tight")
plt.show()


results = N_steps_exact / results
plt.figure(figsize=(10, 6))
im = plt.imshow(
    results,
    aspect="auto",
    origin="lower",
    extent=(
        tau_OAP_nuc_array[0],
        tau_OAP_nuc_array[-1],
        tau_FDP_nup_array[0],
        tau_FDP_nup_array[-1],
    ),
    cmap="inferno",
    interpolation="nearest",
    norm=matplotlib.colors.LogNorm(),
)
plt.colorbar(im, label="Speedup")
plt.grid(False)
plt.xlabel(r"$\tau_{OAP} \nu_c$")
plt.ylabel(r"$\tau_{FDP} \sqrt{3} \nu_\parallel$")
plt.title("Speedup for the POA scheme")
# Log colorbar
plt.tight_layout()
plt.savefig("../optimize_FDP_OAP_speedup_with_orbit_avg.pdf", bbox_inches="tight")
plt.close()

print("Maximum speedup is ", np.nanmax(results))

# N_step_FDP = 7 # Number of exact steps per trapped step
# N_step_OAP = 3 # Number of OAP steps per trapped step
# model = feq_m.feq_m(
#   source_rate=S,
#   collision_frequency=nu_c,
#   bounce_frequency=nu_par,
#   dt_safety=dt_safety,
#   N_step_FDP=N_step_FDP,
#   N_step_OAP=N_step_OAP,
#   num_cycles=num_cycles,
#   modulated_step_size=alpha,
#   end_after_converged=True
# )
# t_vals_m, y_vals_m = model.advance()
