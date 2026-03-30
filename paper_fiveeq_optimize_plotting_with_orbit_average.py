import module_fiveeq_exact as feq_e
import module_fiveeq_POA_orbit_avg_f as feq_m
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from matplotlib.patches import Rectangle
import matplotlib.patches as patches

matplotlib.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.size": 12,
        "axes.titlesize": 18,
        "axes.labelsize": 18,
        "legend.fontsize": 11,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "text.latex.preamble": r"\usepackage{xcolor}",
    }
)

# Define the parameters
S = 1.0  # source
nu_c = 1.0  # collisional frequency
nu_par = 1e5  # parallel transit frequency
alpha = nu_c / nu_par / np.sqrt(3) * 10
dt_safety = 2.3  # How many steps per cycle
end_time = 100  # end time in seconds

oa_f_lambda = 1.0  # Orbit averaging lambda parameter for implicit step
kappa = 1.0  # Fixed source nonuniformity parameter. Fully non-uniform source
nu_low_pass = nu_par * np.sqrt(3)  # Low-pass filter frequency

tau_OAP_nuC = 5.8  # Time constant for OAP phase
tau_FDP_nupar = 7.2 * np.sqrt(3)  # Time constant for FDP phase

# In latex, we will write
# Calculate the number of steps to get within 1% of the analytical solution for f_{t2}
model_exact = feq_e.feq_e(
    source_rate=S,
    collision_frequency=nu_c,
    bounce_frequency=nu_par,
    dt_safety=dt_safety,
    end_time=end_time,
    end_after_converged=True,
)
t_vals_e, y_vals_e = model_exact.advance()
N_steps_exact = len(t_vals_e)
print(f"Exact solution took {N_steps_exact} steps to converge.")


model = feq_m.feq_m(
    source_rate=S,
    collision_frequency=nu_c,
    bounce_frequency=nu_par,
    dt_safety=dt_safety,
    tau_OAP_nuC=tau_OAP_nuC,
    tau_FDP_nupar=tau_FDP_nupar,
    end_time=end_time,
    modulated_step_size=alpha,
    end_after_converged=True,
    oa_f_lambda=oa_f_lambda,
    source_nonuniformity=kappa,
    nu_low_pass=nu_low_pass,
)

print(f"Time steps Δt_OAP * nu_c = {model.cfl_OAP()}, Δt_FDP * nu_∥ * sqrt(3) = {model.cfl_FDP()*nu_par*np.sqrt(3)}")

t_vals_m, y_vals_m = model.advance()

results = np.load("data/optimize_FDP_OAP_Nsteps_with_orbit_avg.npy")
tau_FDP_nup_sqrtiii_array = np.round(
    np.linspace(0.1, 30 * np.sqrt(3), 100), 1
) * np.sqrt(
    3
)  # Number of exact steps per trapped step
tau_OAP_nuc_array = np.round(
    np.linspace(0.1, 10, 100), 1
)  # Number of OAP steps per trapped step

plt.figure(figsize=(10, 6))

# Left panel: optimization results
plt.subplot(1, 2, 1)
im = plt.imshow(
    results,
    aspect="auto",
    origin="lower",
    extent=(
        tau_OAP_nuc_array[0],
        tau_OAP_nuc_array[-1],
        tau_FDP_nup_sqrtiii_array[0],
        tau_FDP_nup_sqrtiii_array[-1],
    ),
    cmap="inferno",
    interpolation="nearest",
    norm=matplotlib.colors.LogNorm(),
)
cbar = plt.colorbar(im, label="Number of steps")
cbar.ax.yaxis.set_major_formatter(
    matplotlib.ticker.FuncFormatter(lambda x, p: f"{x:.0f}")
)
# cbar.ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda x, p: f'{x:.0f}'))
plt.grid(False)
plt.xlabel(r"$\tau_{OAP} \nu_c$")
plt.ylabel(r"$\tau_{FDP} \sqrt{3} \nu_\parallel$")
plt.title(r"Number of steps to reach 1\% convergence")

# Put stars over all cells where the number of steps is minimum
# Create a yellow border around the region of minimum steps
min_steps = np.nanmin(results)
print("Minimum number of steps overall is ", min_steps)

# Find all cells with minimum steps
min_mask = results == min_steps

# Get the step sizes for the grid
d_tau_OAP = tau_OAP_nuc_array[1] - tau_OAP_nuc_array[0]
d_tau_FDP = tau_FDP_nup_sqrtiii_array[1] - tau_FDP_nup_sqrtiii_array[0]

# Find contiguous regions and draw borders
for iF in range(len(tau_FDP_nup_sqrtiii_array)):
    for iO in range(len(tau_OAP_nuc_array)):
        if min_mask[iF, iO]:
            # Check if we need to draw borders on each side
            # Left border
            if iO == 0 or not min_mask[iF, iO - 1]:
                plt.axvline(
                    tau_OAP_nuc_array[iO] - d_tau_OAP / 2,
                    ymin=(
                        tau_FDP_nup_sqrtiii_array[iF]
                        - d_tau_FDP / 2
                        - tau_FDP_nup_sqrtiii_array[0]
                    )
                    / (tau_FDP_nup_sqrtiii_array[-1] - tau_FDP_nup_sqrtiii_array[0]),
                    ymax=(
                        tau_FDP_nup_sqrtiii_array[iF]
                        + d_tau_FDP / 2
                        - tau_FDP_nup_sqrtiii_array[0]
                    )
                    / (tau_FDP_nup_sqrtiii_array[-1] - tau_FDP_nup_sqrtiii_array[0]),
                    color="yellow",
                    linewidth=1,
                )
            # Right border
            if iO == len(tau_OAP_nuc_array) - 1 or not min_mask[iF, iO + 1]:
                plt.axvline(
                    tau_OAP_nuc_array[iO] + d_tau_OAP / 2,
                    ymin=(
                        tau_FDP_nup_sqrtiii_array[iF]
                        - d_tau_FDP / 2
                        - tau_FDP_nup_sqrtiii_array[0]
                    )
                    / (tau_FDP_nup_sqrtiii_array[-1] - tau_FDP_nup_sqrtiii_array[0]),
                    ymax=(
                        tau_FDP_nup_sqrtiii_array[iF]
                        + d_tau_FDP / 2
                        - tau_FDP_nup_sqrtiii_array[0]
                    )
                    / (tau_FDP_nup_sqrtiii_array[-1] - tau_FDP_nup_sqrtiii_array[0]),
                    color="yellow",
                    linewidth=1,
                )
            # Bottom border
            if iF == 0 or not min_mask[iF - 1, iO]:
                plt.axhline(
                    tau_FDP_nup_sqrtiii_array[iF] - d_tau_FDP / 2,
                    xmin=(tau_OAP_nuc_array[iO] - d_tau_OAP / 2 - tau_OAP_nuc_array[0])
                    / (tau_OAP_nuc_array[-1] - tau_OAP_nuc_array[0]),
                    xmax=(tau_OAP_nuc_array[iO] + d_tau_OAP / 2 - tau_OAP_nuc_array[0])
                    / (tau_OAP_nuc_array[-1] - tau_OAP_nuc_array[0]),
                    color="yellow",
                    linewidth=1,
                )
            # Top border
            if iF == len(tau_FDP_nup_sqrtiii_array) - 1 or not min_mask[iF + 1, iO]:
                plt.axhline(
                    tau_FDP_nup_sqrtiii_array[iF] + d_tau_FDP / 2,
                    xmin=(tau_OAP_nuc_array[iO] - d_tau_OAP / 2 - tau_OAP_nuc_array[0])
                    / (tau_OAP_nuc_array[-1] - tau_OAP_nuc_array[0]),
                    xmax=(tau_OAP_nuc_array[iO] + d_tau_OAP / 2 - tau_OAP_nuc_array[0])
                    / (tau_OAP_nuc_array[-1] - tau_OAP_nuc_array[0]),
                    color="yellow",
                    linewidth=1,
                )


plt.ylim(tau_FDP_nup_sqrtiii_array[0], tau_FDP_nup_sqrtiii_array[-1])
plt.text(
    tau_OAP_nuC,
    tau_FDP_nupar * np.sqrt(3),
    "*",
    color="red",
    ha="center",
    va="center",
    fontsize=12,
)
plt.text(
    6,
    19*3,
    "Optimal convergence region",
    color="yellow",
    ha="left",
    va="center",
    fontsize=16,
    rotation=90,
)
# plt.text(
#     6.8,
#     20.5*3,
#     str(int(min_steps)) + " steps",
#     color="yellow",
#     ha="left",
#     va="center",
#     fontsize=16,
#     rotation=90,
# )
plt.text(
    5,
    4*3,
    r"Simulations do not converge" + "\n" + r"to 1\% accuracy",
    color="black",
    ha="center",
    va="center",
    fontsize=16,
    linespacing=1.5,
)
plt.text(
    8.5,
    27*3,
    r"\bf (a)",
    fontsize=16,
    color="white",
    verticalalignment="bottom",
    horizontalalignment="left",
)
plt.text(
    tau_OAP_nuC,
    tau_FDP_nupar * np.sqrt(3),
    "*",
    color="red",
    ha="center",
    va="center",
    fontsize=12,
)

# Right panel: create subplot for the two time series plots
# Top right: f_o1, f_o2, f_o3
plt.subplot(2, 2, 2)
plt.hlines(
    model.f_1infinity,
    xmin=0,
    xmax=len(t_vals_m),
    color="k",
    linestyle="--",
    label="$f_{o1}^{\\infty}$, $f_{o2}^{\\infty}$, $f_{o3}^{\\infty}$",
)
plt.hlines(model.f_2infinity, xmin=0, xmax=len(t_vals_m), color="k", linestyle="--")
plt.hlines(model.f_3infinity, xmin=0, xmax=len(t_vals_m), color="k", linestyle="--")

plt.plot(y_vals_m[:, 0], ".--", label="$f_{o1}$")
plt.plot(y_vals_m[:, 1], ".--", label="$f_{o2}$")
plt.plot(y_vals_m[:, 2], ".--", label="$f_{o3}$")

plt.vlines(
    28.2, ymin=-0.25, ymax=1.25, color="grey", linestyle="-.", label="FDP starts"
)
plt.ylim([-0.10, 1.25])
plt.legend(frameon=False)

plt.title(
    rf"( ), $\tau_{{OAP}} \nu_c = {tau_OAP_nuC:.1f}$ and $\tau_{{FDP}} \sqrt{3} \nu_\parallel = {tau_FDP_nupar*np.sqrt(3):.1f}$"
)

# Add red asterisk as separate text element
ax = plt.gca()
title_pos = ax.title.get_position()
plt.text(
    title_pos[0] - 0.474,
    title_pos[1] + 0.05,
    "*",
    color="red",
    fontsize=18,
    transform=ax.transAxes,
    ha="center",
    va="center",
)

# plt.ylabel('$f$')
plt.legend(frameon=False)
# plt.grid()

# Bottom right: f_{t1} and f_{t2}
plt.subplot(2, 2, 4)
plt.hlines(
    model.f_Linfinity,
    xmin=0,
    xmax=len(t_vals_m),
    color="k",
    linestyle="--",
    label="$f_{t1}^{\\infty} = f_{t2}^{\\infty}$",
)
plt.plot(y_vals_m[:, 3], ".--", label="$f_{t1}$", color="lightcoral")
plt.plot(y_vals_m[:, 4], ".--", label="$f_{t2}$", color="mediumpurple")
plt.vlines(28.2, ymin=-1, ymax=1, color="grey", linestyle="-.", label="FDP starts")
plt.ylim([-0.1e-5, 3.1e-5])
plt.xlabel(r"Step number")
# plt.ylabel('$f(t)$')
# plt.grid()
plt.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.8))

plt.tight_layout()
plt.savefig(
    "../optimize_FDP_OAP_Nsteps_with_optimal_example_with_orbit_average.pdf",
)
plt.show()
plt.close()
