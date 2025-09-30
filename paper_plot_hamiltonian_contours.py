import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams.update({
    'text.usetex': True,
    'font.family': 'serif',
    'font.size': 18,
    'axes.titlesize': 18,
    'axes.labelsize': 18,
    'legend.fontsize': 12,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
})

def B_mag(x):
  a = 1
  b = 3
  return np.exp(-b*(x-a)**2) + np.exp(-b*(x+a)**2)

mu = 1
m = 1

x_domain = 2.0
x_trapped = 1.0

# High-res grid for contours
num_points_contour = 100
vpar_contour = np.linspace(-2, 2, num_points_contour)
x_contour = np.linspace(-x_domain, x_domain, num_points_contour)
Xc, Vc = np.meshgrid(x_contour, vpar_contour)
H_grid = 1/2 * m * Vc**2 + mu * B_mag(Xc)

# Low-res grid for quiver
num_points_quiver = 17
vpar_quiver = np.linspace(-2, 2, num_points_quiver)
x_quiver = np.linspace(-x_domain, x_domain, num_points_quiver)
Xq, Vq = np.meshgrid(x_quiver, vpar_quiver)

# Hamiltonian derivatives for quiver
Hq = 1/2 * m * Vq**2 + mu * B_mag(Xq)
dH_dvpar = m * Vq
dz = 1e-5
dH_dz = mu * (B_mag(Xq + dz) - B_mag(Xq - dz)) / (2 * dz)

# Hamiltonian flow equations: dx/dt = ∂H/∂v, dv/dt = -∂H/∂x
dx_dt = dH_dvpar  # ∂H/∂v_par
dv_dt = -dH_dz    # -∂H/∂x

dx = dx_dt # 10/4 is due to the aspect ratio of the plot to make the arrows parallel to the contours
dy = dv_dt

# Normalize the vectors for better visualization
norm = np.sqrt(dx**2 + dy**2)
dx_norm = np.where(norm == 0, 0, dx / norm)
dy_norm = np.where(norm < 1e-2, 0, dy / norm)


plt.figure(figsize=(8, 6))
# Use normalized vectors with a smaller scale
plt.quiver(Xq, Vq, dx_norm, dy_norm, color='gray', scale=60, headwidth=2, headlength=3, headaxislength=2.5, minshaft=1, minlength=0.1)
contour_plot = plt.contour(Xc, Vc, H_grid, levels=np.linspace(0.5, 1.5, 20), cmap='viridis', linewidths=0.5)
plt.xlabel(r'$z$')
plt.ylabel(r'$v_{\parallel}$')
plt.title(r'Contours of $H = \frac{1}{2} m v_{\parallel}^2 + \mu B(z)$ with Hamiltonian Flow')
plt.xlim(-x_domain, x_domain)
plt.ylim(-2, 2)
plt.axhline(0, color='black', lw=0.5, ls='--')
plt.axvline(0, color='black', lw=0.5, ls='--')
# Make the plot square
plt.gca().set_aspect('equal', adjustable='box')
# Add some specific contour lines to verify flow direction
# plt.contour(Xc, Vc, H_grid, levels=[1.0, 1.2], colors=['red', 'blue'], linewidths=2.0)

plt.grid()
plt.tight_layout()
plt.savefig('../hamiltonian_contours.pdf')
plt.show()