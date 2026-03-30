import numpy as np
import matplotlib.pyplot as plt
import matplotlib

def model(v, a, S, D, nu_par):
  v = np.asarray(v)
  out = np.zeros_like(v, dtype=float)
  mask = v < a
  sqrt_D_nu = np.sqrt(D / nu_par)
  exp_term = np.exp(-np.sqrt(nu_par / D) * (v - a))
  out[mask] = - v[mask] * v[mask] * S / (2 * D) + a*a * S / (2 * D) + a * S / D * sqrt_D_nu
  out[~mask] = a * S / D * sqrt_D_nu * exp_term[~mask]
  return out
  
v = np.linspace(0, 1, 1000)
a = 0.9
S = 1.0
D = 1.0
nu_par = 10**5
f1 = model(v, a, S, D, nu_par)
f2 = model(v, a, S, D, nu_par / 100)
f3 = model(v, a, S, D, nu_par / 1000)

# Make a line at v=a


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

plt.figure(figsize=(6, 4))
plt.plot(v, f1, label=r'$\nu_\parallel = 10^5$', color='blue')
plt.plot(v, f2, label=r'$\nu_\parallel = 10^3$', color='orange')
plt.plot(v, f3, label=r'$\nu_\parallel = 10^2$', color='green')
plt.axvline(a, color='k', linestyle='--', label=r'$v = a$')
# plt.title(r'One-Dimensional Toy Diffusion Model')
plt.xlabel('$v$')
plt.ylim(0, 0.55)
plt.xlim(0, 1)
plt.ylabel('$f(v)$')
plt.legend(frameon=False)
plt.tight_layout()
# Square plot
plt.savefig("../oneD-toy-diffusion.pdf", format="pdf")
plt.show()
plt.close()