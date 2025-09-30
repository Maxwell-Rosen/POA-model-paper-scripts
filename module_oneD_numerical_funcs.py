import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags
import jax
import jax.numpy as jnp
from typing import Optional, Tuple, Union
from dataclasses import dataclass
from jax import config

# Enable double precision (float64) for higher precision
config.update("jax_enable_x64", True)

@dataclass
class SimulationResult:
    """Container for simulation results."""
    f_final: np.ndarray
    f_history: Optional[np.ndarray]
    t_final: float
    t_history: Optional[np.ndarray]
    v: np.ndarray

class OneDDiffusionSolver:
    def __init__(self, D: float, nu_parallel: float, a: float, v_min: float, 
                 v_max: float, Nv: int, S: float):
        """
        Initialize the solver with physical and numerical parameters.
        
        Args:
            D: Diffusion coefficient
            nu_parallel: Parallel diffusion coefficient
            a: Threshold velocity
            v_min: Minimum velocity
            v_max: Maximum velocity
            Nv: Number of velocity grid points
            S: Source term
        """
        self.D = D
        self.nu_parallel = nu_parallel
        self.a = a
        self.v_min = v_min
        self.v_max = v_max
        self.Nv = Nv
        self.S = S
        
        # Initialize grid and derived quantities
        self._setup_grid()
        self._setup_matrices()
        self._setup_heaviside_functions()
        
    def _setup_grid(self) -> None:
        """Set up the velocity grid."""
        self.v = np.linspace(self.v_min, self.v_max, self.Nv)
        self.dv = self.v[1] - self.v[0]
        self.delta_v = (self.v_max - self.v_min) / (self.Nv - 1)
        
    def _setup_matrices(self) -> None:
        """Set up finite difference matrices for spatial derivatives."""
        # FEM matrices (central differences for second derivative with mixed BCs)
        diagonals = [np.ones(self.Nv-1), -2*np.ones(self.Nv), np.ones(self.Nv-1)]
        L = diags(diagonals, offsets=[-1, 0, 1]).toarray() / self.dv**2

        # Apply Neumann BC at left (v_min): zero flux -> df/dv = 0
        L[0, 0] = -2 / self.dv**2
        L[0, 1] = 2 / self.dv**2

        # Apply Dirichlet BC at right (v_max): f = 0
        L[-1, :] = 0
        L[-1, -1] = 1

        # Convert to JAX arrays
        self.L_jax = jnp.array(L)
        
    def _setup_heaviside_functions(self) -> None:
        """Set up Heaviside step functions."""
        H = np.heaviside(self.v - self.a, 1.0)
        H_inv = np.heaviside(self.a - self.v, 1.0)
        
        self.H_jax = jnp.array(H)
        self.H_inv_jax = jnp.array(H_inv)
        
    def _cfl_FDP(self) -> float:
        return  1 / (2*self.D/(self.delta_v**2) + self.nu_parallel) * 1.5

    def _cfl_OAP(self, alpha: float) -> float:
        return 1 / (2*self.D/(self.delta_v**2) + self.nu_parallel * alpha) * 1.5

    def _rhs_FDP(self, f: jnp.ndarray) -> jnp.ndarray:
        diffusion_term = self.D * (self.L_jax @ f)
        rhs_vec = (self.H_inv_jax * (diffusion_term + self.S) + 
                   self.H_jax * (diffusion_term - self.nu_parallel * f))
        return rhs_vec
        
    def _rhs_OAP(self, f: jnp.ndarray) -> jnp.ndarray:
        rhs_vec = self.H_inv_jax * (self.D * (self.L_jax @ f) + self.S)
        return rhs_vec
        
    def rk4_step_jax(self, func, f: jnp.ndarray, t: float, dt: float) -> Tuple[jnp.ndarray, float]:
        k1 = func(f)
        k2 = func(f + 0.5 * dt * k1)
        k3 = func(f + 0.5 * dt * k2)
        k4 = func(f + dt * k3)
        f_new = f + dt / 6.0 * (k1 + 2*k2 + 2*k3 + k4)
        t_new = t + dt
        return f_new, t_new
        
    def evaluate_analytical_model(self, v: Optional[np.ndarray] = None) -> np.ndarray:
        if v is None:
            v = self.v
        else:
            v = np.asarray(v)
            
        out = np.zeros_like(v, dtype=float)
        mask = v < self.a
        sqrt_D_nu = np.sqrt(self.D / self.nu_parallel)
        exp_term = np.exp(-np.sqrt(self.nu_parallel / self.D) * (v - self.a))
        out[mask] = (- v[mask] * v[mask] * self.S / (2 * self.D) + 
                     self.a * self.a * self.S / (2 * self.D) + 
                     self.a * self.S / self.D * sqrt_D_nu)
        out[~mask] = self.a * self.S / self.D * sqrt_D_nu * exp_term[~mask]
        return out
        
    def solve_exact(self, T: float, Nt: int = 0, out_history: bool = False) -> SimulationResult:
        dt = self._cfl_FDP()
        
        if Nt == 0:
            Nt = int(T / dt)
            
        def _scan_fn(state, step_idx):
            f = state[1:]
            t = state[0]
            f_new, t_new = self.rk4_step_jax(self._rhs_FDP, f, t, dt)
            state_new = jnp.concatenate([jnp.array([t_new]), f_new])
            return state_new, state_new

        # Time evolution using JAX scan
        state_initial = jnp.zeros(self.Nv + 1)
        if out_history:
            state_final, state_history = jax.lax.scan(_scan_fn, state_initial, jnp.arange(Nt))
            f_history = state_history[:, 1:]
            t_history = state_history[:, 0]
        else:
            state_final, _ = jax.lax.scan(_scan_fn, state_initial, jnp.arange(Nt))
            f_history = None
            t_history = None

        f_final = np.array(state_final[1:])
        t_final = np.array(state_final[0])
        
        return SimulationResult(f_final, f_history, t_final, t_history, self.v)
        
    def solve_modulated(self, T: float, alpha: float, N_regular_per_accelerated: int, N_accelerated: int,
                       Nt: int = 0, out_history: bool = False) -> SimulationResult:
        if Nt == 0:
            Nt = int(T / self._cfl_FDP())

        def _scan_fn(state, step_idx):
            f = state[1:]
            t = state[0]
            # Determine which phase we're in: cycle through N_accelerated OAP steps then N_regular FDP steps
            cycle_length = N_regular_per_accelerated + N_accelerated
            pos_in_cycle = step_idx % cycle_length
            cond = pos_in_cycle < N_accelerated  # True for OAP steps, False for FDP steps
            f_new, t_new = jax.lax.cond(
                cond, 
                lambda f: self.rk4_step_jax(self._rhs_OAP, f, t, self._cfl_OAP(alpha)),
                lambda f: self.rk4_step_jax(self._rhs_FDP, f, t, self._cfl_FDP()),
                f
            )
            state_new = jnp.concatenate([jnp.array([t_new]), f_new])
            return state_new, state_new

        # Time evolution using JAX scan
        state_initial = jnp.zeros(self.Nv + 1)
        if out_history:
            state_final, state_history = jax.lax.scan(_scan_fn, state_initial, jnp.arange(Nt))
            f_history = state_history[:, 1:]
            t_history = state_history[:, 0]
        else:
            state_final, _ = jax.lax.scan(_scan_fn, state_initial, jnp.arange(Nt))
            f_history = None
            t_history = None

        f_final = np.array(state_final[1:])
        t_final = np.array(state_final[0])
        
        return SimulationResult(f_final, f_history, t_final, t_history, self.v)


# Backward compatibility functions
def model(v, a, S, D, nu_par):
    """Backward compatibility wrapper for the analytical model."""
    solver = OneDDiffusionSolver(D, nu_par, a, 0, 1, 2, S)  # Minimal solver for evaluation
    return solver.evaluate_analytical_model(v)

def oneD_diffusion_modulated_advance(D, nu_parallel, a, v_min, v_max, Nv, T, S, alpha, N_regular_per_accelerated, N_accelerated, Nt=0, out_history=False):
    """Backward compatibility wrapper for modulated advance."""
    solver = OneDDiffusionSolver(D, nu_parallel, a, v_min, v_max, Nv, S)
    result = solver.solve_modulated(T, alpha, N_regular_per_accelerated, N_accelerated, Nt, out_history)
    return result.f_final, result.f_history, result.t_final, result.t_history, result.v

def oneD_diffusion_exact_advance(D, nu_parallel, a, v_min, v_max, Nv, T, S, Nt=0, out_history=False):
    """Backward compatibility wrapper for exact advance."""
    solver = OneDDiffusionSolver(D, nu_parallel, a, v_min, v_max, Nv, S)
    result = solver.solve_exact(T, Nt, out_history)
    return result.f_final, result.f_history, result.t_final, result.t_history, result.v