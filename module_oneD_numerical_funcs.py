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
                 v_max: float, dv_center: float, dv_loss: float, S: float):
        """
        Initialize the solver with physical and numerical parameters.
        
        Args:
            D: Diffusion coefficient
            nu_parallel: Parallel diffusion coefficient
            a: Threshold velocity
            v_min: Minimum velocity
            v_max: Maximum velocity
            dv_center: Cell spacing in orbit region (v < a)
            dv_loss: Cell spacing in loss region (v > a)
            S: Source term
        """
        self.D = D
        self.nu_parallel = nu_parallel
        self.a = a
        self.v_min = v_min
        self.v_max = v_max
        self.dv_center = dv_center
        self.dv_loss = dv_loss
        self.S = S
        
        # Initialize grid and derived quantities
        self._setup_grid()
        self._setup_matrices()
        self._setup_heaviside_functions()
        
    def _setup_grid(self) -> None:
        """Set up the non-uniform velocity grid with v=a between two nodes."""
        # Determine number of cells in each region
        Nv_center = int(np.ceil((self.a - self.v_min) / self.dv_center))
        Nv_loss = int(np.ceil((self.v_max - self.a) / self.dv_loss))
        
        # Create grid points
        v_center = np.linspace(self.v_min, self.a, Nv_center, endpoint=False)
        v_loss = np.linspace(self.a, self.v_max, Nv_loss + 1)
        cell_edge_v_grid = np.concatenate((v_center, v_loss))

        # Compute cell centers
        self.v = 0.5 * (cell_edge_v_grid[:-1] + cell_edge_v_grid[1:])
        self.Nv = len(self.v)
        
    def _setup_matrices(self) -> None:
        """Set up finite volume matrices for non-uniform grid."""
        # For non-uniform grid, the diffusion operator d/dv(D df/dv) uses:
        # Flux at interface i+1/2: F_{i+1/2} = -D * (f[i+1] - f[i]) / dv[i]
        # Divergence at cell i: (F_{i+1/2} - F_{i-1/2}) / dv_cell[i]
        # where dv_cell[i] is the cell size (could be average of adjacent dv)
        
        L = np.zeros((self.Nv, self.Nv))
        
        # Interior cells (i = 1 to Nv-2)
        for i in range(1, self.Nv-1):
            dv_left = self.v[i] - self.v[i-1]      # Distance to left neighbor
            dv_right = self.v[i+1] - self.v[i]     # Distance to right neighbor
            dv_cell = 0.5 * (dv_left + dv_right)   # Cell size at i
            
            # Coefficients for f[i-1], f[i], f[i+1]
            L[i, i-1] = 1.0 / (dv_left * dv_cell)
            L[i, i] = -1.0 / (dv_left * dv_cell) - 1.0 / (dv_right * dv_cell)
            L[i, i+1] = 1.0 / (dv_right * dv_cell)
        
        # Left boundary (i=0): Neumann BC (zero flux at v_min)
        # For finite volume with cell centers, the boundary v_min is at the left face of cell 0
        # Zero flux BC: df/dv = 0 at v_min
        # Ghost cell approach: create imaginary cell at v[-1] such that f[-1] = f[0] (zero gradient)
        # The diffusion at cell 0 then includes only the right face flux
        dv_left = self.v[0] - self.v_min  # Distance from boundary to cell center
        dv_right = self.v[1] - self.v[0]  # Distance to right neighbor
        dv_cell = dv_left + 0.5 * dv_right  # Effective cell size (boundary to midpoint)
        
        # Only flux from right face (left face flux is zero by BC)
        L[0, 0] = -1.0 / (dv_right * dv_cell)
        L[0, 1] = 1.0 / (dv_right * dv_cell)
        
        # Right boundary (i=Nv-1): Dirichlet BC (f = 0 at v_max)
        # Set equation to: f[-1] = 0, which means df/dt = 0
        L[-1, :] = 0
        L[-1, -1] = 1.0  # Changed from 1.0 to avoid issues with RHS

        # Convert to JAX arrays
        self.L_jax = jnp.array(L)
        
    def _setup_heaviside_functions(self) -> None:
        """Set up Heaviside step functions."""
        H = np.heaviside(self.v - self.a, 0.0)
        H_inv = np.heaviside(self.a - self.v, 00)

        self.H_jax = jnp.array(H)
        self.H_inv_jax = jnp.array(H_inv)
        
    def _cfl_FDP(self) -> float:
        # CFL condition based on smallest cell spacing for stability
        min_dv = min(self.dv_center, self.dv_loss)
        return 1 / (2*self.D/(min_dv**2) + self.nu_parallel) * 1.5  # Reduced safety factor

    def _cfl_OAP(self, alpha: float) -> float:
        # CFL condition based on smallest cell spacing for stability
        min_dv = self.dv_center
        return 1 / (2*self.D/(min_dv**2) + self.nu_parallel * alpha) * 1.5  # Reduced safety factor

    def _rhs_FDP(self, f: jnp.ndarray) -> jnp.ndarray:
        diffusion_term = self.D * (self.L_jax @ f)
        rhs_vec = diffusion_term + self.H_inv_jax * self.S - \
            self.H_jax * self.nu_parallel * f
        return rhs_vec
        
    def _rhs_OAP(self, f: jnp.ndarray) -> jnp.ndarray:
        # Orbit-averaged: only evolve in orbit region (v < a)
        # In loss region (v > a), f should decay to zero quickly, so we freeze it
        diffusion_term = self.D * (self.L_jax @ f)
        rhs_vec = self.H_inv_jax * (diffusion_term + self.S)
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
        """
        Solve using exact FDP approach until time T is reached.
        
        Args:
            T: Total simulation time
            Nt: Ignored (kept for backward compatibility)
            out_history: Whether to store time history
            
        Returns:
            SimulationResult containing final state and optional history
        """
        dt = self._cfl_FDP()
        
        if out_history:
            # With history: use scan with estimated number of steps
            Nt_est = int(np.ceil(T / dt)) + 10
            
            def scan_fn(carry, _):
                f, t = carry
                # Stop if we've reached T
                dt_actual = jnp.minimum(dt, T - t)
                should_continue = t < T
                
                def step():
                    return self.rk4_step_jax(self._rhs_FDP, f, t, dt_actual)
                
                def no_step():
                    return f, t
                
                f_new, t_new = jax.lax.cond(should_continue, step, no_step)
                return (f_new, t_new), (f_new, t_new)
            
            # Initialize
            initial_carry = (jnp.zeros(self.Nv), 0.0)
            (f_final, t_final), history = jax.lax.scan(scan_fn, initial_carry, None, length=Nt_est)
            
            # Filter out steps after T was reached
            f_history, t_history = history
            mask = t_history <= T
            f_history = np.array(f_history[mask])
            t_history = np.array(t_history[mask])
            
        else:
            # Without history: use while_loop (more efficient)
            def cond_fn(carry):
                f, t = carry
                return t < T
            
            def body_fn(carry):
                f, t = carry
                dt_actual = jnp.minimum(dt, T - t)
                return self.rk4_step_jax(self._rhs_FDP, f, t, dt_actual)
            
            # Initialize and run
            initial_carry = (jnp.zeros(self.Nv), 0.0)
            f_final, t_final = jax.lax.while_loop(cond_fn, body_fn, initial_carry)
            
            f_history = None
            t_history = None
        
        f_final = np.array(f_final)
        t_final = float(t_final)
        
        return SimulationResult(f_final, f_history, t_final, t_history, self.v)
        
    def solve_modulated(self, T: float, alpha: float, T_accelerated: float, T_regular: float,
                       Nt: int = 0, out_history: bool = False) -> SimulationResult:
        """
        Solve using modulated approach with time-based phase specification.
        
        Args:
            T: Total simulation time
            alpha: Acceleration factor for OAP phase
            T_accelerated: Time duration of each OAP (accelerated) phase
            T_regular: Time duration of each FDP (regular) phase
            Nt: Ignored (kept for backward compatibility)
            out_history: Whether to store time history
            
        Returns:
            SimulationResult containing final state and optional history
        """
        # Cycle period
        T_cycle = T_accelerated + T_regular
        
        # Get CFL time steps
        dt_oap = self._cfl_OAP(alpha)
        dt_fdp = self._cfl_FDP()
        
        if out_history:
            # With history: use scan with estimated number of steps
            # Calculate number of complete cycles and remaining time
            n_complete_cycles = int(T / T_cycle)
            t_remaining = T - n_complete_cycles * T_cycle
            
            # Steps per complete cycle (accounting for phase transitions)
            steps_per_oap = int(np.ceil(T_accelerated / dt_oap)) + 1  # +1 for phase boundary
            steps_per_fdp = int(np.ceil(T_regular / dt_fdp)) + 1      # +1 for phase boundary
            steps_per_cycle = steps_per_oap + steps_per_fdp
            
            # Steps in complete cycles
            steps_complete = n_complete_cycles * steps_per_cycle
            
            # Steps in remaining partial cycle
            if t_remaining <= T_accelerated:
                steps_remaining = int(np.ceil(t_remaining / dt_oap)) + 1
            else:
                steps_remaining = steps_per_oap + int(np.ceil((t_remaining - T_accelerated) / dt_fdp)) + 1
            
            # Total estimate with safety margin (20% extra for adaptive stepping)
            Nt_est = int((steps_complete + steps_remaining) * 1.2) + 10
            
            def scan_fn(carry, _):
                f, t = carry
                # Stop if we've reached T
                should_continue = t < T
                
                def step():
                    # Determine which phase we're in
                    t_in_cycle = t % T_cycle
                    in_oap_phase = t_in_cycle < T_accelerated
                    
                    # Calculate time step based on phase
                    remaining_in_phase = jnp.where(
                        in_oap_phase,
                        T_accelerated - t_in_cycle,
                        T_cycle - t_in_cycle
                    )
                    dt_phase = jnp.where(in_oap_phase, dt_oap, dt_fdp)
                    dt_actual = jnp.minimum(jnp.minimum(dt_phase, remaining_in_phase), T - t)
                    
                    # Choose which RHS to use
                    return jax.lax.cond(
                        in_oap_phase,
                        lambda: self.rk4_step_jax(self._rhs_OAP, f, t, dt_actual),
                        lambda: self.rk4_step_jax(self._rhs_FDP, f, t, dt_actual)
                    )
                
                def no_step():
                    return f, t
                
                f_new, t_new = jax.lax.cond(should_continue, step, no_step)
                return (f_new, t_new), (f_new, t_new)
            
            # Initialize
            initial_carry = (jnp.zeros(self.Nv), 0.0)
            (f_final, t_final), history = jax.lax.scan(scan_fn, initial_carry, None, length=Nt_est)
            
            # Filter out steps after T was reached
            f_history, t_history = history
            mask = t_history <= T
            f_history = np.array(f_history[mask])
            t_history = np.array(t_history[mask])
            
        else:
            # Without history: use while_loop (more efficient)
            def cond_fn(carry):
                f, t = carry
                return t < T
            
            def body_fn(carry):
                f, t = carry
                # Determine which phase we're in
                t_in_cycle = t % T_cycle
                in_oap_phase = t_in_cycle < T_accelerated
                
                # Calculate time step based on phase
                remaining_in_phase = jnp.where(
                    in_oap_phase,
                    T_accelerated - t_in_cycle,
                    T_cycle - t_in_cycle
                )
                dt_phase = jnp.where(in_oap_phase, dt_oap, dt_fdp)
                dt_actual = jnp.minimum(jnp.minimum(dt_phase, remaining_in_phase), T - t)
                
                # Choose which RHS to use
                return jax.lax.cond(
                    in_oap_phase,
                    lambda: self.rk4_step_jax(self._rhs_OAP, f, t, dt_actual),
                    lambda: self.rk4_step_jax(self._rhs_FDP, f, t, dt_actual)
                )
            
            # Initialize and run
            initial_carry = (jnp.zeros(self.Nv), 0.0)
            f_final, t_final = jax.lax.while_loop(cond_fn, body_fn, initial_carry)
            
            f_history = None
            t_history = None
        
        f_final = np.array(f_final)
        t_final = float(t_final)
        
        return SimulationResult(f_final, f_history, t_final, t_history, self.v)


# Backward compatibility functions
def model(v, a, S, D, nu_par):
    """Backward compatibility wrapper for the analytical model."""
    solver = OneDDiffusionSolver(D, nu_par, a, 0, 1, 0.01, 0.01, S)  # Minimal solver for evaluation
    return solver.evaluate_analytical_model(v)

def oneD_diffusion_modulated_advance(D, nu_parallel, a, v_min, v_max, Nv, T, S, alpha, 
                                    T_regular=None, T_accelerated=None,
                                    N_regular_per_accelerated=None, N_accelerated=None,
                                    Nt=0, out_history=False, dv_center=None, dv_loss=None):
    """
    Backward compatibility wrapper for modulated advance.
    
    Can be called with either:
    - Old interface: Nv specified, uniform grid, N_regular_per_accelerated and N_accelerated for step counts
    - New interface: dv_center and dv_loss specified, non-uniform grid, T_regular and T_accelerated for time durations
    
    Args:
        T_regular: Time duration of regular (FDP) phase per cycle
        T_accelerated: Time duration of accelerated (OAP) phase per cycle
        N_regular_per_accelerated: (Deprecated) Number of FDP steps per cycle
        N_accelerated: (Deprecated) Number of OAP steps per cycle
    """
    if dv_center is None or dv_loss is None:
        # Old interface: compute spacing from Nv
        dv_center = (v_max - v_min) / (Nv - 1)
        dv_loss = dv_center
    
    solver = OneDDiffusionSolver(D, nu_parallel, a, v_min, v_max, dv_center, dv_loss, S)
    
    # Handle both old (step-based) and new (time-based) interfaces
    if T_regular is not None and T_accelerated is not None:
        # New time-based interface
        result = solver.solve_modulated(T, alpha, T_accelerated, T_regular, Nt, out_history)
    elif N_regular_per_accelerated is not None and N_accelerated is not None:
        # Old step-based interface: convert to time-based
        dt_fdp = solver._cfl_FDP()
        dt_oap = solver._cfl_OAP(alpha)
        T_regular_converted = N_regular_per_accelerated * dt_fdp
        T_accelerated_converted = N_accelerated * dt_oap
        result = solver.solve_modulated(T, alpha, T_accelerated_converted, T_regular_converted, Nt, out_history)
    else:
        raise ValueError("Must specify either (T_regular, T_accelerated) or (N_regular_per_accelerated, N_accelerated)")
    
    return result.f_final, result.f_history, result.t_final, result.t_history, result.v

def oneD_diffusion_exact_advance(D, nu_parallel, a, v_min, v_max, Nv, T, S, Nt=0, out_history=False, dv_center=None, dv_loss=None):
    """
    Backward compatibility wrapper for exact advance.
    
    Can be called with either:
    - Old interface: Nv specified, uniform grid
    - New interface: dv_center and dv_loss specified, non-uniform grid
    """
    if dv_center is None or dv_loss is None:
        # Old interface: compute spacing from Nv
        dv_center = (v_max - v_min) / (Nv - 1)
        dv_loss = dv_center
    
    solver = OneDDiffusionSolver(D, nu_parallel, a, v_min, v_max, dv_center, dv_loss, S)
    result = solver.solve_exact(T, Nt, out_history)
    return result.f_final, result.f_history, result.t_final, result.t_history, result.v