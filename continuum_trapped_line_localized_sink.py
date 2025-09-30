import jax
import jax.numpy as jnp
from typing import Tuple, Optional
import matplotlib.pyplot as plt
import matplotlib


class ContinuumTrappedLineSolver:
    """
    Finite difference solver for the continuum trapped field line model.
    
    Solves the PDE:
    ∂f/∂t + ω ∂f/∂θ = S δ(θ) - ν_c G(θ - θ_sink) f
    
    where:
    - f(θ, t) is the distribution function
    - θ ∈ (-π, π) is the orbit-angle coordinate
    - ω is the constant angular frequency
    - S is the source amplitude
    - ν_c is the collision frequency
    - G(θ - θ_sink) is a Gaussian sink profile centered at θ_sink
    """
    
    def __init__(self, omega: float, source_amplitude: float, collision_frequency: float,
                 n_theta: int = 100, theta_range: Tuple[float, float] = (-jnp.pi, jnp.pi),
                 sink_position: float = jnp.pi, sink_width: float = None):
        self.omega = omega
        self.S = source_amplitude
        self.nu_c = collision_frequency
        self.n_theta = n_theta
        self.theta_min, self.theta_max = theta_range
        self.sink_position = sink_position
        
        # Create spatial grid
        self.theta = jnp.linspace(self.theta_min, self.theta_max, n_theta)
        self.dtheta = (self.theta_max - self.theta_min) / (n_theta - 1)

        self.sink_width = 2 * self.dtheta if sink_width is None else sink_width
        
        # Create source term (delta function approximated as narrow Gaussian)
        self.source_term = self._create_source_term()
        
        # Create localized sink term (Gaussian-shaped collision region)
        self.sink_term = self._create_sink_term()
        
        # Create JIT-compiled integration function
        self._setup_jit_functions()
        
    def _create_source_term(self, sigma: float = None) -> jnp.ndarray:
        if sigma is None:
            sigma = 2 * self.dtheta
            
        # Gaussian approximation to delta function centered at θ = 0
        gaussian = jnp.exp(-self.theta**2 / (2 * sigma**2))
        # Normalize so integral equals S
        normalization = self.S / (jnp.sqrt(2 * jnp.pi) * sigma)
        source = normalization * gaussian
        return source

    def _create_sink_term(self) -> jnp.ndarray:
        # Gaussian-shaped sink centered at sink_position
        # Handle periodic boundary conditions by considering wrapped distance
        theta_diff = self.theta - self.sink_position
        # Wrap to [-π, π] for proper distance calculation
        theta_diff = jnp.where(theta_diff > jnp.pi, theta_diff - 2*jnp.pi, theta_diff)
        theta_diff = jnp.where(theta_diff < -jnp.pi, theta_diff + 2*jnp.pi, theta_diff)
        
        # Gaussian profile for the sink
        sink_profile = jnp.exp(-theta_diff**2 / (2 * self.sink_width**2))
        normalization = 1 / (jnp.sqrt(2 * jnp.pi) * self.sink_width)
        sink_profile *= normalization
        return sink_profile

    def _setup_jit_functions(self):
        def rhs_func(t, f):
            # Advection term: -ω ∂f/∂θ
            f_extended = jnp.concatenate([f[-1:], f, f[:1]])
            df_dtheta = (f_extended[2:] - f_extended[:-2]) / (2 * self.dtheta)
            advection = -self.omega * df_dtheta
            
            # Source term: S δ(θ)
            source = self.source_term
            
            # Localized sink term: -ν_c * sink_profile(θ) * f
            localized_sink = - self.nu_c * self.sink_term * f
            
            return advection + source + localized_sink
        
        def rk4_step(f, t, dt):
            k1 = rhs_func(t, f)
            k2 = rhs_func(t + dt/2, f + dt/2 * k1)
            k3 = rhs_func(t + dt/2, f + dt/2 * k2)
            k4 = rhs_func(t + dt, f + dt * k3)
            return f + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
        
        # JIT compile the functions
        self._rk4_step_jit = jax.jit(rk4_step)
    
    def _spatial_derivative(self, f: jnp.ndarray) -> jnp.ndarray:
        # Use periodic boundary conditions for wrapped coordinates
        f_extended = jnp.concatenate([f[-1:], f, f[:1]])
        df_dtheta = (f_extended[2:] - f_extended[:-2]) / (2 * self.dtheta)
        return df_dtheta
    
    def _compute_cfl_dt(self, cfl_factor: float = 1.0) -> float:
        # CFL condition for advection: dt ≤ CFL * dx / |u|
        dt_advection = cfl_factor * self.dtheta / abs(self.omega)
        
        # Additional constraint from localized sink term (use maximum sink strength)
        max_sink_strength = self.nu_c * jnp.max(self.sink_term)
        dt_sink = cfl_factor / max_sink_strength if max_sink_strength > 0 else jnp.inf
        
        return min(dt_advection, dt_sink)
    
    def solve(self, t_final: float, initial_condition: Optional[jnp.ndarray] = None,
              dt: Optional[float] = None, save_interval: int = 1) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        # Set initial condition
        if initial_condition is None:
            f0 = jnp.zeros(self.n_theta)
        else:
            f0 = jnp.array(initial_condition)
            
        # Set the initial condition to the analytic solution
        f0 = self.analytic_solution(f0)
        print(f"Initial condition is f0 = {f0}")
        
        # Set time step
        if dt is None:
            dt = self._compute_cfl_dt()
            
        # Time integration parameters
        n_steps = int(t_final / dt)
        actual_t_final = n_steps * dt
        
        print(f"Solving with {n_steps} time steps, dt = {dt:.6f}")
        print(f"Actual final time: {actual_t_final:.6f}")
        
        # Storage for solution
        n_saves = n_steps // save_interval + 1
        t_saves = jnp.linspace(0, actual_t_final, n_saves)
        f_saves = jnp.zeros((n_saves, self.n_theta))
        
        # Store initial condition
        f_saves = f_saves.at[0].set(f0)
        
        # Time integration using a simpler approach
        def scan_step(f_current, i):
            t_current = i * dt
            # RK4 step
            f_next = self._rk4_step_jit(f_current, t_current, dt)
            return f_next, f_next
        
        # Run time integration
        _, f_history = jax.lax.scan(scan_step, f0, jnp.arange(n_steps))
        
        # Extract solutions at save intervals
        save_indices = jnp.arange(0, n_steps, save_interval)
        # Ensure we don't exceed the allocated storage
        max_saves = min(len(save_indices), n_saves - 1)
        f_saves = f_saves.at[1:max_saves+1].set(f_history[save_indices[:max_saves]])
        
        # Trim the time array to match the actual number of saves
        actual_n_saves = max_saves + 1
        t_saves = t_saves[:actual_n_saves]
        f_saves = f_saves[:actual_n_saves]
        
        return t_saves, self.theta, f_saves
    
    def analytic_solution(self, t: jnp.ndarray) -> jnp.ndarray:
        analytic_sol_array = jnp.zeros(self.n_theta)

        # Analytical solution for the initial condition f(θ, 0) = 0
        def analytic_rhs(theta):
            if theta < 0:
                return self.S * (1/self.nu_c - 1/(2*self.omega))*2/3
            else:
                return self.S * (1/self.nu_c + 1/(2*self.omega))*2/3

        for i in range(len(self.theta)):
            theta = self.theta[i]
            analytic_sol_array = analytic_sol_array.at[i].set(analytic_rhs(theta))
        return analytic_sol_array
        

    
    def plot_solution(self, t_values: jnp.ndarray, theta_grid: jnp.ndarray, 
                     solution: jnp.ndarray, figsize: Tuple[int, int] = (10, 6)):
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

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        t_values *= self.nu_c
        # Pseudocolor plot
        T, Theta = jnp.meshgrid(t_values, theta_grid, indexing='ij')
        pcm = ax1.pcolormesh(Theta, T, solution, shading='auto', cmap='viridis')
        ax1.set_xlabel(r'$\theta$')
        ax1.set_ylabel(r'$t \nu_c$')
        ax1.set_title(r'$f(\theta, t)$')
        plt.colorbar(pcm, ax=ax1)
        
        # Line plots at different times
        n_times = len(t_values)
        time_indices = [n_times//20, n_times//10, n_times//5, n_times//2, -1]
        
        for idx in time_indices:
            if idx < len(t_values):
                ax2.plot(theta_grid, solution[idx], 
                        label=r'$t \nu_c = {:.2f}$'.format(t_values[idx]))
        
        # Add analytical solution if available
        analytic_sol = self.analytic_solution(t_values)
        if analytic_sol is not None:
            ax2.plot(theta_grid, analytic_sol, 
                     label='Analytic Solution', linestyle='--', color='black', linewidth=2)

        ax2.set_xlabel(r'$\theta$')
        ax2.set_ylabel(r'$f(\theta)$')
        ax2.set_title(r'$f(\theta, t)$ at Selected Times')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('../continuum_trapped_line_solution.tiff', dpi=500, bbox_inches='tight')
        return fig
    
    def get_parameters(self) -> dict:
        return {
            'omega': self.omega,
            'source_amplitude': self.S,
            'collision_frequency': self.nu_c,
            'n_theta': self.n_theta,
            'theta_range': (self.theta_min, self.theta_max),
            'dtheta': self.dtheta,
            'sink_position': self.sink_position,
            'sink_width': self.sink_width
        }


# Example usage and test function
def run_example():
    # Parameters
    omega = 100.0          # Angular frequency
    S = 1.0             # Source amplitude
    nu_c = 1.0           # Collision frequency
    t_final = 100.0       # Final time
    sink_position = jnp.pi  # Position of localized sink (opposite to source)    

    # Create solver with localized sink
    solver = ContinuumTrappedLineSolver(omega, S, nu_c, n_theta=100, 
                                      sink_position=sink_position)
    
    # Solve the equation
    t_vals, theta_grid, solution = solver.solve(t_final, save_interval=1)
    
    # Plot results
    fig = solver.plot_solution(t_vals, theta_grid, solution)
    
    print("Simulation completed successfully!")
    print(f"Final time: {t_vals[-1]:.3f}")
    print(f"Maximum value of f: {jnp.max(solution):.6f}")
    print(f"Integral of f at final time: {jnp.trapezoid(solution[-1], theta_grid):.6f}")
    
    return solver, t_vals, theta_grid, solution


if __name__ == "__main__":
    # Run example when script is executed directly
    solver, t_vals, theta_grid, solution = run_example()
    plt.show()

