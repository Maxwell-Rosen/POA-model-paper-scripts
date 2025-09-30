import jax
import jax.numpy as jnp
from jax import config

# Enable double precision (float64) for higher precision
config.update("jax_enable_x64", True)


class feq_e:
    def __init__(self, source_rate, collision_frequency, bounce_frequency, dt_safety, end_time, end_after_converged: bool = False):
        self.S = source_rate
        self.nu_c = collision_frequency
        self.nu_par = bounce_frequency
        self.dt_safety = dt_safety
        self.tf = end_time # end time in seconds
        self.end_after_converged = end_after_converged
        
        # # Precompute some constants for the equilibrium solution
        eps = self.nu_c/self.nu_par

        self.f_1infinity = 3*self.S / self.nu_c * (eps + (eps**2 + 1)  /(eps**2 + 3))
        self.f_2infinity = 3*self.S / self.nu_c * (eps + (1 + eps)/(eps**2 + 3))
        self.f_3infinity = 3*self.S / self.nu_c * (eps + (1 - eps)/(eps**2 + 3))
        self.f_Linfinity = 3*self.S / self.nu_c * eps
        self.f_einfinity = 3*self.S / self.nu_c * eps

    def rhs_FDP(self, t, y):
        ft1, ft2, ft3, fL, fe = y
        dft1 = - self.nu_par * (ft2 - ft3) + 3 * self.S
        dft2 = - self.nu_par * (ft3 - ft1)
        dft3 = - 3 * self.nu_c * (ft3 - fL) - self.nu_par * (ft1 - ft2)
        dfL  = - 3 * self.nu_c * (fL - ft1) - self.nu_par * fL
        dfe  = self.nu_par * fL - self.nu_par * fe
        return jnp.array([dft1, dft2, dft3, dfL, dfe])

    def cfl_FDP(self):
        return 1/(3 * self.nu_c + self.nu_par*jnp.sqrt(3))  * self.dt_safety

    def rk4_step(self, f, t, y, dt):
        k1 = f(t, y)
        k2 = f(t + dt/2, y + dt/2 * k1)
        k3 = f(t + dt/2, y + dt/2 * k2)
        k4 = f(t + dt, y + dt * k3)
        return y + dt/6 * (k1 + 2*k2 + 2*k3 + k4)

    def FDP_advance(self, args):
        t, y = args
        dt = self.cfl_FDP()
        y_new = self.rk4_step(self.rhs_FDP, t, y, dt)
        return dt, y_new

    def scan_step(self, state, step_idx):
        y = state[:5]
        t = state[5]
        
        dt, y_new = self.FDP_advance((t, y))
        t_new = t + dt
        state_new = jnp.concatenate([y_new, jnp.array([t_new])])
        return state_new, state_new

    def advance(self):
        min_dt = self.cfl_FDP()
        max_steps = int(1.1*self.tf / min_dt)
        y0 = jnp.zeros(5)
        t_init = 0.0
        state_init = jnp.concatenate([y0, jnp.array([t_init])])
        
        def cond_fun(loop_state):
            state, step_idx, states_list = loop_state
            
            # Check if we've exceeded max steps or final time (using JAX-compatible operations)
            max_steps_exceeded = step_idx >= max_steps - 1
            time_exceeded = state[5] >= self.tf
            
            # Check convergence: fe (state[4]) within 1% of analytical solution
            fe_current = state[4]
            relative_error = jnp.abs(fe_current - self.f_einfinity) / jnp.abs(self.f_einfinity)
            converged = relative_error < 0.01
            
            # Apply convergence stopping condition only if end_after_converged is True
            convergence_stop = converged & self.end_after_converged
            
            # Continue if NOT (max_steps_exceeded OR time_exceeded OR convergence_stop)
            should_stop = max_steps_exceeded | time_exceeded | convergence_stop
            return ~should_stop
        
        def body_fun(loop_state):
            state, step_idx, states_list = loop_state
            new_state, _ = self.scan_step(state, step_idx)
            new_states_list = states_list.at[step_idx + 1].set(new_state)
            return new_state, step_idx + 1, new_states_list
        
        # Initialize states array for storing results
        states_array = jnp.zeros((max_steps, 6))
        states_array = states_array.at[0].set(state_init)
        
        # Run while loop
        final_state, final_step, final_states = jax.lax.while_loop(
            cond_fun, 
            body_fun, 
            (state_init, 0, states_array)
        )
        
        # Extract valid results (up to final_step + 1)
        all_states = final_states[:final_step + 1]
        y_vals = all_states[:, :5]
        t_vals = all_states[:, 5]

        # print(f"Exact integration took: {len(t_vals)} steps")
        return t_vals, y_vals