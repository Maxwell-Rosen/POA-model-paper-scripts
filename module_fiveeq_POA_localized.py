import jax
import jax.numpy as jnp
from jax import config

# Enable double precision (float64) for higher precision
config.update("jax_enable_x64", True)

class feq_m:
    def __init__(self, source_rate, collision_frequency, bounce_frequency, dt_safety, 
                 end_time, tau_OAP_nuC, tau_FDP_nupar, modulated_step_size, 
                 end_after_converged: bool = False, source_nonuniformity: float = 1.0, only_big_steps: bool = False):
        # Convert to float64 for higher precision
        self.S = jnp.float64(source_rate)
        self.nu_c = jnp.float64(collision_frequency)
        self.nu_par = jnp.float64(bounce_frequency)
        self.alpha = jnp.float64(modulated_step_size)
        self.dt_safety = jnp.float64(dt_safety)
        self.tau_OAP = jnp.float64(tau_OAP_nuC) / self.nu_c  # Time constant for OAP phase
        self.tau_FDP = jnp.float64(tau_FDP_nupar) / self.nu_par  # Time constant for FDP phase
        self.tf = jnp.float64(end_time) # end time in seconds
        self.end_after_converged = end_after_converged
        self.source_nonuniformity = jnp.float64(source_nonuniformity) # 1 is nonuniform, 0 is uniform
        self.only_big_steps = only_big_steps  # Whether to only run big steps. Always takes maximimum dt, given CFL.

        # Precompute some constants for the equilibrium solution
        eps = self.nu_c/self.nu_par

        self.f_1infinity = 3*self.S / self.nu_c * (eps + (eps**2 + 1)  /(eps**2 + 3))
        self.f_2infinity = 3*self.S / self.nu_c * (eps + (1 + eps)/(eps**2 + 3))
        self.f_3infinity = 3*self.S / self.nu_c * (eps + (1 - eps)/(eps**2 + 3))
        self.f_Linfinity = 3*self.S / self.nu_c * eps
        self.f_einfinity = 3*self.S / self.nu_c * eps

        # Improved estimator for number of RK4 steps per phase per cycle
        dt_OAP_nom = self.cfl_OAP()
        dt_FDP_nom = self.cfl_FDP()

        # At least one step per phase, add an extra step for final adjustment
        N_step_per_OAP = int(jnp.maximum(1, jnp.ceil(self.tau_OAP / dt_OAP_nom)))
        N_step_per_FDP = int(jnp.maximum(1, jnp.ceil(self.tau_FDP / dt_FDP_nom)))
        self.N_step_per_OAP = N_step_per_OAP
        self.N_step_per_FDP = N_step_per_FDP

    def rhs_FDP(self, t, y):
        ft1, ft2, ft3, fL, fe = y
        dft1 = -self.nu_c * (ft1 - fL) - self.nu_par * (ft2 - ft3) + 3*self.S
        dft2 = -self.nu_c * (ft2 - fL) - self.nu_par * (ft3 - ft1)
        dft3 = -self.nu_c * (ft3 - fL) - self.nu_par * (ft1 - ft2)
        dfL  = -self.nu_c * (3 * fL - (ft1 + ft2 + ft3)) - self.nu_par * fL
        dfe  = self.nu_par * fL - self.nu_par * fe
        return jnp.array([dft1, dft2, dft3, dfL, dfe])

    def cfl_FDP(self):
        return 1/(self.nu_c + self.nu_par*jnp.sqrt(3)) * self.dt_safety

    def rhs_OAP(self, t, y):
        ft1, ft2, ft3, fL, fe = y
        dft1 = -self.nu_c * (ft1 - fL) - self.alpha * self.nu_par * (ft2 - ft3)
        dft2 = -self.nu_c * (ft2 - fL) - self.alpha * self.nu_par * (ft3 - ft1)
        dft3 = -self.nu_c * (ft3 - fL) - self.alpha * self.nu_par * (ft1 - ft2)

        dft1 += self.S * (1 - self.source_nonuniformity) + 3*self.S * self.source_nonuniformity
        dft2 += self.S * (1 - self.source_nonuniformity)
        dft3 += self.S * (1 - self.source_nonuniformity)

        dfL  = 0.0
        dfe  = 0.0
        return jnp.array([dft1, dft2, dft3, dfL, dfe])

    def cfl_OAP(self):
        return 1/(self.nu_c + self.nu_par*jnp.sqrt(3)*self.alpha)  * self.dt_safety

    def rk4_step(self, f, t, y, dt):
        k1 = f(t, y)
        k2 = f(t + dt/2, y + dt/2 * k1)
        k3 = f(t + dt/2, y + dt/2 * k2)
        k4 = f(t + dt, y + dt * k3)
        return y + dt/6 * (k1 + 2*k2 + 2*k3 + k4)

    def OAP_advance(self, args):
        t_, y_, dt_ = args
        y_new = self.rk4_step(self.rhs_OAP, t_, y_, dt_)
        return dt_, y_new

    def FDP_advance(self, args):
        t_, y_, dt_ = args
        y_new = self.rk4_step(self.rhs_FDP, t_, y_, dt_)
        return dt_, y_new
    
    def calc_dt(self, t, step_idx):

        # If only_big_steps is True, always take the maximum CFL dt (no phase-boundary alignment)
        if self.only_big_steps:
            total_steps_per_cycle = self.N_step_per_OAP + self.N_step_per_FDP
            pos_in_cycle_steps = jnp.mod(step_idx, total_steps_per_cycle)
            in_OAP = pos_in_cycle_steps < self.N_step_per_OAP
            dt = jnp.where(in_OAP, self.cfl_OAP(), self.cfl_FDP())
            return in_OAP, dt

        # Use step index to determine phase position within cycle
        total_steps_per_cycle = self.N_step_per_OAP + self.N_step_per_FDP
        pos_in_cycle_steps = jnp.mod(step_idx, total_steps_per_cycle)
        in_OAP = pos_in_cycle_steps < self.N_step_per_OAP
        
        # Calculate which step within current phase
        step_in_OAP = jnp.mod(pos_in_cycle_steps, self.N_step_per_OAP)
        step_in_FDP = jnp.mod(pos_in_cycle_steps - self.N_step_per_OAP, self.N_step_per_FDP)
        
        # Check if this is the last step in the current phase
        is_last_OAP_step = step_in_OAP == (self.N_step_per_OAP - 1)
        is_last_FDP_step = step_in_FDP == (self.N_step_per_FDP - 1)

        # Compute time-based phase position for remaining time calculations
        cycle_length = self.tau_OAP + self.tau_FDP
        pos_in_cycle_time = jnp.mod(t, cycle_length)
        rem_in_OAP = jnp.clip(self.tau_OAP - pos_in_cycle_time, 0.0, self.tau_OAP)
        rem_in_FDP = jnp.clip(self.tau_FDP - jnp.maximum(0.0, pos_in_cycle_time - self.tau_OAP), 0.0, self.tau_FDP)
        rem_total = self.tf - t

        # Nominal CFL dt for each phase
        dt_OAP_nom = self.cfl_OAP()
        dt_FDP_nom = self.cfl_FDP()

        # For last step in phase, use remaining time but don't exceed CFL limit
        dt_OAP = jnp.where(is_last_OAP_step, 
                          jnp.minimum(dt_OAP_nom, jnp.minimum(rem_in_OAP, rem_total)),
                          jnp.minimum(dt_OAP_nom, rem_total))
        dt_FDP = jnp.where(is_last_FDP_step,
                          jnp.minimum(dt_FDP_nom, jnp.minimum(rem_in_FDP, rem_total)),
                          jnp.minimum(dt_FDP_nom, rem_total))

        # Select dt for current phase
        dt = jnp.where(in_OAP, dt_OAP, dt_FDP)

        # Ensure we never return zero dt when there's remaining time

        eps = self.cfl_FDP() / 100  # Small epsilon to avoid zero dt
        dt = jnp.where((dt <= 0.0) & (rem_total > 0.0), jnp.minimum(eps, rem_total), dt)
        
        return in_OAP, dt

    def scan_step(self, state, step_idx):
        y = state[:5]
        t = state[5]

        in_OAP, dt = self.calc_dt(t, step_idx)
        dt_used, y_new = jax.lax.cond(in_OAP, self.OAP_advance, self.FDP_advance, (t, y, dt))
        t_new = t + dt_used
        state_new = jnp.concatenate([y_new, jnp.array([t_new])])
        return state_new, state_new
    
    def advance(self):
        # Estimate number of cycles to reach tf and multiply by steps per cycle
        cycle_time = self.tau_OAP + self.tau_FDP
        n_cycles = int(jnp.ceil(self.tf / cycle_time))
        max_steps = n_cycles * (self.N_step_per_OAP + self.N_step_per_FDP) + 5  # small buffer

        y0 = jnp.zeros(5, dtype=jnp.float64)
        t_init = jnp.float64(0.0)
        state_init = jnp.concatenate([y0, jnp.array([t_init], dtype=jnp.float64)])
        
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
        states_array = jnp.zeros((max_steps, 6), dtype=jnp.float64)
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
        
        # print(f"Orbit averaged integration took: {len(t_vals)} steps")
        return t_vals, y_vals