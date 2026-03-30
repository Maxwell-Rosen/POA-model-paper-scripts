import jax
import jax.numpy as jnp
from jax import config

# Enable double precision (float64) for higher precision
config.update("jax_enable_x64", True)

class feq_m:
    def __init__(self, source_rate, collision_frequency, bounce_frequency, dt_safety, 
                 end_time, tau_OAP_nuC, tau_FDP_nupar, modulated_step_size, 
                 end_after_converged: bool = False, source_nonuniformity: float = 0.0, oa_f_lambda: float = 1.0,
                 nu_low_pass: float = 0.0, exact_integration: bool = False, only_big_steps: bool = False, use_jax: bool = True):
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
        self.kappa = jnp.float64(source_nonuniformity)
        self.nu_low_pass = jnp.float64(nu_low_pass)  # Low-pass filter frequency
        self.exact_integration = exact_integration  # Whether to only run FDP (exact integration)
        self.only_big_steps = only_big_steps  # Whether to only run big steps. Always takes maximimum dt, given CFL.
        self.use_jax = use_jax  # If False, use a plain Python loop (faster for small step counts)

        # Precompute some constants for the equilibrium solution
        eps = self.nu_c/self.nu_par

        self.f_1infinity = self.S / self.nu_c * (1 + 3*eps + 2*eps**2*self.kappa)
        self.f_2infinity = self.S / self.nu_c * (1 + 3*eps + eps*self.kappa*(3-eps)/(3+eps**2))
        self.f_3infinity = self.S / self.nu_c * (1 + 3*eps - eps*self.kappa*(3+eps)/(3+eps**2))
        self.f_Linfinity = 3*self.S / self.nu_c * eps
        self.f_einfinity = 3*self.S / self.nu_c * eps

        self.oa_f_lambda = jnp.float64(oa_f_lambda)  # Orbit averaging lambda parameter for implicit step

        # Improved estimator for number of RK4 steps per phase per cycle
        dt_OAP_nom = self.cfl_OAP()
        dt_FDP_nom = self.cfl_FDP()

        # At least one step per phase, add an extra step for final adjustment
        N_step_per_OAP = int(jnp.maximum(1, jnp.ceil(self.tau_OAP / dt_OAP_nom)))
        N_step_per_FDP = int(jnp.maximum(1, jnp.ceil(self.tau_FDP / dt_FDP_nom)))
        self.N_step_per_OAP = N_step_per_OAP
        self.N_step_per_FDP = N_step_per_FDP

    def rhs_FDP(self, t, y):
        ft1, ft2, ft3, fL, fe, ft1bar, ft2bar, ft3bar = y
        dft1 = - self.nu_c * (ft1 - fL) - self.nu_par * (ft2 - ft3)
        dft2 = - self.nu_c * (ft2 - fL) - self.nu_par * (ft3 - ft1)
        dft3 = - self.nu_c * (ft3 - fL) - self.nu_par * (ft1 - ft2)

        dft1 += self.S * (1 - self.kappa) + 3 * self.S * self.kappa
        dft2 += self.S * (1 - self.kappa)
        dft3 += self.S * (1 - self.kappa)

        # Add low-pass filter terms
        dft1 += -self.nu_low_pass * (ft1 - ft1bar)
        dft2 += -self.nu_low_pass * (ft2 - ft2bar)
        dft3 += -self.nu_low_pass * (ft3 - ft3bar)
        
        dfL  = - self.nu_c * (3*fL - ft1 - ft2 - ft3) - self.nu_par * fL
        dfe  = self.nu_par * fL - self.nu_par * fe
        
        # Low-pass filter bar variables
        dft1bar = self.nu_low_pass * (ft1 - ft1bar)
        dft2bar = self.nu_low_pass * (ft2 - ft2bar)
        dft3bar = self.nu_low_pass * (ft3 - ft3bar)
        
        return jnp.array([dft1, dft2, dft3, dfL, dfe, dft1bar, dft2bar, dft3bar])

    def cfl_FDP(self):
        return 1/(self.nu_c + self.nu_par*jnp.sqrt(3) + self.nu_low_pass) * self.dt_safety

    def rhs_OAP(self, t, y):
        ft1, ft2, ft3, fL, fe, ft1bar, ft2bar, ft3bar = y
        dft1 = - self.nu_c * (ft1 - fL) - self.alpha * self.nu_par * (ft2 - ft3)
        dft2 = - self.nu_c * (ft2 - fL) - self.alpha * self.nu_par * (ft3 - ft1)
        dft3 = - self.nu_c * (ft3 - fL) - self.alpha * self.nu_par * (ft1 - ft2)

        dft1 += self.S * (1 - self.kappa) + 3 * self.S * self.kappa
        dft2 += self.S * (1 - self.kappa)
        dft3 += self.S * (1 - self.kappa)

        dfL  = 0.0
        dfe  = 0.0
        
        # Low-pass filter bar variables
        dft1bar = 0.0
        dft2bar = 0.0
        dft3bar = 0.0
        return jnp.array([dft1, dft2, dft3, dfL, dfe, dft1bar, dft2bar, dft3bar])

    def cfl_OAP(self):
        return 1/(self.nu_c + self.nu_par*jnp.sqrt(3)*self.alpha) * self.dt_safety

    def rk4_step(self, f, t, y, dt):
        k1 = f(t, y)
        k2 = f(t + dt/2, y + dt/2 * k1)
        k3 = f(t + dt/2, y + dt/2 * k2)
        k4 = f(t + dt, y + dt * k3)
        return y + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
    
    def oavg_advance(self, y):
        orbit_avg = (y[0] + y[1] + y[2]) / 3
        y = y.at[0].set(y[0]*(self.oa_f_lambda) + orbit_avg*(1-self.oa_f_lambda))
        y = y.at[1].set(y[1]*(self.oa_f_lambda) + orbit_avg*(1-self.oa_f_lambda))
        y = y.at[2].set(y[2]*(self.oa_f_lambda) + orbit_avg*(1-self.oa_f_lambda))
        y = y.at[5].set(y[0]) 
        y = y.at[6].set(y[1])
        y = y.at[7].set(y[2])
        return y
    
    def rk4_step_orbit_avg(self, f, t, y, dt):
        k1 = f(t, y)

        y2 = y + dt/2 * k1
        y2_oavg = self.oavg_advance(y2)
        k2 = f(t + dt/2, y2_oavg)

        y3 = y + dt/2 * k2
        y3_oavg = self.oavg_advance(y3)
        k3 = f(t + dt/2, y3_oavg)

        y4 = y + dt * k3
        y4_oavg = self.oavg_advance(y4)
        k4 = f(t + dt, y4_oavg)

        result = y + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
        result_oavg = self.oavg_advance(result)
        return result_oavg

    def OAP_advance(self, args):
        t_, y_, dt_ = args
        y_new = self.rk4_step_orbit_avg(self.rhs_OAP, t_, y_, dt_)
        return dt_, y_new

    def FDP_advance(self, args):
        t_, y_, dt_ = args
        y_new = self.rk4_step(self.rhs_FDP, t_, y_, dt_)
        return dt_, y_new
    
    def calc_dt(self, t, step_idx):
        # If exact_integration is True, only do FDP steps
        if self.exact_integration:
            dt = self.cfl_FDP()
            rem_total = self.tf - t
            dt = jnp.minimum(dt, rem_total)
            eps = self.cfl_FDP() / 100
            dt = jnp.where(jnp.float64(dt <= 0.0) * jnp.float64(rem_total > 0.0), jnp.minimum(eps, rem_total), dt)
            return False, dt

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
        dt = jnp.where(jnp.float64(dt <= 0.0) * jnp.float64(rem_total > 0.0), jnp.minimum(eps, rem_total), dt)
        
        return in_OAP, dt

    def scan_step(self, state, step_idx):
        y = state[:8]
        t = state[8]

        in_OAP, dt = self.calc_dt(t, step_idx)
        dt_used, y_new = jax.lax.cond(in_OAP, self.OAP_advance, self.FDP_advance, (t, y, dt))
        t_new = t + dt_used
        
        # Check if fe and fL have converged (only if end_after_converged is True)
        fL_current, fe_current = y_new[3], y_new[4]
        f1_error = jnp.abs(y_new[0] - self.f_1infinity) / jnp.abs(self.f_1infinity)
        f2_error = jnp.abs(y_new[1] - self.f_2infinity) / jnp.abs(self.f_2infinity)
        f3_error = jnp.abs(y_new[2] - self.f_3infinity) / jnp.abs(self.f_3infinity)
        fL_error = jnp.abs(fL_current - self.f_Linfinity) / jnp.abs(self.f_Linfinity)
        fe_error = jnp.abs(fe_current - self.f_einfinity) / jnp.abs(self.f_einfinity)
        newly_converged = jnp.float64(fL_error < 0.01) * jnp.float64(fe_error < 0.01) * jnp.float64(f1_error < 0.01) * jnp.float64(f2_error < 0.01) * jnp.float64(f3_error < 0.01)

        # Include convergence flag in state
        state_new = jnp.concatenate([y_new, jnp.array([t_new, newly_converged])])
        return state_new
    
    def advance(self):
        if not self.use_jax:
            return self.advance_numpy()
        # Estimate number of cycles to reach tf and multiply by steps per cycle
        cycle_time = self.tau_OAP + self.tau_FDP
        n_cycles = int(jnp.ceil(self.tf / cycle_time))
        max_steps = n_cycles * (self.N_step_per_OAP + self.N_step_per_FDP) + 5  # small buffer

        y0 = jnp.zeros(8, dtype=jnp.float64)  # Now we have 8 variables: ft1, ft2, ft3, fL, fe, ft1bar, ft2bar, ft3bar
        t_init = jnp.float64(0.0)
        fe_fL_converged_init = jnp.float64(0.0)  # Initial convergence flag (False)
        state_init = jnp.concatenate([y0, jnp.array([t_init, fe_fL_converged_init], dtype=jnp.float64)])
        
        def cond_fun(loop_state):
            state, step_idx, states_list = loop_state
            
            # Check if we've exceeded max steps or final time (convert to float for arithmetic)
            max_steps_exceeded = jnp.float64(step_idx >= max_steps - 1)
            time_exceeded = jnp.float64(state[8] >= self.tf)  # Time is now at index 8
            
            # Check convergence: all of ft1, ft2, ft3, fL, fe within 1% of analytical solution
            ft1_current, ft2_current, ft3_current, fL_current, fe_current = state[:5]
            
            # Calculate relative errors for all variables
            ft1_error = jnp.abs(ft1_current - self.f_1infinity) / jnp.abs(self.f_1infinity)
            ft2_error = jnp.abs(ft2_current - self.f_2infinity) / jnp.abs(self.f_2infinity)
            ft3_error = jnp.abs(ft3_current - self.f_3infinity) / jnp.abs(self.f_3infinity)
            fL_error = jnp.abs(fL_current - self.f_Linfinity) / jnp.abs(self.f_Linfinity)
            fe_error = jnp.abs(fe_current - self.f_einfinity) / jnp.abs(self.f_einfinity)
            
            # All variables must be within 1% for convergence (convert to float for arithmetic)
            converged = jnp.float64(ft1_error < 0.01) * jnp.float64(ft2_error < 0.01) * jnp.float64(ft3_error < 0.01) * jnp.float64(fL_error < 0.01) * jnp.float64(fe_error < 0.01)
            
            # Apply convergence stopping condition only if end_after_converged is True
            convergence_stop = converged * self.end_after_converged
            
            # Continue if NOT (max_steps_exceeded OR time_exceeded OR convergence_stop)
            # Use arithmetic for OR: A + B - A*B, then negate with (1 - result)
            stop_condition_1 = max_steps_exceeded + time_exceeded - max_steps_exceeded * time_exceeded
            should_stop = stop_condition_1 + convergence_stop - stop_condition_1 * convergence_stop
            continue_loop = 1.0 - should_stop  # True to continue, False to stop
            return continue_loop > 0.5  # Convert back to boolean for JAX while_loop
        
        def body_fun(loop_state):
            state, step_idx, states_list = loop_state
            new_state = self.scan_step(state, step_idx)
            new_states_list = states_list.at[step_idx + 1].set(new_state)
            return new_state, step_idx + 1, new_states_list
        
        # Initialize states array for storing results
        states_array = jnp.zeros((max_steps, 10), dtype=jnp.float64)  # 8 variables + 1 time + 1 convergence flag
        states_array = states_array.at[0].set(state_init)
        
        # Run while loop
        final_state, final_step, final_states = jax.lax.while_loop(
            cond_fun, 
            body_fun, 
            (state_init, 0, states_array)
        )
        
        # Extract valid results (up to final_step + 1)
        all_states = final_states[:final_step + 1]
        y_vals = all_states[:, :8]  # First 8 columns are the variables
        t_vals = all_states[:, 8]   # 9th column is time
        self.correctly_converged = all_states[-1, 9]  # 10th column is the convergence flag
        
        # print(f"Orbit averaged integration took: {len(t_vals)} steps")
        return t_vals, y_vals

    def advance_numpy(self):
        """Pure Python loop — no JAX tracing overhead. Preferred for small step counts."""
        import numpy as np
        y = np.zeros(8, dtype=np.float64)
        if not self.end_after_converged:
            y[0] = 0.005
        t = 0.0
        step_idx = 0

        cycle_time = float(self.tau_OAP + self.tau_FDP)
        n_cycles = int(np.ceil(float(self.tf) / cycle_time))
        max_steps = n_cycles * (self.N_step_per_OAP + self.N_step_per_FDP) + 5

        states = [np.concatenate([y, [t, 0.0]])]

        while step_idx < max_steps - 1 and t < float(self.tf):
            in_OAP, dt = self.calc_dt(jnp.float64(t), step_idx)
            y_jnp = jnp.array(y)
            if bool(in_OAP):
                _, y_jnp = self.OAP_advance((jnp.float64(t), y_jnp, dt))
            else:
                _, y_jnp = self.FDP_advance((jnp.float64(t), y_jnp, dt))
            y = np.array(y_jnp)
            t = t + float(dt)
            step_idx += 1

            f1_err = abs(y[0] - float(self.f_1infinity)) / abs(float(self.f_1infinity))
            f2_err = abs(y[1] - float(self.f_2infinity)) / abs(float(self.f_2infinity))
            f3_err = abs(y[2] - float(self.f_3infinity)) / abs(float(self.f_3infinity))
            fL_err = abs(y[3] - float(self.f_Linfinity)) / abs(float(self.f_Linfinity))
            fe_err = abs(y[4] - float(self.f_einfinity)) / abs(float(self.f_einfinity))
            converged = float(f1_err < 0.01 and f2_err < 0.01 and f3_err < 0.01 and fL_err < 0.01 and fe_err < 0.01)
            states.append(np.concatenate([y, [t, converged]]))

            if self.end_after_converged and converged:
                break

        all_states = np.array(states)
        self.correctly_converged = all_states[-1, 9]
        return all_states[:, 8], all_states[:, :8]