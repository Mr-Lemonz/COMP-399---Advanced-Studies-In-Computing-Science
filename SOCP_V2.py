"""SOCP-based fractional-programming solver for sum-rate beamforming."""

import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
import time


# ==========================================================
# USER INPUT
# ==========================================================
def ask_user_for_parameters():
    """Prompt for the system dimensions, constraints, and solver settings."""
    print("Please enter the following parameters:")
    M_val = int(input("Number of physical antennas (M): "))
    N_val = int(input("Number of RF chains (N): "))
    K_val = int(input("Number of users (K): "))
    P_max_val = float(input("Maximum transmit power (P_max): "))
    sigma2_val = float(input("Noise variance (sigma^2): "))
    R_min_val = float(input("Minimum rate requirement (R_min): "))
    epsilon_val = float(input("Convergence tolerance (default 1e-4): ") or "1e-4")
    max_iterations_val = int(input("Maximum iterations (default 100): ") or "100")
    seed_val = int(input("Random seed (default 55): ") or "55")
    return {
        "M": M_val,
        "N": N_val,
        "K": K_val,
        "P_max": P_max_val,
        "sigma2": sigma2_val,
        "R_min_val": R_min_val,
        "epsilon": epsilon_val,
        "max_iterations": max_iterations_val,
        "seed": seed_val,
    }


# ==========================================================
# HELPER: true sum rate
# ==========================================================
def compute_true_sum_rate(W_val, g, sigma2):
    """Return the total achieved rate in bits/s/Hz."""
    return float(np.sum(compute_user_rates(W_val, g, sigma2)))


def compute_user_rates(W_val, g, sigma2):
    """Compute each user's rate from its SINR, including multiuser interference."""
    rates = np.zeros(len(g))
    for k in range(len(g)):
        desired = np.abs(np.vdot(g[k], W_val[k])) ** 2
        interference = sum(
            np.abs(np.vdot(g[k], W_val[j])) ** 2
            for j in range(len(g)) if j != k
        )
        sinr = desired / (interference + sigma2)
        rates[k] = np.log2(1.0 + sinr)
    return rates


# ==========================================================
# HELPER: system initialization (h, F_0, g, W_init)
# ==========================================================
def initialize_system(M, N, K, P_max, seed=55):
    """Generate channels and an MRT beamformer scaled to the power budget."""
    np.random.seed(seed)

# randomly generate channel vectors h_k for each user k
    h = [np.random.randn(M, 1) + 1j * np.random.randn(M, 1) for _ in range(K)]
# randomly generate an initial F matrix F_0 (M x N) with unit-modulus entries
    F_0 = np.exp(1j * 2 * np.pi * np.random.rand(M, N))
# compute effective channels g_k = F_0^H * h_k for each user k
    g = [F_0.conj().T @ h[k] for k in range(K)]
# compute an initial MRT beamformer W_init scaled to meet the power constraint
    W_init = [g[k] / np.linalg.norm(g[k]) for k in range(K)]
# scale the initial beamformers to satisfy the total power constraint
    total_power = sum(np.linalg.norm(w) ** 2 for w in W_init)
# scale factor to ensure total power does not exceed P_max
    scale = np.sqrt(P_max / total_power)
# scale the initial beamformers 
    W_val = [w * scale for w in W_init]
    return h, F_0, g, W_val


def mrt_init_from_g(g, K, P_max):
    """Build a maximum-ratio-transmission starting point from effective channels."""
    W_init = [g[k] / np.linalg.norm(g[k]) for k in range(K)]
    total_power = sum(np.linalg.norm(w) ** 2 for w in W_init)
    scale = np.sqrt(P_max / total_power)
    return [w * scale for w in W_init]


# ==========================================================
# MAIN CALLABLE FUNCTION
# ==========================================================
def solve_socp(
    parameters=None,
    *,
    M=2, N=2, K=2,
    P_max=1.0, sigma2=0.1, R_min_val=0.3,
    epsilon=1e-4, max_iterations=100,
    seed=55, soft_rate=False, verbose=True, plot=False, show_plot=True,
    g=None,
):
    """Run SOCP-based FP updates and return rates, status histories, and beamformers."""
    if parameters is not None:
        M = parameters["M"]
        N = parameters["N"]
        K = parameters["K"]
        P_max = parameters["P_max"]
        sigma2 = parameters["sigma2"]
        R_min_val = parameters["R_min_val"]
        epsilon = parameters["epsilon"]
        max_iterations = parameters["max_iterations"]
        seed = parameters["seed"]

    if g is None:
        h, F_0, g, W_val = initialize_system(M, N, K, P_max, seed)
    else:
        h, F_0 = None, None
        W_val = mrt_init_from_g(g, K, P_max)

    R_min = np.full(K, R_min_val)

    if verbose:
        print(f"Initial sum rate: "
              f"{compute_true_sum_rate(W_val, g, sigma2):.4f} bits/s/Hz\n")

    prev_sum_rate = -np.inf
    rate_history = []
    feasibility_history = []
    accepted_history = []
    iteration_times = []
    iterations = 0
    feasibility_tolerance = 1e-5

    for t in range(max_iterations):
        iterations = t + 1
        t_start = time.perf_counter()

        # ---- Step 1: auxiliary gamma_k ----
        gamma = np.zeros(K, dtype=complex)
        for k in range(K):
            desired = np.vdot(g[k], W_val[k])
            interference = sum(
                np.abs(np.vdot(g[k], W_val[j])) ** 2
                for j in range(K) if j != k
            )
            gamma[k] = desired / (interference + sigma2)

        # ---- Step 2: conic program ----
        W = [cp.Variable((N, 1), complex=True) for _ in range(K)]
        t_k_vars = cp.Variable(K)
        z_k_vars = cp.Variable(K)
        slack = cp.Variable(K, nonneg=True) if soft_rate else None

        if soft_rate:
            objective = cp.Maximize(cp.sum(t_k_vars) - 1e5 * cp.sum(slack))
        else:
            objective = cp.Maximize(cp.sum(t_k_vars))

        constraints = []
        constraints.append(
            sum(cp.square(cp.norm(W[j], 2)) for j in range(K)) <= P_max
        )

        for k in range(K):
            rate_rhs = (1 / np.sqrt(2 ** R_min[k] - 1)) * cp.real(
                g[k].conj().T @ W[k]
            )[0, 0]
            interference_terms = [
                g[k].conj().T @ W[j] for j in range(K) if j != k
            ]
            rate_lhs = cp.norm(
                cp.hstack(interference_terms + [np.array([[np.sqrt(sigma2)]])]),
                2,
            )
            if soft_rate:
                constraints.append(rate_lhs <= rate_rhs + slack[k])
            else:
                constraints.append(rate_lhs <= rate_rhs)

            quad_rhs = 1 + 2 * cp.real(cp.conj(gamma[k]) * (g[k].conj().T @ W[k]))
            quad_lhs_interf = sum(
                cp.square(cp.abs(g[k].conj().T @ W[j]))
                for j in range(K) if j != k
            )
            constraints.append(
                z_k_vars[k]
                + np.abs(gamma[k]) ** 2 * sigma2
                + np.abs(gamma[k]) ** 2 * quad_lhs_interf
                <= quad_rhs
            )
            constraints.append(cp.exp(t_k_vars[k] * np.log(2)) <= z_k_vars[k])

        prob = cp.Problem(objective, constraints)

        solved = False
        for solver, opts in [
            (cp.CLARABEL, dict(tol_gap_abs=1e-5, tol_gap_rel=1e-5, tol_feas=1e-5)),
            (cp.CLARABEL, dict(tol_gap_abs=1e-7, tol_gap_rel=1e-7, tol_feas=1e-7)),
            (cp.SCS, dict(eps_abs=1e-5, eps_rel=1e-5, max_iters=200000)),
        ]:
            try:
                prob.solve(solver=solver, verbose=False, **opts)
            except Exception:
                continue
            if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                solved = True
                break

        dt = time.perf_counter() - t_start
        iteration_times.append(dt)

        if not solved:
            feasibility_history.append(0)
            accepted_history.append(0)
            if verbose:
                print(f"Solver failed at iteration {t} with status: {prob.status}")
            continue

        candidate_W = [W[k].value for k in range(K)]
        has_candidate = all(
            w is not None and np.all(np.isfinite(w)) for w in candidate_W
        )
        user_rates = (
            compute_user_rates(candidate_W, g, sigma2)
            if has_candidate else np.full(K, np.nan)
        )
        feasible = (
            has_candidate
            and np.all(np.isfinite(user_rates))
            and np.all(user_rates + feasibility_tolerance >= R_min)
        )
        feasibility_history.append(int(feasible))
        if not feasible:
            accepted_history.append(0)
            if verbose:
                print(
                    f"R_min constraints not met at iteration {t + 1}; "
                    f"achieved rates: {user_rates}"
                )
            continue

        current_sum_rate = compute_true_sum_rate(candidate_W, g, sigma2)
        if rate_history and current_sum_rate < rate_history[-1]:
            accepted_history.append(0)
            if verbose:
                print(
                    f"Rejecting iteration {t + 1}: true sum rate decreased "
                    f"from {rate_history[-1]:.6f} to {current_sum_rate:.6f}."
                )
            break

        accepted_history.append(1)
        W_val = candidate_W
        rate_history.append(current_sum_rate)
        if verbose:
            print(f"{t + 1:<5} | {current_sum_rate:<20.4f}")

        if np.abs(current_sum_rate - prev_sum_rate) < epsilon:
            if verbose:
                print("\nConverged!")
            break
        prev_sum_rate = current_sum_rate

    if plot:
        if rate_history:
            plt.figure(figsize=(8, 5))
            plt.plot(range(1, len(rate_history) + 1), rate_history,
                     marker='o', linestyle='-', color='b', linewidth=2)
            plt.title('Convergence of the SOCP FP Algorithm', fontsize=14)
            plt.xlabel('Iteration Number', fontsize=12)
            plt.ylabel(r'Sum Rate (bps/Hz)', fontsize=12)
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.xticks(range(1, len(rate_history) + 1))
            plt.tight_layout()

        if feasibility_history:
            steps = range(1, len(feasibility_history) + 1)
            plt.figure(figsize=(8, 4))
            plt.step(steps, feasibility_history, where="mid", marker="o")
            plt.title("R_min Feasibility by Iteration")
            plt.xlabel("Iteration Number")
            plt.ylabel("Feasible (1 = yes, 0 = no)")
            plt.yticks([0, 1])
            plt.ylim(-0.1, 1.1)
            plt.xticks(list(steps))
            plt.grid(True, linestyle="--", alpha=0.7)
            plt.tight_layout()

        if show_plot:
            plt.show()

    W_matrix = np.hstack(W_val)  # (N, K)

    return {
        "W_val": W_val,
        "W_matrix": W_matrix,
        "rate_history": rate_history,
        "feasibility_history": feasibility_history,
        "accepted_history": accepted_history,
        "iteration_times": iteration_times,
        "iterations": iterations,
        "g": g,
        "h": h,
        "F_0": F_0,
    }