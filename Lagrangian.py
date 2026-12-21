"""Lagrangian-dual and quadratic-transform solver for sum-rate beamforming."""

import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
import time


# ==========================================================
# HELPER: true sum rate (physical, for the convergence check)
# ==========================================================
def compute_true_sum_rate(W_val, g, sigma2):
    """Return the true sum rate and per-user rates for the supplied beamformers."""
    sum_rate = 0.0
    rates = np.zeros(len(W_val))
    for k in range(len(W_val)):
        desired = np.abs(np.vdot(g[k], W_val[k])) ** 2
        interference = sum(
            np.abs(np.vdot(g[k], W_val[j])) ** 2
            for j in range(len(W_val)) if j != k
        )
        sinr = desired / (interference + sigma2)
        rates[k] = np.log2(1.0 + sinr)
        sum_rate += rates[k]
    return sum_rate, rates


# ==========================================================
# HELPER: system initialization
# ==========================================================
def initialize_system(M, N, K, P_max, seed=55):
    """Generate user channels and the analog beamformer, then compute effective channels."""
    np.random.seed(seed)
    h = [np.random.randn(M, 1) + 1j * np.random.randn(M, 1) for _ in range(K)]
    F_0 = np.exp(1j * 2 * np.pi * np.random.rand(M, N))
    g = [F_0.conj().T @ h[k] for k in range(K)]
    return h, F_0, g


def mrt_init_from_g(g, K, P_max):
    """Create an MRT initial beamformer that satisfies the total power limit."""
    W_init = [g[k] / np.linalg.norm(g[k]) for k in range(K)]
    total_power = sum(np.linalg.norm(w) ** 2 for w in W_init)
    scale = np.sqrt(P_max / total_power)
    return [w * scale for w in W_init]


# ==========================================================
# LAGRANGIAN DUAL TRANSFORM  (Shen--Yu Eq. 56--57)
# ==========================================================
def update_gamma(W_val, g, sigma2):
    """Set each Lagrangian-dual auxiliary variable to the current user's SINR."""
    K = len(W_val)
    gamma = np.zeros(K)
    for k in range(K):
        desired = np.abs(np.vdot(g[k], W_val[k])) ** 2
        interference = sum(
            np.abs(np.vdot(g[k], W_val[j])) ** 2
            for j in range(K) if j != k
        )
        gamma[k] = desired / (interference + sigma2)
    return gamma


# ==========================================================
# QUADRATIC TRANSFORM  (Shen--Yu Eq. 58, scalar reduction)
# ==========================================================
def update_y(W_val, g, gamma, sigma2):
    """Update the quadratic-transform variables using signal and total received power."""
    K = len(W_val)
    y = np.zeros(K, dtype=complex)
    for k in range(K):
        desired = np.vdot(g[k], W_val[k])          # g_k^H w_k  (no conj)
        Bk = sum(
            np.abs(np.vdot(g[k], W_val[j])) ** 2 for j in range(K)
        ) + sigma2
        y[k] = np.sqrt(1.0 + gamma[k]) * desired / Bk
    return y


# ==========================================================
# CONVEX SUBPROBLEM  (Shen--Yu Eq. 58 objective, scalar form)
# ==========================================================
def solve_convex_problem(gamma, y, g, sigma2, P_max, R_min, N, K):
    """Optimize beamformers for fixed auxiliaries under power and minimum-rate limits."""
    W = [cp.Variable((N, 1), complex=True) for _ in range(K)]

    constraints = [
        sum(cp.square(cp.norm(W[j], 2)) for j in range(K)) <= P_max
    ]

    objective_terms = []
    for k in range(K):
        gkH_Wk = (g[k].conj().T @ W[k])[0, 0]      # g_k^H w_k
        Bk = sigma2 + sum(
            cp.square(cp.abs(g[k].conj().T @ W[j])) for j in range(K)
        )
        # Eq. (58): 2 sqrt(1+gamma_k) Re{ y_k^H (g_k^H w_k) } - |y_k|^2 B_k
        term = (
            2.0 * np.sqrt(1.0 + gamma[k]) * cp.real(np.conj(y[k]) * gkH_Wk)
            - (np.abs(y[k]) ** 2) * Bk
        )
        objective_terms.append(term)

        # Rate SOC (same as SOCP file)
        interference_terms = [
            g[k].conj().T @ W[j] for j in range(K) if j != k
        ]
        noise_vec = np.array([[np.sqrt(sigma2)]], dtype=complex)
        interference_and_noise = cp.norm(
            cp.hstack(interference_terms + [noise_vec]), 2
        )
        minimum_signal = np.sqrt(2.0 ** R_min[k] - 1.0)
        constraints.append(
            minimum_signal * interference_and_noise <= cp.real(gkH_Wk)
        )

    problem = cp.Problem(cp.Maximize(sum(objective_terms)), constraints)

    solved = False
    for solver, opts in [
        (cp.CLARABEL, dict(tol_gap_abs=1e-5, tol_gap_rel=1e-5, tol_feas=1e-5)),
        (cp.CLARABEL, dict(tol_gap_abs=1e-7, tol_gap_rel=1e-7, tol_feas=1e-7)),
        (cp.SCS, dict(eps_abs=1e-5, eps_rel=1e-5, max_iters=200000)),
    ]:
        try:
            problem.solve(solver=solver, verbose=False, **opts)
        except Exception:
            continue
        if problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            solved = True
            break

    if not solved:
        raise RuntimeError(f"Convex subproblem failed with status: {problem.status}")

    return [W[k].value for k in range(K)]


# ==========================================================
# MAIN LOOP  (Closed-Form FP, Shen--Yu Sec. C)
# ==========================================================
def main_algorithm_loop(
    parameters=None,
    *,
    M=2, N=2, K=2, P_max=1.0, sigma2=0.1,
    R_min_val=0.3, max_iterations=100, epsilon=1e-4,
    seed=55, verbose=True, plot=False, show_plot=True,
    g=None,
):
    """Iterate the Shen-Yu FP updates and return the final feasible beamformers."""
    if parameters is not None:
        M = parameters["M"]
        N = parameters["N"]
        K = parameters["K"]
        P_max = parameters["P_max"]
        sigma2 = parameters["sigma2"]
        R_min_val = parameters["R_min_val"]
        max_iterations = parameters["max_iterations"]
        epsilon = parameters["epsilon"]
        seed = parameters["seed"]        # <-- wired from parameters

    if g is None:
        h, F_0, g = initialize_system(M, N, K, P_max, seed)
    else:
        h, F_0 = None, None

    R_min = np.full(K, R_min_val)

    W_val = mrt_init_from_g(g, K, P_max)

    previous_sum_rate, _ = compute_true_sum_rate(W_val, g, sigma2)
    rate_history = []
    feasibility_history = []
    accepted_history = []
    iteration_times = []
    feasibility_tolerance = 1e-5

    if verbose:
        print(f"\nInitial sum rate: {previous_sum_rate:.4f} bits/s/Hz")
        print(f"{'Iter':<5} | {'Sum-Rate (bps/Hz)':<20}")
        print("-" * 28)

    for iteration in range(max_iterations):
        iteration_start = time.perf_counter()

        # Step 1: LDT auxiliary  (Eq. 57)
        gamma = update_gamma(W_val, g, sigma2)
        # Step 2: QD auxiliary   (Eq. 58 fixed point, scalar reduction)
        y = update_y(W_val, g, gamma, sigma2)
        # Step 3: convex W-update (Eq. 58 objective)
        try:
            candidate_W = solve_convex_problem(
                gamma, y, g, sigma2, P_max, R_min, N, K
            )
        except RuntimeError as error:
            feasibility_history.append(0)
            accepted_history.append(0)
            iteration_times.append(time.perf_counter() - iteration_start)
            if verbose:
                print(f"Solver failed at iteration {iteration + 1}: {error}")
            continue

        has_candidate = all(
            w is not None and np.all(np.isfinite(w)) for w in candidate_W
        )
        if has_candidate:
            sum_rate, rates = compute_true_sum_rate(candidate_W, g, sigma2)
        else:
            sum_rate = float("nan")
            rates = np.full(K, np.nan)
        feasible = (
            has_candidate
            and np.all(np.isfinite(rates))
            and np.all(rates + feasibility_tolerance >= R_min)
        )
        feasibility_history.append(int(feasible))
        iteration_times.append(time.perf_counter() - iteration_start)
        if not feasible:
            accepted_history.append(0)
            if verbose:
                print(
                    f"R_min constraints not met at iteration {iteration + 1}; "
                    f"achieved rates: {rates}"
                )
            continue

        if rate_history and sum_rate < rate_history[-1]:
            accepted_history.append(0)
            if verbose:
                print(
                    f"Rejecting iteration {iteration + 1}: true sum rate "
                    f"decreased from {rate_history[-1]:.6f} to {sum_rate:.6f}."
                )
            break

        accepted_history.append(1)
        W_val = candidate_W
        rate_history.append(sum_rate)
        if verbose:
            print(f"{iteration + 1:<5} | {sum_rate:<20.4f}")

        sum_rate_change = abs(sum_rate - previous_sum_rate)
        if sum_rate_change < epsilon:
            break
        previous_sum_rate = sum_rate

    if verbose and iteration_times:
        avg_t = sum(iteration_times) / len(iteration_times)
        print(f"\nAverage iteration time: {avg_t:.4f} s "
              f"({len(iteration_times)} iterations)")

    if plot:
        if rate_history:
            plt.figure(figsize=(8, 5))
            plt.plot(range(1, len(rate_history) + 1), rate_history,
                     marker="o", linestyle="-", color="g", linewidth=2)
            plt.title("Convergence of Lagrangian Dual Transform Algorithm", fontsize=14)
            plt.xlabel("Iteration Number")
            plt.ylabel("Sum Rate (bps/Hz)")
            plt.grid(True, linestyle="--", alpha=0.7)
            plt.xticks(range(1, len(rate_history) + 1))
            plt.tight_layout()

        if feasibility_history:
            steps = range(1, len(feasibility_history) + 1)
            plt.figure(figsize=(8, 4))
            plt.step(steps, feasibility_history, where="mid", marker="o")
            plt.title("Lagrangian R_min Feasibility by Iteration")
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
        "iterations": len(feasibility_history),
        "g": g,
        "h": h,
        "F_0": F_0,
    }