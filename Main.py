"""Run both beamforming solvers on shared channels and compare their results."""

import numpy as np
import matplotlib.pyplot as plt
import SOCP_V2 as socp
import Lagrangian as lg

# Ask once for all parameters
parameters = socp.ask_user_for_parameters()

# Generate the channels once so both methods solve the exact same problem
_, _, g, _ = socp.initialize_system(
    parameters["M"], parameters["N"], parameters["K"],
    parameters["P_max"], seed=parameters["seed"],
)

# ---- SOCP run ----
socp_result = socp.solve_socp(parameters, g=g, seed=parameters["seed"],
                              soft_rate=False, verbose=True, plot=False,
                              show_plot=False)

# ---- Lagrangian Dual Transform run ----
lg_result = lg.main_algorithm_loop(parameters, g=g, verbose=True, plot=False,
                                   show_plot=False)

# ---- Plot rates, iteration status, and final beamforming matrices ----
fig, axes = plt.subplots(3, 2, figsize=(13, 11))
fig.suptitle("SOCP and Lagrangian Results")

# Plot the true sum rate recorded after each accepted iteration.
rate_plots = [
    (axes[0, 0], socp_result, "SOCP Rate Convergence", "b"),
    (axes[0, 1], lg_result, "Lagrangian Rate Convergence", "g"),
]
for ax, result, title, color in rate_plots:
    rates = result["rate_history"]
    ax.set_title(title)
    ax.set_xlabel("Iteration Number")
    ax.set_ylabel("Sum Rate (bps/Hz)")
    if rates:
        ax.plot(range(1, len(rates) + 1), rates, marker="o", color=color)
        ax.set_xticks(range(1, len(rates) + 1))
    else:
        ax.text(0.5, 0.5, "No rate history available",
                ha="center", va="center", transform=ax.transAxes)
    ax.grid(True, linestyle="--", alpha=0.7)

# Show whether each attempted iteration was accepted by its solver.
acceptance_plots = [
    (axes[1, 0], socp_result, "SOCP Iteration Status"),
    (axes[1, 1], lg_result, "Lagrangian Iteration Status"),
]
for ax, result, title in acceptance_plots:
    accepted = result["accepted_history"]
    ax.set_title(title)
    ax.set_xlabel("Iteration Number")
    ax.set_ylabel("Accepted (1 = yes, 0 = no)")
    ax.set_yticks([0, 1])
    ax.set_ylim(-0.1, 1.1)
    if accepted:
        steps = range(1, len(accepted) + 1)
        ax.step(steps, accepted, where="mid", marker="o")
        ax.set_xticks(list(steps))
    else:
        ax.text(0.5, 0.5, "No iteration status available",
                ha="center", va="center", transform=ax.transAxes)
    ax.grid(True, linestyle="--", alpha=0.7)

# Color encodes magnitude; cell labels preserve the complex matrix values.
matrix_plots = [
    (axes[2, 0], socp_result, "SOCP"),
    (axes[2, 1], lg_result, "Lagrangian"),
]
for ax, result, method in matrix_plots:
    ax.set_title(f"{method} Final Beamforming Matrix")
    if not result["rate_history"]:
        ax.text(0.5, 0.5, "No feasible final matrix",
                ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        continue

    matrix = result["W_matrix"]
    image = ax.imshow(np.abs(matrix), cmap="viridis", aspect="auto")
    ax.set_xlabel("User")
    ax.set_ylabel("RF chain")
    ax.set_xticks(range(matrix.shape[1]))
    ax.set_xticklabels(range(1, matrix.shape[1] + 1))
    ax.set_yticks(range(matrix.shape[0]))
    ax.set_yticklabels(range(1, matrix.shape[0] + 1))
    fig.colorbar(image, ax=ax, label="Magnitude |W|")

    annotation_size = max(5, min(9, 24 / max(matrix.shape)))
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            ax.text(
                column, row, f"{value.real:.2f}{value.imag:+.2f}j",
                ha="center", va="center", fontsize=annotation_size,
                color="white",
            )

fig.tight_layout(rect=[0, 0, 1, 0.96])

# ---- Print and display the algorithm comparison ----
print("\n=== Comparison ===")
print(f"{'Metric':<35} | {'SOCP':<18} | {'Lagrangian':<18}")
print("-" * 75)

socp_iters = socp_result["iterations"]
lg_iters = lg_result["iterations"]

socp_final = (
    socp_result["rate_history"][-1]
    if socp_result["rate_history"] else float("nan")
)
lg_final = (
    lg_result["rate_history"][-1]
    if lg_result["rate_history"] else float("nan")
)

socp_times = socp_result.get("iteration_times", [])
lg_times = lg_result.get("iteration_times", [])

socp_avg_t = sum(socp_times) / len(socp_times) if socp_times else float("nan")
lg_avg_t = sum(lg_times) / len(lg_times) if lg_times else float("nan")

print(f"{'Final sum rate (bps/Hz)':<35} | {socp_final:<18.4f} | {lg_final:<18.4f}")
print(f"{'Iterations':<35} | {socp_iters:<18} | {lg_iters:<18}")
print(f"{'Avg time per iteration (s)':<35} | {socp_avg_t:<18.4f} | {lg_avg_t:<18.4f}")

# Prepare performance metrics and shared simulation settings for the GUI table.
comparison_rows = [
    ["Final sum rate (bps/Hz)", f"{socp_final:.4f}", f"{lg_final:.4f}"],
    ["Iterations", str(socp_iters), str(lg_iters)],
    ["Avg time per iteration (s)", f"{socp_avg_t:.4f}", f"{lg_avg_t:.4f}"],
]
parameter_rows = [
    ["Seed", str(parameters["seed"])],
    ["Physical antennas (M)", str(parameters["M"])],
    ["Users (K)", str(parameters["K"])],
    ["RF chains (N)", str(parameters["N"])],
    ["Minimum rate (R_min)", f'{parameters["R_min_val"]:g} bps/Hz'],
    ["Max transmit power (P_max)", f'{parameters["P_max"]:g}'],
]

fig, (comparison_ax, parameters_ax) = plt.subplots(
    1, 2, figsize=(13, 3.5), gridspec_kw={"width_ratios": [2, 1.4]}
)
comparison_ax.axis("off")
comparison_ax.table(
    cellText=comparison_rows,
    colLabels=["Metric", "SOCP", "Lagrangian"],
    cellLoc="center",
    colWidths=[0.5, 0.22, 0.28],
    loc="center",
)
comparison_ax.set_title("Algorithm Comparison")

parameters_ax.axis("off")
parameters_ax.table(
    cellText=parameter_rows,
    colLabels=["System Parameter", "Value"],
    cellLoc="center",
    colWidths=[0.68, 0.32],
    loc="center",
)
parameters_ax.set_title("System Parameters")
fig.tight_layout()

# ---- Print the final accepted beamforming matrices ----
np.set_printoptions(precision=4, suppress=True)

print("\n=== SOCP final beamforming matrix W (N x K) ===")
if socp_result["rate_history"]:
    print(socp_result["W_matrix"])
else:
    print("No feasible SOCP iterate was found.")

print("\n=== Lagrangian final beamforming matrix W (N x K) ===")
if lg_result["rate_history"]:
    print(lg_result["W_matrix"])
else:
    print("No feasible Lagrangian iterate was found.")

plt.show()