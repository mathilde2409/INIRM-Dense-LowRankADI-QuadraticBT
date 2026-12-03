import jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from qbt.build_burgers import build_burgers
from qbt.gramians_quad import *
from qbt.lr_adi import laplacian_eig_bounds, log_shifts
from qbt.ROM_quad import build_rom
from qbt.simulate_burgers import simulate_fom, simulate_rom

PLOTS_DIR = Path(__file__).resolve().parent / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

"""experiment to to compare the linear and quadratic balanced truncation for the Burgers equation """

# Parameters
n = 150
nu = 0.1
J = 10

tol = 1e-10
tol_comp = 1e-12

k_values = [1, 2, 3, 4, 5, 8, 10]

t_eval = np.linspace(0, 5, 501)

def w(t):
    return 0.1


# Build and simulate the FOM

A, B, C, D1, xi = build_burgers(n, nu=nu)
fom_sol = simulate_fom(A, B, C, D1, w, t_eval)

# Compute the Gramian factors

eig_min, eig_max = laplacian_eig_bounds(n, nu)
shifts = log_shifts(eig_min, eig_max, J)

results = gramians_quad(A, B, C, D1, shifts, tol, tol_comp)

# Linear Gramian factors
R1 = results["R1"]
S1 = results["S1"]

# Quadratic Gramian factors
R = results["R"]
S = results["S"]

# Compute balancing singular values

sigma_lin = jnp.linalg.svd(S1.T @ R1, compute_uv=False)
sigma_quad = jnp.linalg.svd(S.T @ R, compute_uv=False)

# Compare linear and quadratic BT

errors_lin = []
errors_quad = []
valid_k = []

for k in k_values:
    if k > min(len(sigma_lin), len(sigma_quad)):
        print(f"Skipping k={k}: insufficient rank")
        continue

    # ROM based on linear Gramians
    rom_lin = build_rom(A, B, C, R1, S1, D1, k)

    # ROM based on quadratic Gramians
    rom_quad = build_rom(A, B, C, R, S, D1, k)

    # Simulate both quadratic ROMs
    sol_lin = simulate_rom(rom_lin, w, t_eval)
    sol_quad = simulate_rom(rom_quad, w, t_eval)

    # Relative output errors
    error_lin = relative_error(sol_lin["y"], fom_sol["y"])

    error_quad = relative_error(sol_quad["y"], fom_sol["y"])

    errors_lin.append(float(error_lin))
    errors_quad.append(float(error_quad))
    valid_k.append(k)

    print(f"k = {k:2d}")
    print(f"Linear BT error:    {error_lin:.4e}")
    print(f"Quadratic BT error: {error_quad:.4e}")
    print()


# Plot relative output errors

plt.figure(figsize=(9, 6))
plt.semilogy(valid_k,errors_lin,"o-",linewidth=2,label="Linear-Gramian BT")

plt.semilogy(valid_k, errors_quad,"s--",linewidth=2,label="Quadratic-Gramian BT")

plt.xlabel("Reduced dimension k")
plt.ylabel("Relative output error")
plt.title("Linear vs quadratic balanced truncation")
plt.xticks(k_values)
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()

plt.savefig(PLOTS_DIR / "linear_vs_quadratic_error.png",dpi=300)
plt.close()