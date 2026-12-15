import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from qbt.build_burgers import build_burgers
from qbt.lr_adi import laplacian_eig_bounds, log_shifts
from qbt.ROM_quad import build_rom
from qbt.sr_bt import psd_factor
from qbt.simulate_burgers import simulate_fom, simulate_rom
from qbt.gramians_quad_comp import *


PLOTS_DIR = Path(__file__).resolve().parent / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# 1. Parameters

n = 150
nu = 0.1
J = 10
k_values = [1, 2, 3, 4, 5, 8, 10, 15, 20, 25]
t_eval = np.linspace(0, 5, 501)

def w(t):
    return 0.1

# Tolerance configurations

tolerances = [
    (1e-8, 1e-8),
    (1e-10, 1e-8),
    (1e-8, 1e-10),
    (1e-10, 1e-10),
    (1e-8, 1e-12),
    (1e-10, 1e-12)
]


# 3. Build and simulate the FOM

A, B, C, D1, xi = build_burgers(n, nu=nu)

fom_sol = simulate_fom(A, B, C, D1, w, t_eval)

eig_min, eig_max = laplacian_eig_bounds(n, nu)
shifts = log_shifts(eig_min, eig_max, J)


# Compute the dense reference
results_dense = gramians_quad_dens(A, B, C, D1)
R_dense = psd_factor(results_dense["P"])
S_dense = psd_factor(results_dense["Q"])
sigma_dense = jnp.linalg.svd(S_dense.T @ R_dense, compute_uv=False)

errors_dense = []
k_dense = []

for k in k_values:
    if k > len(sigma_dense):
        continue
    rom_dense = build_rom(A, B, C, R_dense, S_dense, D1, k)
    sol_dense = simulate_rom(rom_dense, w, t_eval)
    error = relative_error(sol_dense["y"], fom_sol["y"])
    errors_dense.append(float(error))
    k_dense.append(k)


#  Low-rank experiments

results = {}

for tol, tol_comp in tolerances:

    print(f"\nADI tol = {tol}, compression tol = {tol_comp}")
    results_lr = gramians_quad_comp(A, B, C, D1, shifts, tol, tol_comp)
    R = results_lr["R"]
    S = results_lr["S"]
    sigma = jnp.linalg.svd(S.T @ R, compute_uv=False)

    errors = []
    valid_k = []
    for k in k_values:
        if k > len(sigma):
            print(f"Skipping k = {k}: insufficient rank")
            continue
        rom = build_rom(A, B, C, R, S, D1, k)
        rom_sol = simulate_rom(rom, w, t_eval)

        error = relative_error(rom_sol["y"], fom_sol["y"] )
        errors.append(float(error))
        valid_k.append(k)
        print(f"k = {k:2d}, error = {error:.4e}")

    results[(tol, tol_comp)] = {
        "k": valid_k,
        "errors": errors,
        "sigma": sigma,
        "rank_R": R.shape[1],
        "rank_S": S.shape[1]
    }


# 6. Plot relative output errors

plt.figure(figsize=(9, 6))

plt.semilogy(k_dense, errors_dense,"k--", linewidth=2, label="Dense reference")

for (tol, tol_comp), res in results.items():
    plt.semilogy(res["k"], res["errors"], "o-",label=f"ADI={tol:.0e}, comp={tol_comp:.0e}")

plt.xlabel("Reduced dimension k")
plt.ylabel("Relative output error")
plt.title("Influence of ADI and compression tolerances")
plt.xticks(k_values)
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "tolerances_output_error.png", dpi=300)
plt.close()


# Plot balancing singular values

plt.figure(figsize=(9, 6))

plt.semilogy(np.arange(1, len(sigma_dense) + 1),sigma_dense, linewidth=2, label="Dense reference")

for (tol, tol_comp), res in results.items():
    sigma = res["sigma"]
    plt.semilogy(np.arange(1, len(sigma) + 1),sigma,label=f"ADI={tol:.0e}, comp={tol_comp:.0e}")

plt.xlabel("Index")
plt.ylabel("Balancing singular values")
plt.title("Influence of tolerances on the balancing spectrum")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "tolerances_singular_values.png", dpi=300)
plt.close()


