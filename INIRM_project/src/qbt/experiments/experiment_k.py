import jax
jax.config.update("jax_enable_x64", True)

import numpy as np
import matplotlib.pyplot as plt
from qbt.build_burgers import build_burgers
from qbt.gramians_quad_comp import *
from qbt.ROM_quad import *
from qbt.simulate_burgers import simulate_fom, simulate_rom
from pathlib import Path

PLOTS_DIR = Path(__file__).resolve().parent / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
# 1. Parameters

"in this experimenett we will compare the relative output error of the ROMs obtained with low-rank and dense quadratic BT for different values of k"
"and also plot the output trajectories of the FOM and the ROMs for different values of k( not sure it is useful)"

n = 150
nu = 0.1
J = 10
tol_adi = 1e-8
tol_comp = 1e-12

k_values = [1, 2, 3, 4, 5, 8, 10, 15, 20,25]

t_eval = np.linspace(0, 5, 501)

def w(t):
    return 0.1

#  Build the full-order model
A, B, C, D1, xi = build_burgers(n, nu=nu)


# 3. Compute the quadratic Gramians
eig_min, eig_max = laplacian_eig_bounds(n, nu)
shifts = log_shifts(eig_min, eig_max, J)

results_lr = gramians_quad_comp( A, B, C, D1, shifts, tol_adi, tol_comp)
R = results_lr["R"]
S = results_lr["S"]

results_dense = gramians_quad_dens(A, B, C, D1)
P = results_dense["P"]
Q = results_dense["Q"]
R_dense = psd_factor(P)
S_dense = psd_factor(Q)

# Check the accuracy of the compressed LR-ADI
print("Relative error P:",relative_error(R @ R.T, P))
print("Relative error Q:",relative_error(S @ S.T, Q))

# 4. Simulate the FOM
fom_sol = simulate_fom(A, B, C, D1, w, t_eval)

# 5. Simulate the ROM for different values of k
errors_lr = []
errors_dense = []

plt.figure(figsize=(8, 5))
plt.plot(t_eval, fom_sol["y"].flatten(),label="FOM", color="black", linewidth=2)
for k in k_values:
    # Low-rank ROM
    rom_lr = build_rom(A, B, C, R, S, D1, k)
    sol_lr = simulate_rom(rom_lr, w, t_eval)

    # Dense ROM
    rom_dense = build_rom(A, B, C, R_dense, S_dense, D1, k)
    sol_dense = simulate_rom(rom_dense, w, t_eval)

    error_lr = relative_error(sol_lr["y"], fom_sol["y"])
    error_dense = relative_error(sol_dense["y"], fom_sol["y"])

    errors_lr.append(float(error_lr))
    errors_dense.append(float(error_dense))

    print(f"k = {k:2d}, LR = {error_lr:.4e}, Dense = {error_dense:.4e}")
    plt.plot(t_eval, sol_lr["y"].flatten(),"--", label=f"ROM (k={k})")

#FOM vs ROM output trajectories
plt.xlabel("Time")
plt.ylabel("Output")
plt.title("FOM and ROM output trajectories")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig(PLOTS_DIR / "output_trajectories.png", dpi=300)
plt.close()


#dense vs low rank relative error plot
plt.figure(figsize=(8, 5))
plt.semilogy(k_values, errors_lr,"o-", label="Low-rank Quadratic BT")
plt.semilogy(k_values, errors_dense, "s--", label="Dense Quadratic BT")
plt.xlabel("Reduced dimension k")
plt.ylabel("Relative output error")
plt.title("Influence of the reduced dimension")
plt.xticks(k_values)
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "relative_output_error.png", dpi=300)
plt.close()