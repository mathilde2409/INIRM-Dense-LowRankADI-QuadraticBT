import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from qbt.build_burgers import build_burgers
from qbt.gramians_quad_comp import *
from qbt.lr_adi import laplacian_eig_bounds, log_shifts
from pathlib import Path
from qbt.sr_bt import *
PLOTS_DIR = Path(__file__).resolve().parent / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

"in this experiment we will compare the decay of the balancing singular values obtained with low-rank and dense quadratic BT for different values of k"

# Parameters
n = 150
nu = 0.1
J = 10
tol = 1e-8
tol_comp = 1e-12

# Build the full-order model
A, B, C, D1, xi = build_burgers(n, nu=nu)

# Compute the Gramians
eig_min, eig_max = laplacian_eig_bounds(n, nu)
shifts = log_shifts(eig_min, eig_max, J)

results_lr = gramians_quad_comp(A, B, C, D1, shifts, tol, tol_comp)
R = results_lr["R"]
S = results_lr["S"]
R1 = results_lr["R1"]
S1 = results_lr["S1"]

results_dense=gramians_quad_dens(A,B,C,D1)
P=results_dense["P"]
Q=results_dense["Q"]
# Factorization of the dense Gramians
R_dense = psd_factor(P)
S_dense = psd_factor(Q)

#compute balancing singular values for both quadratic and linear BT
sigma_quad = jnp.linalg.svd(S.T @ R, compute_uv=False)
sigma_lin = jnp.linalg.svd(S1.T @ R1, compute_uv=False)
sigma_dense = jnp.linalg.svd(S_dense.T @ R_dense, compute_uv=False)
plt.figure(figsize=(8, 5))
plt.semilogy(np.arange(1, len(sigma_quad) + 1),sigma_quad, label="Quadratic BT")
plt.semilogy(np.arange(1, len(sigma_lin) + 1), sigma_lin, label="Linear BT")
plt.xlabel("Index")
plt.ylabel("Balancing singular values")
plt.title("Decay of balancing singular values")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "singular_values_decay.png", dpi=300)
plt.close()

#plot low rank vs dense 
plt.figure(figsize=(8, 5))
plt.semilogy(np.arange(1, len(sigma_quad) + 1),sigma_quad, label="Low rank Quadratic BT")
plt.semilogy(np.arange(1, len(sigma_dense) + 1), sigma_dense, label="Dense Quadratic BT")
plt.xlabel("Index")
plt.ylabel("Balancing singular values")
plt.title("Decay of balancing singular values")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "singular_values_dense_vs_lr.png", dpi=300)
plt.close()