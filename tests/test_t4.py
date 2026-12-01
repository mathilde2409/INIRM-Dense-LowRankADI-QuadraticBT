
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from qbt.build_burgers import build_burgers
from qbt.gramians_quad import *
from qbt.lr_adi import *


# Parameters
n = 150
nu = 0.1
J = 10
tol = 1e-8

# Build the Burgers system
A, B, C, D1, xi = build_burgers(n, nu=nu)

# Compute ADI shifts
eig_min, eig_max = laplacian_eig_bounds(n, nu)
shifts = log_shifts(eig_min, eig_max, J)

print("Eigenvalue magnitude bounds:", eig_min, eig_max)
print("Shifts:", shifts)

# Compute truncated Gramian factors
results_lr= gramians_quad(A, B, C, D1, shifts, tol)

R = results_lr["R"]
S = results_lr["S"]
R1 = results_lr["R1"]
S1 = results_lr["S1"]
P1 = R1 @ R1.T
Q1 = S1 @ S1.T
PT = R @ R.T
QT = S @ S.T

#compute dense Gramians factors 
results_dense=gramians_quad_dens(A,B,C,D1)

#some error
# Relative errors
print("Error P1:", relative_error(P1, results_dense["P1"]))
print("Error Q1:", relative_error(Q1, results_dense["Q1"]))

print("Error PT:", relative_error(PT, results_dense["P"]))
print("Error QT:", relative_error(QT, results_dense["Q"]))

# Residuals
print("Residual P1:", lyap_residual(A, P1, B))
print("Residual Q1:", lyap_residual(A, Q1, C.T, transpose=True))

print("Residual PT:", lyap_residual(A, PT, results_lr["GP"]))

print("Residual QT:", lyap_residual(A, QT, results_lr["GQ"], transpose=True))