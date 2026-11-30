
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from qbt.build_burgers import build_burgers
from qbt.gramians_quad import gramians_quad
from qbt.lr_adi import laplacian_eig_bounds, log_shifts


# Parameters
n = 100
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
R, S = gramians_quad(A, B, C, D1, shifts, tol)


