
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
R_lowrank, S_lowrank, R1= gramians_quad(A, B, C, D1, shifts, tol)

#compute dense Gramians factors 
PT,QT,P1=gramians_quad_dens(A,B,C,D1)

error_ADI=jnp.linalg.norm(P1-R1@R1.T,ord='fro')/jnp.linalg.norm(P1,ord='fro')
print("error from ADI for the reachability is:",error_ADI)
error_reachability=jnp.linalg.norm(PT-R_lowrank@R_lowrank.T,ord='fro')/jnp.linalg.norm(PT,ord='fro')
error_observability=jnp.linalg.norm(QT-S_lowrank@S_lowrank.T,ord='fro')/jnp.linalg.norm(QT,ord='fro')
print("error from low rank approx for the reachability is:",error_reachability)
print("error from low rank approx for the observability is:",error_observability)


