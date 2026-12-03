
import jax.numpy as jnp
from qbt.build_burgers import build_burgers
import jax
import numpy as np
from qbt.ROM_quad import *
from qbt.gramians_quad import *
from qbt.simulate_burgers import *

# Parameters
n = 150
k = 5
nu = 0.1
J = 10
tol = 1e-8

def w(t):
    return 0.1

#build FOM
A, B, C, D1, xi = build_burgers(n, nu=nu)

# Compute ADI shifts
eig_min, eig_max = laplacian_eig_bounds(n, nu)
shifts = log_shifts(eig_min, eig_max, J)

# Compute quadratic Gramians
results_lr = gramians_quad(A, B, C, D1, shifts, tol)

# Build ROM operators build_rom(A,B,C,R,S, D1, k)
rom = build_rom(A, B, C,results_lr["R"],results_lr["S"], D1, k)

#test to be sure wwe have correctly constructed the ROM
error_biorthogonality = jnp.linalg.norm(rom.Wk @ rom.Vk - jnp.eye(k),ord="fro")
print("Biorthogonality error:", error_biorthogonality)

t_eval = np.linspace(0.0, 5.0, 200)

#simulate FOM and ROM
fom_sol= simulate_fom(A, B, C, D1, w, t_eval)
rom_sol= simulate_rom(rom, w, t_eval)

#error
error = relative_error(rom_sol["y"], fom_sol["y"])
print("Relative output error:", error)

# Plot
plt.plot(t_eval, fom_sol["y"].flatten(),label="FOM")
plt.plot(t_eval, rom_sol["y"].flatten(),"--", label=f"ROM (k={k})")
plt.xlabel("Time")
plt.ylabel("Output")
plt.legend()
plt.grid()
plt.show()
