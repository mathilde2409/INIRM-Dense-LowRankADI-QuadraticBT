import numpy as np
from scipy.integrate import solve_ivp
import jax.numpy as jnp
from qbt.build_burgers import *
import matplotlib.pyplot as plt

def simulate_fom(A, B, C, D1, w, t_eval):

    n = A.shape[0]
    # Initial condition
    x0 = np.zeros(n)

    # Full-order dynamics
    def rhs(t, x):
        return (A @ x+ H_apply(x, x, D1)+ B[:, 0] * w(t))

    # Solve the nonlinear ODE
    sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]),x0,t_eval=t_eval,method="BDF",rtol=1e-8,atol=1e-10)

    if not sol.success:
        raise RuntimeError(sol.message)

    # Compute the output
    y = C @ sol.y

    return {"t": sol.t, "x": sol.y,"y": y}


def simulate_rom(rom, w, t_eval):

    k = rom.Ak.shape[0]

    # Initial condition
    xr0 = np.zeros(k)

    # Reduced-order dynamics
    def rhs(t, xr):
        return (rom.Ak @ xr+ rom.Hk @ jnp.kron(xr, xr)+ rom.Bk[:, 0] * w(t))

    sol = solve_ivp(rhs,(t_eval[0], t_eval[-1]),xr0,t_eval=t_eval,method="BDF",rtol=1e-8,atol=1e-10)

    if not sol.success:
        raise RuntimeError(sol.message)

    y = rom.Ck @ sol.y

    return {"t": sol.t, "x": sol.y,"y": y }



