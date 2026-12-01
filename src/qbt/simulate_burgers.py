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


def simulate_rom(Ar, Br, Cr, Hr, w, t_eval):

    r = Ar.shape[0]

    # Initial condition
    xr0 = np.zeros(r)

    # Reduced-order dynamics
    def rhs(t, xr):
        return (
            Ar @ xr
            + Hr @ jnp.kron(xr, xr)
            + Br[:, 0] * w(t)
        )

    sol = solve_ivp(rhs,(t_eval[0], t_eval[-1]),xr0,t_eval=t_eval,method="BDF",rtol=1e-8,atol=1e-10)

    if not sol.success:
        raise RuntimeError(sol.message)

    y = Cr @ sol.y

    return {"t": sol.t, "x": sol.y,"y": y }


#test
n = 50
A, B, C, D1, xi = build_burgers(n)

def w(t):
    return 0.1


t_eval = np.linspace(0.0, 5.0, 200)
u0 = np.zeros(n)

