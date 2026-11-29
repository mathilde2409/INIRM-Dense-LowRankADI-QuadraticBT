import numpy as np
from scipy.integrate import solve_ivp
import jax.numpy as jnp
from qbt.build_burgers import *
import matplotlib.pyplot as plt

n = 50
A, B, C, D1, xi = build_burgers(n)

def w(t):
    return 0.1

def rhs(t, u):
    u_jax = jnp.asarray(u)
    du = A @ u_jax + H_apply(u_jax, u_jax, D1) + B[:, 0] * w(t)
    return np.asarray(du)

t_eval = np.linspace(0.0, 5.0, 200)
u0 = np.zeros(n)

sol = solve_ivp(rhs,t_span=(t_eval[0], t_eval[-1]),y0=u0,t_eval=t_eval,method="BDF")

y = np.asarray(C @ jnp.asarray(sol.y)).ravel()
print(sol.success, sol.message)
print("the output is :"+str(y))

#some plot to better see whta happen 
plt.plot(sol.t, y)
plt.xlabel("Time")
plt.ylabel("Sensor output y(t)")
plt.grid(True)
plt.show()

plt.plot(xi, sol.y[:, -1])
plt.xlabel("Position ξ")
plt.ylabel("u(ξ, t=5)")
plt.grid(True)
plt.show()