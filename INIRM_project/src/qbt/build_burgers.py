# build the burger space discretized system 

import jax.numpy as jnp

def build_burgers(n,nu=0.1,input_zone=(0.1, 0.2), sensor_zone=(0.7, 0.8)):

    h = 1.0 / (n + 1)
    xi = jnp.linspace(h, 1.0 - h, n)
    main = -2.0 * jnp.ones(n)
    off = jnp.ones(n - 1)
    D2 = (jnp.diag(main) + jnp.diag(off, 1) + jnp.diag(off, -1)) / h**2
    A = nu * D2

    D1=(jnp.diag(off, 1)+jnp.diag(-off, -1))/(2*h)

    in_mask = (xi >= input_zone[0]) & (xi <= input_zone[1])
    B = in_mask.astype(jnp.float64)[:, None]

    out_mask = (xi >= sensor_zone[0]) & (xi <= sensor_zone[1])
    C = (out_mask / out_mask.sum()).astype(jnp.float64)[None, :]

    return A,B,C,D1,xi

def H_apply(a, b,D1):
    return  a * (D1 @ b) 
