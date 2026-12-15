# commpressed LR-ADI algo  
import jax.numpy as jnp
from jax.lax.linalg import tridiagonal_solve


def lr_adi_compressed(dl, d, du, G, shifts, tol=1e-10, tol_comp=1e-12, max_iter=200):
    from qbt.gramians_quad import compress_factor

    # fct to calculate (A+pI)^(-1)Y
    def solve(p, Y):
        return tridiagonal_solve(dl, d + p, du, Y)

    # fct to calculate (A-pI)(A+pI)^(-1)Y = Y-2p(A+pI)^(-1)Y
    def filt(p, Y):
        return Y - 2*p*solve(p, Y)

    # Create Z_l, with l*m colonnes
    Z = jnp.sqrt(-2*shifts[0]) * solve(shifts[0], G)
    for p in shifts[1:]:
        Z = jnp.hstack([filt(p, Z), jnp.sqrt(-2*p)*solve(p, G)])

    W = Z                       
    norm2 = jnp.sum(Z**2)       
    Z = compress_factor(Z, tol_comp)          # COMPRESSION n°1

    for k in range(max_iter):
        # build W := M W
        for p in shifts:
            W = filt(p, W)

        # COMPRESSION n°2 : Z := compress([Z, W])
        Z = compress_factor(jnp.hstack([Z, W]), tol_comp)

        norm2 = norm2 + jnp.sum(W**2)
        if jnp.sqrt(jnp.sum(W**2) / norm2) < tol:
            break
    return Z
