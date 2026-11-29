""" LR_ADI algo presented by penzl
we solve  A X + X A^T + G G^T = 0  without ever forming X:
we directly build Z (n x r) with X ≈ Z Z^T.
"""
import jax.numpy as jnp
from jax.lax.linalg import tridiagonal_solve

# We extract the three diagonals of A (will be useful to not work with the full matrix A)
def tridiag_diagonals(A):
    d = jnp.diag(A)
    dl = jnp.concatenate([jnp.zeros(1), jnp.diag(A, -1)])  # Size n 
    du = jnp.concatenate([jnp.diag(A, 1), jnp.zeros(1)])
    return dl, d, du

# To pick our shifts, we need the minimal and maximal eigenvalues of A (We find them using Toepliz)
def laplacian_eig_bounds(n, nu):
    h = 1.0 / (n + 1)
    j = jnp.array([1, n])
    eig = (4 * nu / h**2) * jnp.sin(j * jnp.pi * h / 2) ** 2
    return float(eig[0]), float(eig[1])


# We pick our shifts: as explained in the theory, we need to cover the spectra of A
def log_shifts(eig_min, eig_max, J):
    return -jnp.logspace(jnp.log10(eig_min), jnp.log10(eig_max), J)


# Low-rank ADI implementation 
def lr_adi(dl, d, du, G, shifts, tol=1e-10, max_iter=200):

    # We try to avoid multiplications by A
    # fct computing (A+pI)^(-1)Y
    def solve(p,Y):
        return tridiagonal_solve(dl, d + p, du, Y)

    # fct computing (A-pI)(A+pI)^(-1)Y = Y-2p(A+pI)^(-1)Y
    def filt(p,Y):
        return Y - 2*p*solve(p,Y)

    # Initialization:
    Z = jnp.sqrt(-2*shifts[0]) * solve(shifts[0],G)

    for p in shifts[1:]:
        Z = jnp.hstack([filt(p,Z), jnp.sqrt(-2*p)*solve(p,G)])

    blocks = [Z]
    W = Z
    norm2 = jnp.sum(Z**2)

    for k in range(max_iter):
        for p in shifts:
            W = filt(p,W)
        blocks.append(W)

        norm2 = norm2 + jnp.sum(W**2)

        if jnp.sqrt(jnp.sum(W ** 2) / norm2) < tol:
            break
    return jnp.hstack(blocks)





      