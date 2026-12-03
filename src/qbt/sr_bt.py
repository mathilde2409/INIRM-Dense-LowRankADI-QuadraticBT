""" Goal: Build the ROM from the solution of the Lyap. equations
These steps must hold for the dense solve AND the ADI. Hence, we don't take P and O as arguments 
(as in ADI they're not available) but directly R, L (P ≈ R R^T, O ≈ L L^T) from the Cholesky decomposition
We create a separate function for the Cholesky decomposition.
"""

from typing import NamedTuple
import jax.numpy as jnp


class BTResult(NamedTuple):
    sigma: jnp.ndarray  # (r,)   toutes les valeurs singulières de Hankel, décroissantes
    Vk: jnp.ndarray     # (n, k) projecteur à droite
    Wk: jnp.ndarray     # (k, n) projecteur à gauche, Wk Vk = I_k
    Ak: jnp.ndarray     # (k, k) = Wk A Vk
    Bk: jnp.ndarray     # (k, m) = Wk B
    Ck: jnp.ndarray     # (p, k) = C Vk


def psd_factor(P, rtol=1e-14):
    # Factorization of the Grammians as P = RR^T
    # We can't use Cholesky bc the eigenvalues of P decrease too fast. We use the Crout alernative
    eig, U = jnp.linalg.eigh(P)
    eig, U = eig[::-1], U[:, ::-1] # reorders the eigenv. in decreasing order
    keep = eig > rtol * eig[0]      # boolean of the same size as eig with true/false
    return U[:, keep] * jnp.sqrt(eig[keep])

# function building the ROM following the steps seen in class
def sr_bt(A, B, C, R, L, k):
    U, s, V_t = jnp.linalg.svd(L.T@R, full_matrices = False)
    S_inv_sqrt = jnp.diag(s[:k] ** (-1 / 2))
    Vk = R @ V_t[:k,:].T @ (S_inv_sqrt)       # k 1st columns of T
    Wk = S_inv_sqrt @ U[:,:k].T @ L.T         # K first rows of T^(-1)
    if k > len(s):
        raise ValueError("k exceeds the available balancing rank")#for debugging purposes
    Ak = Wk @ A @ Vk
    Bk = Wk @ B
    Ck = C @ Vk    

    return BTResult(sigma=s, Vk=Vk, Wk=Wk, Ak=Ak, Bk=Bk, Ck=Ck)

