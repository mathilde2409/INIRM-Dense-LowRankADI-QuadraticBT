"""Goal: solve the two Lyapunov equation:
    A P + P A^T + B B^T = 0      (controlability)
    A^T O + O A + C^T C = 0      (observability)
"""

import jax.numpy as jnp
import jax.scipy.linalg as jsl

# Function that computes the residual for the controlability or observability grammian
# ||A X + X A^T + F F^T||_F / ||F F^T||_F (useful to look at the ADI performance) 

def lyap_residual(A, X, F, transpose=False):    
    #If transpose = true: The residual is calculated with A^T instead of A 
    # -> to get the res for the obs Gram, call it with A and F=C^T
    M = A.T if transpose else A
    FFt = F @ F.T
    return jnp.linalg.norm(M @ X + X @ M.T + FFt) / jnp.linalg.norm(FFt)

# Functions that fully solves the Lyapunov equations: cost O(n^3)

def lyap_dense(A, B, C):
    eig, Q = jnp.linalg.eigh(A)                # A = Q diag(eig) Q^T
    denom = eig[:, None] + eig[None, :]        # matrice des (lam_i + lam_j)
    Bt, Ct = Q.T @ B, Q.T @ C.T                # B et C^T dans la base propre de A
    P = Q @ (-(Bt @ Bt.T) / denom) @ Q.T
    O = Q @ (-(Ct @ Ct.T) / denom) @ Q.T

    # P and O are symmetric in the theory. To ensure we have that, we delete the asymetry that might come from the round offs.
    return 0.5 * (P + P.T), 0.5 * (O + O.T)
    

