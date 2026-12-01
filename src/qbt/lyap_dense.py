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

# Functions that fully solves the Lyapunov equations for a SYMMETRIC A (which we will have in our case) (cost O(n^3))
# For non-sym A, we need a second call of eigh on A^T for the observability gramian
def lyap_dense(A, B, C):
    assert jnp.allclose(A, A.T), "lyap_dense suppose A symétrique"
    eig, Q = jnp.linalg.eigh(A)                
    denom = eig[:, None] + eig[None, :]        
    Bt, Ct = Q.T @ B, Q.T @ C.T                
    P = Q @ (-(Bt @ Bt.T) / denom) @ Q.T
    O = Q @ (-(Ct @ Ct.T) / denom) @ Q.T

    # P and O are symmetric in the theory. To ensure we have that, we delete the asymetry that might come from the round offs.
    return 0.5 * (P + P.T), 0.5 * (O + O.T)

#more general case, to be able to solve the dense quadratic system 
def solve_lyap_dense(A, F):
    # Solve A X + X A.T + F = 0
    # Assuming A is symmetric

    eig, U = jnp.linalg.eigh(A)
    denom = eig[:, None] + eig[None, :]
    Ft = U.T @ F @ U
    X = U @ (-Ft / denom) @ U.T
    return 0.5 * (X + X.T)
    

