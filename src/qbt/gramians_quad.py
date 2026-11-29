import jax.numpy as jnp
from numpy import np
from qbt.build_burgers import *
from qbt.lr_adi import *


def H2_apply(a,b,D1):
    return -(D1.T@(a*b))#we need this for the observavility

def compute_KP(R1, D1, H_apply):
    KP = jax.vmap(jax.vmap(H_apply,in_axes=(None, 1, None),out_axes=1),in_axes=(1, None, None),out_axes=1 )(R1, R1, D1)
    #the inner vmap gave us (n,k_p)and the outer (n,kp,kp)
    return KP.reshape(R1.shape[0], -1)

def compute_KQ(R1, S1, D1, H2_apply):
    KQ = jax.vmap(jax.vmap( H2_apply, in_axes=(None, 1, None),out_axes=1 ),in_axes=(1, None, None),out_axes=1)(R1, S1, D1)
    return KQ.reshape(R1.shape[0], -1)

def gramians_quad(A,B,C,D1,shifts,tol): 
    #step1, solve the Lyapunov system using ADI algo
    R1=lr_adi(A,B,shifts,tol)
    S1=lr_adi(A.T,C.T,shifts,tol)

    #step 2, quadratic factors
    KP = compute_KP(R1, D1,H_apply)
    KQ = compute_KQ(R1, S1,D1, H2_apply)
    GP = np.column_stack([B, KP])
    GQ = np.column_stack([C.T, KQ])

    # Step 3: Truncated Gramian factors
    R = lr_adi(A, GP, shifts, tol)
    S = lr_adi(A.T, GQ, shifts, tol)
    return R,S
