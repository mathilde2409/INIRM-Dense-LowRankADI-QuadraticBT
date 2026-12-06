import jax.numpy as jnp
from qbt.build_burgers import *
from qbt.lr_adi import *
import jax 
from qbt.lyap_dense import *
from qbt.lr_adi_compressed import *


def H2_apply(a,b,D1):
    return -(D1.T @ (a * b))#we need this for the observavility 

def compute_KP(R1, D1, H_apply):
    KP = jax.vmap(jax.vmap(H_apply,in_axes=(None, 1, None),out_axes=1),in_axes=(1, None, None),out_axes=1 )(R1, R1, D1)
    #the inner vmap gave us (n,k_p)and the outer (n,kp,kp)
    return KP.reshape(R1.shape[0], -1)

def compute_KQ(R1, S1, D1, H2_apply):
    KQ = jax.vmap(jax.vmap( H2_apply, in_axes=(None, 1, None),out_axes=1 ),in_axes=(1, None, None),out_axes=1)(R1, S1, D1)
    return KQ.reshape(R1.shape[0], -1)

def compress_factor(Z, tol_comp=1e-8):
    U, s, Vt = jnp.linalg.svd(Z, full_matrices=False)
    total = jnp.sum(s**4)
    for r in range(1, len(s) + 1):
        error = jnp.sqrt(jnp.sum(s[r:]**4) / total)
        if error <= tol_comp:
            break
    return U[:, :r] * s[:r]

def compression_error(Z, Z_compressed):
    X = Z @ Z.T
    X_compressed = Z_compressed @ Z_compressed.T
    return ( jnp.linalg.norm(X - X_compressed, ord="fro")/jnp.linalg.norm(X, ord="fro") )


def relative_error(X, X_ref):
    return (jnp.linalg.norm(X - X_ref, ord="fro")/jnp.linalg.norm(X_ref, ord="fro"))


def gramians_quad_comp(A,B,C,D1,shifts,tol_adi, tol_comp=1e-8): 
    #step1, solve the Lyapunov system using ADI algo
    dl, d, du=tridiag_diagonals(A)
    dl_T, d_T, du_T = tridiag_diagonals(A.T)
    R1=lr_adi_compressed(dl,d,du,B,shifts,tol_adi,tol_comp)
    S1=lr_adi_compressed(dl_T,d_T,du_T,C.T,shifts,tol_adi,tol_comp)#since we apply to A.T
    print("R1 shape:", R1.shape)
    print("S1 shape:", S1.shape)

    #step 2, quadratic factors
    KP = compute_KP(R1, D1,H_apply)
    KQ = compute_KQ(R1, S1,D1, H2_apply)
    #print shape
    print("KP shape:", KP.shape)
    print("KQ shape:", KQ.shape)
    GP = jnp.column_stack([B, KP])
    GQ = jnp.column_stack([C.T, KQ])
    #print shape
    GP_compressed = compress_factor(GP, tol_comp)
    GQ_compressed = compress_factor(GQ, tol_comp)
    print("GP compressed shape:", GP_compressed.shape)
    print("GQ compressed shape:", GQ_compressed.shape)

    # Step 3: Truncated Gramian factors
    R = lr_adi_compressed(dl,d,du, GP_compressed, shifts, tol_adi,tol_comp)
    S = lr_adi_compressed(dl_T,d_T,du_T, GQ_compressed, shifts, tol_adi,tol_comp)#since we apply to A.T
   
    return {
        "R": R,
        "S": S,
        "R1": R1,
        "S1": S1,
        "GP": GP_compressed,
        "GQ": GQ_compressed
    }

def gramians_quad_dens(A,B,C,D1):
    #step 1
    P1, Q1 = lyap_dense(A, B, C)#since lyap_dense sol directly both 
    #step2
    FP = B @ B.T + P1 * (D1 @ P1 @ D1.T)
    FQ = C.T @ C + D1.T @ (P1 * Q1) @ D1
    #step3, truncated quadratic gramians
    P = solve_lyap_dense(A, FP)
    Q = solve_lyap_dense(A.T, FQ)
    return {
        "P": P,
        "Q": Q,
        "P1": P1,
        "Q1": Q1,
        "FP": FP,
        "FQ": FQ
    }