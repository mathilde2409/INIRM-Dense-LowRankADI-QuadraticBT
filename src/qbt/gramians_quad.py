import jax.numpy as jnp
from qbt.build_burgers import *
from qbt.lr_adi import *
import jax 
from qbt.lyap_dense import *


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


def gramians_quad(A,B,C,D1,shifts,tol, tol_comp=1e-8): 
    #step1, solve the Lyapunov system using ADI algo
    dl, d, du=tridiag_diagonals(A)
    dl_T, d_T, du_T = tridiag_diagonals(A.T)
    R1=lr_adi(dl,d,du,B,shifts,tol)
    S1=lr_adi(dl_T,d_T,du_T,C.T,shifts,tol)#since we apply to A.T
    print("R1 shape:", R1.shape)
    print("S1 shape:", S1.shape)
    #print shape
    R1_compressed=compress_factor(R1,tol_comp)
    S1_compressed=compress_factor(S1,tol_comp)
    print("R1_compressed shape:",R1_compressed.shape)
    print("S1_compressed shape:",S1_compressed.shape)
    #test compression
    print("Compression error R1:",compression_error(R1, R1_compressed))
    print("Compression error S1:",compression_error(S1, S1_compressed))
    #test residual 
    P1 = R1_compressed @ R1_compressed.T
    Q1 = S1_compressed @ S1_compressed.T
    print("Residual P1:",lyap_residual(A, P1, B))
    print("Residual Q1:",lyap_residual(A, Q1, C.T, transpose=True))
    
    

    #step 2, quadratic factors
    KP = compute_KP(R1_compressed, D1,H_apply)
    KQ = compute_KQ(R1_compressed, S1_compressed,D1, H2_apply)
    #print shape
    print("KP shape:", KP.shape)
    print("KQ shape:", KQ.shape)
    #verify that the computation of KP and KQ is ok 
    FP_quad = P1 * (D1 @ P1 @ D1.T)
    FQ_quad = D1.T @ (P1 * Q1) @ D1
    print("KP error:",relative_error(KP @ KP.T, FP_quad))
    print("KQ error:",relative_error(KQ @ KQ.T, FQ_quad))

    GP = jnp.column_stack([B, KP])
    GQ = jnp.column_stack([C.T, KQ])
    #print shape
    GP_compressed = compress_factor(GP, tol_comp)
    GQ_compressed = compress_factor(GQ, tol_comp)
    print("GP compressed shape:", GP_compressed.shape)
    print("GQ compressed shape:", GQ_compressed.shape)
    #compressionn error
    print("Compression error GP:",compression_error(GP, GP_compressed))
    print("Compression error GQ:",compression_error(GQ, GQ_compressed))

    # Step 3: Truncated Gramian factors
    R = lr_adi(dl,d,du, GP_compressed, shifts, tol)
    S = lr_adi(dl_T,d_T,du_T, GQ_compressed, shifts, tol)#since we apply to A.T
    R_compressed=compress_factor(R,tol_comp)
    S_compressed=compress_factor(S,tol_comp)
    #print shape
    print("R shape before compression:", R.shape)
    print("S shape before compression:", S.shape)
    print("R compressed shape:", R_compressed.shape)
    print("S compressed shape:", S_compressed.shape)
    #compression error
    print("Compression error R:",compression_error(R, R_compressed))
    print("Compression error S:",compression_error(S, S_compressed))
    #test residual 
    PT = R_compressed @ R_compressed.T
    QT = S_compressed @ S_compressed.T
    print("Residual PT:",lyap_residual(A, PT, GP))
    print("Residual QT:",lyap_residual(A, QT, GQ, transpose=True))


    return R_compressed,S_compressed,R1


def gramians_quad_dens(A,B,C,D1):
    #step 1
    P1, Q1 = lyap_dense(A, B, C)#since lyap_dense sol directly both 
    #step2
    FP = B @ B.T + P1 * (D1 @ P1 @ D1.T)
    FQ = C.T @ C + D1.T @ (P1 * Q1) @ D1
    #step3, truncated quadratic gramians
    PT = solve_lyap_dense(A, FP)
    QT = solve_lyap_dense(A.T, FQ)
    return  PT, QT,P1
