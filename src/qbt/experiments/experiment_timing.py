"""
T6 - Expérience A : Lyapunov dense contre LR-ADI
=================================================

Question posée
--------------
Pour obtenir les Gramiens quadratiques tronqués, on résout 4 équations de Lyapunov :

    (1) A P1 + P1 A^T + B B^T            = 0      Gramien de contrôlabilité linéaire
    (2) A^T Q1 + Q1 A + C^T C            = 0      Gramien d'observabilité linéaire
    (3) A P  + P  A^T + B B^T + H(P1⊗P1)H^T = 0   Gramien quadratique tronqué P
    (4) A^T Q + Q A  + C^T C + H2(P1⊗Q1)H2^T = 0  Gramien quadratique tronqué Q

On les résout de deux façons :
  - DENSE : diagonalisation de A (eigh), coût O(n^3) en temps et O(n^2) en mémoire.
            -> lyap_dense (fait (1) et (2) d'un coup), solve_lyap_dense (fait (3) et (4)).
  - LR-ADI : on ne forme jamais P ou Q, on construit un facteur Z (n x r) avec X ≈ Z Z^T.
            Chaque itération = des solves tridiagonaux, coût O(n r) -> quasi linéaire en n.
            -> lr_adi + compress_factor (+ compute_KP / compute_KQ pour le second membre).

On veut montrer, quand n augmente :
  a) le temps de chaque méthode (le dense doit exploser en n^3, l'ADI rester presque linéaire) ;
  b) la précision de l'ADI : écart relatif ||Z Z^T - X_dense||_F / ||X_dense||_F ;
  c) le rang des facteurs low-rank (il doit rester petit et à peu près constant en n).

Produit attendu : un tableau temps/précision (affiché + sauvé en .csv) et une figure
"temps en fonction de n" en log-log.

Lancement
---------
    uv run python src/qbt/experiments/experiment_timing.py

Ce qui est déjà fait / ce qu'il te reste à faire
------------------------------------------------
DÉJÀ FAIT : le chronomètre `timed` (piège JAX expliqué dedans), la boucle sur n,
            l'affichage du tableau, la sauvegarde csv et la figure.
À FAIRE   : les trois fonctions marquées TODO :
            1. run_dense   -> chronométrer les 4 Lyapunov en dense
            2. run_lowrank -> chronométrer les 4 Lyapunov en LR-ADI
            3. gramian_errors -> écarts entre Gramiens dense et low-rank
            Tant qu'elles ne sont pas remplies, le script tourne quand même et affiche des nan.

Conseils
--------
- Commence avec N_VALUES = [100, 200] pour tester vite, puis élargis.
- Le dense devient lent vers n = 3000-4000 (et D1 @ P1 @ D1.T est aussi en n^3).
  Au-delà de N_DENSE_MAX on ne lance que l'ADI : c'est justement le message de l'expérience.
- Ne réutilise PAS gramians_quad telle quelle : elle fait tout d'un bloc et imprime beaucoup,
  on ne pourrait pas chronométrer chaque Lyapunov séparément. On recopie ses étapes ici.
"""

import time
import csv
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

from qbt.build_burgers import build_burgers, H_apply
from qbt.lyap_dense import lyap_dense, solve_lyap_dense
from qbt.lr_adi import tridiag_diagonals, laplacian_eig_bounds, log_shifts, lr_adi
from qbt.lr_adi_compressed import lr_adi_compressed
from qbt.gramians_quad import (H2_apply, compute_KP, compute_KQ,
                               compress_factor, relative_error)

PLOTS_DIR = Path(__file__).resolve().parent / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# Parameters (same values than for the other experiments)

N_VALUES = [100, 200, 400, 800, 1600, 3200, 6400]
N_DENSE_MAX = 3200  
NU = 0.1
J = 10                 
TOL = 1e-10            # Stopping criterion for the ADI
TOL_COMP = 1e-12       # Stopping criterion for compression
N_REPEAT = 3           # we will keep the best of the N_REPEAT measures (the one with the less noise)


# Timings 
# ---------------------------------------------------------------------------

def timed(f, *args, n_repeat=N_REPEAT):
    # Executes f(*args) and returns (results of f, best time execution (seconds))
    # Example :
        # (P1, Q1), t = timed(lyap_dense, A, B, C)

    jax.block_until_ready(f(*args))            # 1st untimed compilation (we just want to measure the run time)
    best = np.inf
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        out = jax.block_until_ready(f(*args))       # To make sure that we measure the calculation time and not when JAX gives the hand back to python
        best = min(best, time.perf_counter() - t0)
    return out, best



# Dense method timing 
# I did not use gramians_quad_dense directly to be able to separate the time measures but altogether it times this fct.
# ---------------------------------------------------------------------------

def run_dense(A, B, C, D1):
    """Résout les 4 Lyapunov en dense et chronomètre chaque étape.

    Étapes (regarde gramians_quad_dens dans gramians_quad.py, c'est la même chose) :
      étape 1 : P1, Q1 = lyap_dense(A, B, C)                      -> t_lin  (Lyapunov 1 et 2)
      étape 2 : FP = B B^T + P1 ∘ (D1 P1 D1^T)                    -> t_rhs
                FQ = C^T C + D1^T (P1 ∘ Q1) D1
                (∘ = produit terme à terme, `*` en jnp)
      étape 3 : P = solve_lyap_dense(A, FP)                        -> t_P   (Lyapunov 3)
      étape 4 : Q = solve_lyap_dense(A.T, FQ)                      -> t_Q   (Lyapunov 4)

    Utilise `timed` pour chaque étape. Pour l'étape 2, écris une petite fonction locale
    (def rhs(P1, Q1): ... return FP, FQ) et chronomètre-la avec timed(rhs, P1, Q1).

    Remarque : lyap_dense résout (1) et (2) avec une seule diagonalisation, on ne peut donc
    pas séparer leurs temps -> une seule colonne t_lin. Côté ADI on les additionnera aussi.

    Doit renvoyer un dict :
        {"P1":..., "Q1":..., "P":..., "Q":...,
         "t_lin":..., "t_rhs":..., "t_P":..., "t_Q":..., "t_total":...}
    """
    # step 1
    (P1, Q1), t_lin = timed(lyap_dense, A, B, C)     

    # step2
    def rhs(P1, Q1, B, C, D1):
        FP = B @ B.T + P1 * (D1 @ P1 @ D1.T)
        FQ = C.T @ C + D1.T @ (P1 * Q1) @ D1
        return FP, FQ

    (FP, FQ), t_rhs = timed(rhs, P1, Q1, B, C, D1)

    # step 3
    P, t_P = timed(solve_lyap_dense, A, FP)
    Q, t_Q = timed(solve_lyap_dense, A.T, FQ)

    # total time
    t_total = t_lin + t_rhs + t_P + t_Q 

    return {"P1": P1, "Q1": Q1, "P": P, "Q": Q,
            "t_lin": t_lin, "t_rhs": t_rhs, "t_P": t_P, "t_Q": t_Q, "t_total": t_total}



# low-rank ADI
# ---------------------------------------------------------------------------
def run_ADI(A, B, C, D1, shifts, tol_ADI = TOL , tol_comp = TOL_COMP):
    """Résout les 4 Lyapunov en LR-ADI et chronomètre chaque étape.

    Recopie les étapes de gramians_quad (gramians_quad.py) sans les print :
      préparation (pas chronométrée, c'est juste extraire 3 vecteurs) :
          dl, d, du       = tridiag_diagonals(A)
          dl_T, d_T, du_T = tridiag_diagonals(A.T)
      étape 1 : R1 = lr_adi(dl, d, du, B, shifts, TOL)            puis compress_factor(R1, TOL_COMP)
                S1 = lr_adi(dl_T, d_T, du_T, C.T, shifts, TOL)    puis compress_factor(S1, TOL_COMP)
                -> t_lin (Lyapunov 1 et 2, compression comprise)
      étape 2 : KP = compute_KP(R1, D1, H_apply)
                KQ = compute_KQ(R1, S1, D1, H2_apply)
                GP = compress_factor(jnp.column_stack([B,   KP]), TOL_COMP)
                GQ = compress_factor(jnp.column_stack([C.T, KQ]), TOL_COMP)
                -> t_rhs
      étape 3 : R = compress_factor(lr_adi(dl, d, du, GP, shifts, TOL), TOL_COMP)       -> t_P
      étape 4 : S = compress_factor(lr_adi(dl_T, d_T, du_T, GQ, shifts, TOL), TOL_COMP) -> t_Q

    Astuce : timed prend une fonction et ses arguments. Pour une étape qui enchaîne plusieurs
    appels, écris une petite fonction locale, par exemple :
        def step1():
            R1 = compress_factor(lr_adi(dl, d, du, B, shifts, TOL), TOL_COMP)
            S1 = ...
            return R1, S1
        (R1, S1), t_lin = timed(step1)

    Garde aussi les rangs (nombre de colonnes) : R1.shape[1], S1.shape[1], R.shape[1], S.shape[1].
    Ils montrent pourquoi l'ADI est bon marché : r << n.

    Doit renvoyer un dict :
        {"R1":..., "S1":..., "R":..., "S":...,
         "rank_R1":..., "rank_S1":..., "rank_R":..., "rank_S":...,
         "t_lin":..., "t_rhs":..., "t_P":..., "t_Q":..., "t_total":...}
    """
    dl, d, du=tridiag_diagonals(A)
    dl_T, d_T, du_T = tridiag_diagonals(A.T)

    # step 1: 
    def step1():
        R1=lr_adi(dl,d,du,B,shifts,tol_ADI)
        S1=lr_adi(dl_T,d_T,du_T,C.T,shifts,tol_ADI )
        R1_compressed=compress_factor(R1,tol_comp)
        S1_compressed=compress_factor(S1,tol_comp)
        return R1_compressed, S1_compressed

    (R1_compressed, S1_compressed), t_lin = timed(step1)
    rank_R1 = R1_compressed.shape[1]
    rank_S1 = S1_compressed.shape[1]
    
    # step 2: 
    def rhs_compressed(R1_compressed, S1_compressed, tol_comp):

        KP = compute_KP(R1_compressed, D1,H_apply)
        KQ = compute_KQ(R1_compressed, S1_compressed,D1, H2_apply)
        GP = jnp.column_stack([B, KP])
        GQ = jnp.column_stack([C.T, KQ])
        GP_compressed = compress_factor(GP, tol_comp)
        GQ_compressed = compress_factor(GQ, tol_comp)

        return GP_compressed, GQ_compressed

    (GP_compressed, GQ_compressed), t_rhs = timed(rhs_compressed, R1_compressed, S1_compressed, tol_comp)

    # step 3: 
    def step3(dl, d, du, GP, shifts, tol_ADI, tol_comp): 
        R = compress_factor(lr_adi(dl, d, du, GP, shifts, tol_ADI), tol_comp)
        return R
    R, t_P = timed(step3, dl, d, du, GP_compressed, shifts, tol_ADI, tol_comp)
    rank_R = R.shape[1]


    # step 4: 

    def step4(dl_T,d_T,du_T, GQ_compressed, shifts, tol_ADI, tol_comp):
        S = compress_factor(lr_adi(dl_T,d_T,du_T, GQ_compressed, shifts, tol_ADI), tol_comp)
        return S

    S, t_Q = timed(step4, dl_T,d_T,du_T, GQ_compressed, shifts, tol_ADI, tol_comp )
    rank_S = S.shape[1]

    # step 5 
    t_total = t_lin + t_rhs + t_P + t_Q

    return {"R1": R1_compressed, "S1": S1_compressed, "R": R, "S": S,
            "rank_R1": rank_R1, "rank_S1": rank_S1, "rank_R": rank_R, "rank_S": rank_S,
            "t_lin": t_lin, "t_rhs": t_rhs, "t_P": t_P, "t_Q": t_Q, "t_total": t_total}



# low-rank ADI compressed version
# ---------------------------------------------------------------------------
def run_ADI_compressed(A, B, C, D1, shifts, tol_ADI=TOL, tol_comp=TOL_COMP):
    dl, d, du = tridiag_diagonals(A)
    dl_T, d_T, du_T = tridiag_diagonals(A.T)

    # step 1: Lyapunov 1 and 2 (output of lr_adi_compressed is already compressed)
    def step1():
        R1 = lr_adi_compressed(dl, d, du, B, shifts, tol_ADI, tol_comp)
        S1 = lr_adi_compressed(dl_T, d_T, du_T, C.T, shifts, tol_ADI, tol_comp)
        return R1, S1

    (R1, S1), t_lin = timed(step1)

    # step 2: quadratic right-hand sides (same as run_ADI)
    def rhs_compressed():
        KP = compute_KP(R1, D1, H_apply)
        KQ = compute_KQ(R1, S1, D1, H2_apply)
        GP = compress_factor(jnp.column_stack([B, KP]), tol_comp)
        GQ = compress_factor(jnp.column_stack([C.T, KQ]), tol_comp)
        return GP, GQ

    (GP, GQ), t_rhs = timed(rhs_compressed)

    # step 3:
    def step3():
        return lr_adi_compressed(dl, d, du, GP, shifts, tol_ADI, tol_comp)

    R, t_P = timed(step3)

    # step 4:
    def step4():
        return lr_adi_compressed(dl_T, d_T, du_T, GQ, shifts, tol_ADI, tol_comp)

    S, t_Q = timed(step4)

    t_total = t_lin + t_rhs + t_P + t_Q

    return {"R1": R1, "S1": S1, "R": R, "S": S,
            "rank_R1": R1.shape[1], "rank_S1": S1.shape[1],
            "rank_R": R.shape[1], "rank_S": S.shape[1],
            "t_lin": t_lin, "t_rhs": t_rhs, "t_P": t_P, "t_Q": t_Q, "t_total": t_total}



# Differences between the Gramians
# ---------------------------------------------------------------------------
def gramian_errors(dense, lowrank, lowrank_c):
    """Écart relatif en norme de Frobenius entre Gramiens low-rank et dense.

    dense, lowrank, lowrank_c = dicts renvoyés par run_dense, run_ADI, run_ADI_compressed.

    Pour chaque paire, err = relative_error(Z @ Z.T, X_dense) :
        err_P1 : R1 R1^T  contre  P1
        err_Q1 : S1 S1^T  contre  Q1
        err_P  : R  R^T   contre  P
        err_Q  : S  S^T   contre  Q
    Les clés terminées par "_c" sont les mêmes erreurs pour l'ADI compressé par cycle.

    À quoi s'attendre : des erreurs autour de TOL / TOL_COMP pour P1, Q1, un peu plus
    pour P, Q (les erreurs de l'étape 1 se propagent dans le second membre de l'étape 3).
    Les deux versions de l'ADI doivent donner des erreurs du même ordre.
    """
    errors = {}
    for suffix, lr in (("", lowrank), ("_c", lowrank_c)):
        errors["err_P1" + suffix] = float(relative_error(lr["R1"] @ lr["R1"].T, dense["P1"]))
        errors["err_Q1" + suffix] = float(relative_error(lr["S1"] @ lr["S1"].T, dense["Q1"]))
        errors["err_P" + suffix]  = float(relative_error(lr["R"] @ lr["R"].T, dense["P"]))
        errors["err_Q" + suffix]  = float(relative_error(lr["S"] @ lr["S"].T, dense["Q"]))
    return errors


# Main test 
# ---------------------------------------------------------------------------
def main():
    rows = []
    for n in N_VALUES:
        print(f"--- n = {n}")
        A, B, C, D1, _ = build_burgers(n, nu=NU)
        eig_min, eig_max = laplacian_eig_bounds(n, NU)
        shifts = log_shifts(eig_min, eig_max, J)

        lr = run_ADI(A, B, C, D1, shifts)                 #  compression at the end
        lrc = run_ADI_compressed(A, B, C, D1, shifts)     # compression at each cycle of the ADI
        row = {"n": n,
               "t_adi": lr["t_total"], "t_adi_c": lrc["t_total"],
               "rank_R": lr["rank_R"], "rank_S": lr["rank_S"],
               "rank_R_c": lrc["rank_R"], "rank_S_c": lrc["rank_S"]}

        if n <= N_DENSE_MAX:
            de = run_dense(A, B, C, D1)
            row["t_dense"] = de["t_total"]
            row.update(gramian_errors(de, lr, lrc))
        else:
            row["t_dense"] = float("nan")

        # details of the steps that indicates where the time was spent
        for step in ("t_lin", "t_rhs", "t_P", "t_Q"):
            row[f"adi_{step}"] = lr[step]
            row[f"adic_{step}"] = lrc[step]
            row[f"dense_{step}"] = de[step] if n <= N_DENSE_MAX else float("nan")
        rows.append(row)

    print_table(rows, ["n", "t_dense", "t_adi", "t_adi_c",
                       "rank_R", "rank_R_c", "rank_S", "rank_S_c"],
                title="Temps des 4 Lyapunov (s) et rangs des facteurs")
    print_table(rows, ["n", "err_P1", "err_P1_c", "err_Q1", "err_Q1_c",
                       "err_P", "err_P_c", "err_Q", "err_Q_c"],
                title="Écarts relatifs aux Gramiens denses (_c = ADI compressé par cycle)")
    print_table(rows, ["n", "dense_t_P", "adi_t_P", "adic_t_P",
                       "dense_t_lin", "adi_t_lin", "adic_t_lin"],
                title="Détail : Lyapunov 3 (t_P) et Lyapunov 1+2 (t_lin)")
    save_csv(rows, PLOTS_DIR / "timing_dense_vs_adi.csv")
    plot_times(rows, PLOTS_DIR / "timing_dense_vs_adi.png")


def print_table(rows, cols, title=""):
    print()
    if title:
        print(title)
    print(" | ".join(f"{c:>11}" for c in cols))
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, float("nan"))
            cells.append(f"{v:>11d}" if isinstance(v, int) else f"{v:>11.3e}")
        print(" | ".join(cells))


def save_csv(rows, path):
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "n", k))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"tableau sauvé : {path}")


def plot_times(rows, path):
    n = np.array([r["n"] for r in rows], dtype=float)
    t_dense = np.array([r["t_dense"] for r in rows])
    t_adi = np.array([r["t_adi"] for r in rows])
    t_adi_c = np.array([r["t_adi_c"] for r in rows])

    plt.figure(figsize=(7, 5))
    plt.loglog(n, t_dense, "o-", label="Lyapunov dense (eigh)")
    plt.loglog(n, t_adi, "s-", label="LR-ADI (Penzl, compression finale)")
    plt.loglog(n, t_adi_c, "^-", label="LR-ADI compressé à chaque cycle")
    # droites de référence : pente 3 (dense) et pente 1 (ADI), recalées sur le 1er point
    if np.isfinite(t_dense[0]):
        plt.loglog(n, t_dense[0] * (n / n[0]) ** 3, "k:", lw=1, label=r"$\propto n^3$")
    if np.isfinite(t_adi_c[0]):
        plt.loglog(n, t_adi_c[0] * (n / n[0]), "k--", lw=1, label=r"$\propto n$")
    plt.xlabel("n (taille du système)")
    plt.ylabel("temps des 4 Lyapunov (s)")
    plt.title("Gramiens quadratiques : dense contre LR-ADI")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    print(f"figure sauvée : {path}")


if __name__ == "__main__":
    main()
