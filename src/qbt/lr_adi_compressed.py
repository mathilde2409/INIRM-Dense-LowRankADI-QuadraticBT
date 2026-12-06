"""LR-ADI de Penzl AVEC compression du facteur à chaque cycle de shifts.

Même algorithme que lr_adi (Penzl 2006, Algorithme 1, LR-Smith(l)), avec une seule différence :
le facteur accumulé Z est recompressé (SVD tronquée, compress_factor) à la fin de chaque cycle.
Idée publiée sous le nom « modified low-rank Smith method »
(Gugercin, Sorensen, Antoulas, Numerical Algorithms 32, 2003 [référence à vérifier]).

Pourquoi
--------
Chez Penzl, Z grandit de l*m colonnes par cycle et n'est jamais compressé : au bout de imax cycles
il a imax*l*m colonnes. C'est sans danger quand m (colonnes de G) vaut 1 ou 2, ce que Penzl suppose.
Pour les Gramiens quadratiques, G = GP a m ~ 60 colonnes : Z atteint ~6700 colonnes (> n), alors
que son rang utile n'est que ~60. La SVD finale de ce Z coûte alors plus cher que le dense.

Où intervient la compression (numérotation des étapes de Penzl)
--------------------------------------------------------------
  Étapes 2-3 : construction de Z_l avec les l shifts            -> identique à lr_adi
  Étape 4    : Z := Z_l                                          -> + COMPRESSION n°1 de Z
  Boucle sur les cycles i = 1, 2, ... :
    Étape 5  : W := M W, avec M = prod_j (A - p_j I)(A + p_j I)^-1   -> identique (W n'est PAS compressé)
    Étape 6  : Z := [Z, W]                                       -> + COMPRESSION n°2 : Z := compress([Z, W])
    Arrêt    : ||W||_F / ||Z_Penzl||_F < tol                    -> identique


"""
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
