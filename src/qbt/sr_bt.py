""" Goal: Build the ROM from the solution of the Lyap. equations
These steps must hold for the dense solve AND the ADI. Hence, we don't take P and O as arguments 
(as in ADI they're not available) but directly R, L (P ≈ R R^T, O ≈ L L^T) from the Cholesky decomposition

We create a separate function for the Cholesky decomposition
"""

from typing import NamedTuple
import jax.numpy as jnp


class BTResult(NamedTuple):
    sigma: jnp.ndarray  # (r,)   toutes les valeurs singulières de Hankel, décroissantes
    Vk: jnp.ndarray     # (n, k) projecteur à droite
    Wk: jnp.ndarray     # (n, k) projecteur à gauche, Wk^T Vk = I_k
    Ak: jnp.ndarray     # (k, k) = Wk^T A Vk
    Bk: jnp.ndarray     # (k, m) = Wk^T B
    Ck: jnp.ndarray     # (p, k) = C Vk


def psd_factor(P, rtol=1e-14):
    """Facteur R (n, r) tel que P ≈ R R^T, pour P symétrique semi-définie positive.

    Pourquoi pas Cholesky : les valeurs propres de P décroissent géométriquement
    (Penzl), donc numériquement P est singulière et jnp.linalg.cholesky renvoie
    des NaN.

    Pistes : jnp.linalg.eigh(P) ; garder lam > rtol * lam.max() ; R = U * sqrt(lam).
    Rangement conseillé : valeurs propres décroissantes (eigh les donne croissantes).
    """
    # TODO(T2)
    raise NotImplementedError("psd_factor : à coder (T2)")


def sr_bt(A, B, C, R, L, k):
    """Algorithme SR du cours à partir des facteurs R (de P) et L (de O).

    1. SVD : L^T R = U Sigma V^T   (jnp.linalg.svd, attention : renvoie V^T)
    2. Vk = R V[:, :k] Sigma_k^{-1/2},   Wk = L U[:, :k] Sigma_k^{-1/2}
    3. Ak = Wk^T A Vk,  Bk = Wk^T B,  Ck = C Vk

    Renvoie un BTResult.
    """
    # TODO(T2)
    raise NotImplementedError("sr_bt : à coder (T2)")
