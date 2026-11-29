"""Modèle linéaire PROVISOIRE pour T2, en attendant build_burgers de Chloé (T1).

Seule la partie linéaire de Burgers 1D :
    u' = A u + B w,   y = C u,   A = nu * D2,   u(0) = u(1) = 0.

À remplacer par build_burgers(n, nu) dès qu'il existe : les tests T2 n'utilisent
que (A, B, C), donc il suffira de changer l'import.
"""

import jax.numpy as jnp


def build_linear_tmp(n, nu=0.1, input_zone=(0.1, 0.2), sensor_zone=(0.7, 0.8)):
    """Différences finies sur n points intérieurs de (0, 1).

    Renvoie
    -------
    A  : (n, n) dense, nu * D2 (tridiagonale, symétrique, valeurs propres < 0)
    B  : (n, 1) indicatrice de la zone d'entrée
    C  : (1, n) moyenne de u sur la zone capteur
    xi : (n,)   points de la grille
    """
    h = 1.0 / (n + 1)
    xi = jnp.linspace(h, 1.0 - h, n)

    main = -2.0 * jnp.ones(n)
    off = jnp.ones(n - 1)
    D2 = (jnp.diag(main) + jnp.diag(off, 1) + jnp.diag(off, -1)) / h**2
    A = nu * D2

    in_mask = (xi >= input_zone[0]) & (xi <= input_zone[1])
    B = in_mask.astype(jnp.float64)[:, None]

    out_mask = (xi >= sensor_zone[0]) & (xi <= sensor_zone[1])
    C = (out_mask / out_mask.sum()).astype(jnp.float64)[None, :]

    return A, B, C, xi
