"""Troncature équilibrée quadratique : dense contre low-rank ADI (Burgers 1D).

On active le float64 ici, une fois pour tout le paquet : en float32, un résidu
de Lyapunov à 1e-12 et des valeurs de Hankel à 1e-15 sont hors de portée.
"""

import jax

jax.config.update("jax_enable_x64", True)
