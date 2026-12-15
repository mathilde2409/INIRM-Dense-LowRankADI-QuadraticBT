# Bulding the ROM for our quadratic equation

from typing import NamedTuple
import jax.numpy as jnp
from qbt.sr_bt import *
from qbt.gramians_quad import *

class QuadROM(NamedTuple):
    sigma: jnp.ndarray  # valeurs de Hankel (toutes)
    Vk: jnp.ndarray     # (n, k)
    Wk: jnp.ndarray     # (k, n)
    Ak: jnp.ndarray     # (k, k)
    Bk: jnp.ndarray     # (k, m)
    Ck: jnp.ndarray     # (p, k)
    Hk: jnp.ndarray     # (k, k, k) : Hk[i, a, b]


def compute_Hk(Wk,Vk,D1):
    Kv = compute_KP(Vk,D1, H_apply)
    return Wk@Kv

def build_rom(A,B,C,R,S, D1, k):
    bt = sr_bt(A, B, C, R, S, k)
    Hk = compute_Hk(bt.Wk, bt.Vk, D1)

    return QuadROM(sigma = bt.sigma, Vk=bt.Vk, Wk=bt.Wk, Ak=bt.Ak, Bk=bt.Bk, Ck=bt.Ck, Hk = Hk)

