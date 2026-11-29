"""Tests T2 : Lyapunov dense + algorithme SR sur la partie linéaire.

Lancer depuis la racine du dépôt :   python -m pytest -v
Tant que les TODO ne sont pas codés, seuls les tests du modèle passent.
"""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import solve_continuous_lyapunov

import qbt  # noqa: F401  (active le float64)
from qbt.lyap_dense import lyap_dense, lyap_residual
from qbt.model_tmp import build_linear_tmp
from qbt.sr_bt import psd_factor, sr_bt

N, NU, K = 100, 0.1, 4


@pytest.fixture(scope="module")
def model():
    A, B, C, _ = build_linear_tmp(N, NU)
    return A, B, C


@pytest.fixture(scope="module")
def gramians(model):
    A, B, C = model
    return lyap_dense(A, B, C)


@pytest.fixture(scope="module")
def bt(model, gramians):
    A, B, C = model
    P, O = gramians
    return sr_bt(A, B, C, psd_factor(P), psd_factor(O), K)


# First model trial 

def test_float64_active():
    assert jnp.ones(1).dtype == jnp.float64


def test_model_shapes_and_stability(model):
    A, B, C = model
    assert A.shape == (N, N) and B.shape == (N, 1) and C.shape == (1, N)
    assert jnp.allclose(A, A.T)
    # Point à vérifier du plan : valeurs propres réelles et négatives -> shifts réels.
    lam = jnp.linalg.eigvalsh(A)
    assert jnp.all(lam < 0)
    assert B.sum() > 0 and jnp.isclose(C.sum(), 1.0)


# tests dense lyapunov

def test_lyap_residuals(model, gramians):
    A, B, C = model
    P, O = gramians
    assert lyap_residual(A, P, B) < 1e-10
    assert lyap_residual(A, O, C.T, transpose=True) < 1e-10


def test_gramians_symmetric_psd(gramians):
    for X in gramians:
        assert jnp.allclose(X, X.T, atol=1e-14 * jnp.abs(X).max())
        lam = jnp.linalg.eigvalsh(X)
        assert lam.min() > -1e-10 * lam.max()


def test_gramians_match_scipy(model, gramians):
    A, B, C = (np.asarray(M) for M in model)
    P_ref = solve_continuous_lyapunov(A, -B @ B.T)
    O_ref = solve_continuous_lyapunov(A.T, -C.T @ C)
    P, O = gramians
    assert np.linalg.norm(P - P_ref) / np.linalg.norm(P_ref) < 1e-8
    assert np.linalg.norm(O - O_ref) / np.linalg.norm(O_ref) < 1e-8


# --- psd_factor ---------------------------------------------------------------

def test_psd_factor_reconstructs(gramians):
    for X in gramians:
        R = psd_factor(X)
        assert R.shape[0] == N and R.shape[1] < N  # facteur mince : déjà du low-rank
        assert jnp.linalg.norm(R @ R.T - X) / jnp.linalg.norm(X) < 1e-10


# --- sr_bt --------------------------------------------------------------------

def test_hankel_values_sorted_positive(bt):
    s = bt.sigma
    assert jnp.all(s > 0)
    assert jnp.all(jnp.diff(s) <= 0)


def test_shapes(bt):
    assert bt.Vk.shape == (N, K) and bt.Wk.shape == (N, K)
    assert bt.Ak.shape == (K, K) and bt.Bk.shape == (K, 1) and bt.Ck.shape == (1, K)


def test_biorthogonal(bt):
    assert jnp.allclose(bt.Wk.T @ bt.Vk, jnp.eye(K), atol=1e-8)


def test_balanced(gramians, bt):
    """Dans les coordonnées réduites, les deux Gramiens valent Sigma_k."""
    P, O = gramians
    Sk = jnp.diag(bt.sigma[:K])
    tol = 1e-8 * bt.sigma[0]
    assert jnp.allclose(bt.Wk.T @ P @ bt.Wk, Sk, atol=tol)
    assert jnp.allclose(bt.Vk.T @ O @ bt.Vk, Sk, atol=tol)


def test_rom_stable(bt):
    assert jnp.all(jnp.linalg.eigvals(bt.Ak).real < 0)


def _transfer(A, B, C, w):
    n = A.shape[0]
    return (C @ jnp.linalg.solve(1j * w * jnp.eye(n) - A, B.astype(complex)))[0, 0]


def test_error_bound(model, bt):
    """Borne du cours : ||G - G_k||_Hinf <= 2 * sum_{i>k} sigma_i (sur une grille)."""
    A, B, C = model
    ws = jnp.logspace(-3, 5, 200)
    err = max(
        abs(_transfer(A, B, C, w) - _transfer(bt.Ak, bt.Bk, bt.Ck, w)) for w in ws
    )
    bound = 2 * bt.sigma[K:].sum()
    assert err <= bound * (1 + 1e-6)
    # Et l'erreur n'est pas triviale : elle dépasse sigma_{k+1} / 10.
    assert err >= 0.1 * bt.sigma[K]
