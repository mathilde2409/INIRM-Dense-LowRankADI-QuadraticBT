"""Tests T3 : LR-ADI contre le dense (Contrôle 1, n = 100).

Lancer depuis la racine du dépôt :   uv run pytest -v tests/test_t3.py
Tant que les TODO ne sont pas codés, seuls les tests des outils passent.
"""

import jax.numpy as jnp
import pytest

import qbt  # noqa: F401  (active le float64)
from qbt.lr_adi import laplacian_eig_bounds, log_shifts, lr_adi, tridiag_diagonals
from qbt.lyap_dense import lyap_dense, lyap_residual
from qbt.model_tmp import build_linear_tmp
from qbt.sr_bt import psd_factor, sr_bt

N, NU, K, J, TOL = 100, 0.1, 4, 8, 1e-10


@pytest.fixture(scope="module")
def model():
    A, B, C, _ = build_linear_tmp(N, NU)
    return A, B, C


@pytest.fixture(scope="module")
def diags(model):
    return tridiag_diagonals(model[0])


@pytest.fixture(scope="module")
def shifts():
    return log_shifts(*laplacian_eig_bounds(N, NU), J)


@pytest.fixture(scope="module")
def dense(model):
    return lyap_dense(*model)


@pytest.fixture(scope="module")
def factors(model, diags, shifts):
    A, B, C = model
    Z_P = lr_adi(*diags, B, shifts, tol=TOL)
    Z_O = lr_adi(*diags, C.T, shifts, tol=TOL)
    return Z_P, Z_O


def _rel(X, Y):
    return jnp.linalg.norm(X - Y) / jnp.linalg.norm(Y)


# --- Outils (passent déjà) ----------------------------------------------------

def test_diagonals_rebuild_A(model, diags):
    A = model[0]
    dl, d, du = diags
    assert dl.shape == d.shape == du.shape == (N,)
    assert dl[0] == 0 and du[-1] == 0
    rebuilt = jnp.diag(d) + jnp.diag(dl[1:], -1) + jnp.diag(du[:-1], 1)
    assert jnp.allclose(rebuilt, A)


def test_eig_bounds_exact(model):
    lam = -jnp.linalg.eigvalsh(model[0])  # valeurs propres de A, en valeur absolue
    lmin, lmax = laplacian_eig_bounds(N, NU)
    assert jnp.isclose(lmin, lam.min(), rtol=1e-10)
    assert jnp.isclose(lmax, lam.max(), rtol=1e-10)


# --- log_shifts ---------------------------------------------------------------

def test_shifts(shifts):
    lmin, lmax = laplacian_eig_bounds(N, NU)
    assert shifts.shape == (J,)
    assert jnp.all(shifts < 0)
    assert jnp.isclose(jnp.abs(shifts).min(), lmin, rtol=1e-10)
    assert jnp.isclose(jnp.abs(shifts).max(), lmax, rtol=1e-10)
    # répartis en échelle log : rapports constants entre shifts consécutifs
    ratios = jnp.sort(jnp.abs(shifts))[1:] / jnp.sort(jnp.abs(shifts))[:-1]
    assert jnp.allclose(ratios, ratios[0], rtol=1e-8)


# --- lr_adi : Contrôle 1 ------------------------------------------------------

def test_controle1_P(dense, factors):
    """Le coeur du Contrôle 1 : Z_P Z_P^T redonne le P1 dense."""
    P, _ = dense
    Z_P, _ = factors
    assert _rel(Z_P @ Z_P.T, P) < 1e-8


def test_controle1_O(dense, factors):
    _, O = dense
    _, Z_O = factors
    assert _rel(Z_O @ Z_O.T, O) < 1e-8


def test_residuals(model, factors):
    A, B, C = model
    Z_P, Z_O = factors
    assert lyap_residual(A, Z_P @ Z_P.T, B) < 1e-8
    assert lyap_residual(A, Z_O @ Z_O.T, C.T, transpose=True) < 1e-8


def test_factors_are_thin(factors):
    for Z in factors:
        assert Z.shape[0] == N
        assert Z.shape[1] < N  # moins de colonnes que n (Penzl : multiple de l*m)


def test_block_rhs(model, diags, shifts):
    """G à plusieurs colonnes (ce sera le cas en T4) : comparé au dense."""
    A, B, C = model
    G = jnp.hstack([B, C.T])  # (n, 2)
    Z = lr_adi(*diags, G, shifts, tol=TOL)
    X, _ = lyap_dense(A, G, C)
    assert Z.shape[1] % 2 == 0  # chaque itération ajoute 2 colonnes
    assert _rel(Z @ Z.T, X) < 1e-8


# --- ADI à la place de l'étape 1 du cours ------------------------------------

def _transfer(A, B, C, w):
    n = A.shape[0]
    return (C @ jnp.linalg.solve(1j * w * jnp.eye(n) - A, B.astype(complex)))[0, 0]


def test_sr_bt_with_adi_factors(model, dense, factors):
    """sr_bt avec Z_P, Z_O donne le même ROM qu'avec les facteurs denses."""
    A, B, C = model
    P, O = dense
    bt_dense = sr_bt(A, B, C, psd_factor(P), psd_factor(O), K)
    bt_adi = sr_bt(A, B, C, *factors, K)

    assert jnp.allclose(bt_adi.sigma[:K], bt_dense.sigma[:K], rtol=1e-6)

    # Les bases peuvent différer (signes des vecteurs singuliers), mais la
    # fonction de transfert du ROM, elle, doit être la même.
    for w in jnp.logspace(-3, 5, 20):
        g_d = _transfer(bt_dense.Ak, bt_dense.Bk, bt_dense.Ck, w)
        g_a = _transfer(bt_adi.Ak, bt_adi.Bk, bt_adi.Ck, w)
        assert abs(g_a - g_d) <= 1e-6 * abs(g_d) + 1e-14
