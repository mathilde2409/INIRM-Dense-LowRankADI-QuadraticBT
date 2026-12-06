"""Tests de lr_adi_compressed : même résultat que lr_adi (Penzl) et que le dense, n = 100.

Lancer depuis la racine du dépôt :   uv run pytest -v tests/test_lr_adi_compressed.py
"""

import jax.numpy as jnp
import pytest

import qbt  # noqa: F401  (active le float64)
from qbt.build_burgers import build_burgers, H_apply
from qbt.gramians_quad import compress_factor, compute_KP, gramians_quad_dens
from qbt.lr_adi import laplacian_eig_bounds, log_shifts, lr_adi, tridiag_diagonals
from qbt.lr_adi_compressed import lr_adi_compressed

N, NU, J, TOL, TOL_COMP = 100, 0.1, 10, 1e-10, 1e-12


def _rel(X, Y):
    return jnp.linalg.norm(X - Y) / jnp.linalg.norm(Y)


@pytest.fixture(scope="module")
def setup():
    A, B, C, D1, _ = build_burgers(N, nu=NU)
    diags = tridiag_diagonals(A)
    shifts = log_shifts(*laplacian_eig_bounds(N, NU), J)
    dense = gramians_quad_dens(A, B, C, D1)
    # second membre quadratique GP, construit comme dans gramians_quad (m ~ 50 colonnes)
    R1 = compress_factor(lr_adi(*diags, B, shifts, TOL), TOL_COMP)
    GP = compress_factor(jnp.column_stack([B, compute_KP(R1, D1, H_apply)]), TOL_COMP)
    return dict(B=B, diags=diags, shifts=shifts, dense=dense, GP=GP)


def test_linear_matches_dense(setup):
    """Lyapunov 1 (G = B, une colonne) : Z Z^T redonne P1 dense."""
    Z = lr_adi_compressed(*setup["diags"], setup["B"], setup["shifts"], TOL, TOL_COMP)
    assert _rel(Z @ Z.T, setup["dense"]["P1"]) < 1e-8


def test_quadratic_matches_dense(setup):
    """Lyapunov 3 (G = GP, beaucoup de colonnes) : Z Z^T redonne P dense."""
    Z = lr_adi_compressed(*setup["diags"], setup["GP"], setup["shifts"], TOL, TOL_COMP)
    assert _rel(Z @ Z.T, setup["dense"]["P"]) < 1e-8


def test_same_as_penzl(setup):
    """La compression par cycle ne change pas le Gramien obtenu par lr_adi + compression finale."""
    Z_new = lr_adi_compressed(*setup["diags"], setup["GP"], setup["shifts"], TOL, TOL_COMP)
    Z_old = compress_factor(lr_adi(*setup["diags"], setup["GP"], setup["shifts"], TOL), TOL_COMP)
    assert _rel(Z_new @ Z_new.T, Z_old @ Z_old.T) < 1e-9


def test_factor_stays_thin(setup):
    """Sans compression, Z aurait imax*l*m colonnes (> n) ; ici il reste au rang utile."""
    Z_new = lr_adi_compressed(*setup["diags"], setup["GP"], setup["shifts"], TOL, TOL_COMP)
    Z_penzl = lr_adi(*setup["diags"], setup["GP"], setup["shifts"], TOL)
    assert Z_penzl.shape[1] > N            # Penzl : plus de colonnes que n
    assert Z_new.shape[1] < N              # compressé : facteur vraiment fin
