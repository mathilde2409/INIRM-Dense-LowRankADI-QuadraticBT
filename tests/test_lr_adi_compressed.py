# Checks that lr_adi_compressed gives the same Gramian as lr_adi and the dense solver.
"""Tests for lr_adi_compressed: same result as lr_adi (Penzl) and as the dense solver, n = 100.

Run from the repository root:   uv run pytest -v tests/test_lr_adi_compressed.py
"""

import jax.numpy as jnp
import pytest

import qbt  # noqa: F401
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
    R1 = compress_factor(lr_adi(*diags, B, shifts, TOL), TOL_COMP)
    GP = compress_factor(jnp.column_stack([B, compute_KP(R1, D1, H_apply)]), TOL_COMP)
    return dict(B=B, diags=diags, shifts=shifts, dense=dense, GP=GP)


def test_linear_matches_dense(setup):
    """Lyapunov 1 (G = B, one column): Z Z^T recovers the dense P1."""
    Z = lr_adi_compressed(*setup["diags"], setup["B"], setup["shifts"], TOL, TOL_COMP)
    assert _rel(Z @ Z.T, setup["dense"]["P1"]) < 1e-8


def test_quadratic_matches_dense(setup):
    """Lyapunov 3 (G = GP, many columns): Z Z^T recovers the dense P."""
    Z = lr_adi_compressed(*setup["diags"], setup["GP"], setup["shifts"], TOL, TOL_COMP)
    assert _rel(Z @ Z.T, setup["dense"]["P"]) < 1e-8


def test_same_as_penzl(setup):
    """Per-cycle compression does not change the Gramian obtained with lr_adi + final compression."""
    Z_new = lr_adi_compressed(*setup["diags"], setup["GP"], setup["shifts"], TOL, TOL_COMP)
    Z_old = compress_factor(lr_adi(*setup["diags"], setup["GP"], setup["shifts"], TOL), TOL_COMP)
    assert _rel(Z_new @ Z_new.T, Z_old @ Z_old.T) < 1e-9


def test_factor_stays_thin(setup):
    """Without compression, Z would have imax*l*m columns (> n); here it stays at the useful rank."""
    Z_new = lr_adi_compressed(*setup["diags"], setup["GP"], setup["shifts"], TOL, TOL_COMP)
    Z_penzl = lr_adi(*setup["diags"], setup["GP"], setup["shifts"], TOL)
    assert Z_penzl.shape[1] > N
    assert Z_new.shape[1] < N
