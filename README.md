# Troncature équilibrée quadratique : dense contre low-rank ADI

Burgers 1D, Gramiens tronqués de Benner et Goyal, Lyapunov dense contre LR-ADI (Penzl).
Le plan du projet est dans `INIRM_low_rank_BT_on_quadratic_equation.pdf`.

## Setup

```bash
uv sync
uv run pytest -v
```

## Organisation

| Fichier | Tâche |
|---|---|
| `src/qbt/model_tmp.py` | Modèle linéaire provisoire, remplacé par `build_burgers` (T1) |
| `src/qbt/lyap_dense.py` | Lyapunov dense (T2) |
| `src/qbt/sr_bt.py` | Algorithme SR (T2) |
| `src/qbt/lr_adi.py` | LR-ADI, Gramiens low-rank (T3) |
| `tests/test_t2.py` | Tests T2 |
| `tests/test_t3.py` | Tests T3 (Contrôle 1 : ADI contre dense sur n = 100) |

Tout le code est en JAX, en float64 (activé dans `src/qbt/__init__.py`).
SciPy ne sert que de référence dans les tests.
