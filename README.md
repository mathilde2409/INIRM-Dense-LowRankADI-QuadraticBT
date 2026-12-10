# Low-Rank Quadratic Balanced Truncation

**Authors:** Chloé Dupuis and Mathilde Aymon

## Project description

This project investigates the computational efficiency of balanced
truncation for quadratic dynamical systems using truncated Gramians
and low-rank approximations.

We compare three approaches:

- Dense Lyapunov solver.
- Low-rank ADI with compression between Lyapunov solves.
- Low-rank ADI with compression directly inside the ADI algorithm.

The methods are tested on the one-dimensional viscous Burgers'
equation discretized in space using finite differences.

## Repository structure

- `src/qbt/`
  - `build_burgers.py`: spatial discretization of Burgers' equation.
  - `lyap_dense.py`: dense Lyapunov solver.
  - `lr_adi.py`: low-rank ADI algorithm.
  - `lr_adi_compressed.py`: low-rank ADI with integrated compression.
  - `gramians_quad.py`: computation of quadratic Gramians.
  - `gramians_quad_comp.py`: computation using compressed LR-ADI.
  - `sr_bt.py`: square-root balanced truncation.
  - `ROM_quad.py`: construction of the quadratic reduced-order model.
  - `simulate_burgers.py`: simulation of the full and reduced models.
  - `experiments/`: numerical experiments and generated plots.
- `tests/`: numerical tests.

## Dependencies

- Python
- JAX
- NumPy
- SciPy
- Matplotlib

## Numerical experiments

The numerical experiments investigate:

- Influence of the ADI and compression tolerances.
- Decay of the balancing singular values.
- Accuracy of the reduced-order models.
- Linear versus quadratic Gramians.
- Computational efficiency of the different approaches.

The experiments can be run from the root of the repository:

```bash
python -m src.qbt.experiments.experiment_k
python -m src.qbt.experiments.experiment_tolerences
python -m src.qbt.experiments.experiment_singular_values_decay
python -m src.qbt.experiments.experiment_timing
```

The generated figures are saved in `src/qbt/experiments/plots/`.

## Tests

The `tests/` directory contains numerical tests developed to
validate the different functions and algorithms implemented
throughout the project.

These tests aim to verify the accuracy of the Lyapunov solvers,
the computation of the Gramian factors, the compression method
and the construction of the reduced-order models.

## Main results

The compressed LR-ADI approach achieves nearly identical dominant
balancing singular values and relative output errors compared to
the dense approach, while improving computational efficiency for
large-scale systems.

## Reference

P. Benner and P. Goyal.
Balanced truncation for quadratic-bilinear control systems.
Advances in Computational Mathematics, 2024.

