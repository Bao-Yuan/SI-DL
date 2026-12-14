# MIDL Python Example

This is a minimal Python project implementing the core workflow of
Mutual-Information-based Dimensional Learning (MIDL) from:

- Lei Zhang, Guowei He (2025), *Computer Methods in Applied Mechanics and Engineering*.

## Files

- `midl.py`: core MIDL class and result dataclass.
- `example_math.ipynb`: runnable synthetic demo.
- `Example`: This folder contains several examples of dimensionless analysis using MI-DL.
- `requirements.txt`: Python dependencies.

## Quick start

```bash
# create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate

# install dependencies
pip install -r requirements.txt

# run the demo
python example_math.ipynb
```

## Notes

- Inputs to `MIDL.fit(...)`:
  - `Pi_independent`: independent dimensionless groups, shape `(N, n)`, values must be strictly positive.
  - `pi_dependent`: dependent dimensionless quantity, shape `(N,)`.
- The algorithm returns orthonormal directions `W`, MI scores per direction, and an inferred dominant count.
- The implementation is kept close to the paper's flow chart:
  1) log transform, 2) solve first MI maximization, 3) loop in orthogonal complements, 4) detect dominant quantities by MI gap.

## Renyi Information Option

`MIDL` keeps the original Shannon MI objective by default. To run the Renyi
objective, turn on the switch:

```python
model = MIDL(use_renyi=True)
result = model.fit(Pi_independent, pi_dependent, threshold=3)
```

With `use_renyi=True`, each direction is scored by the
`infomeasure` Renyi mutual-information estimator.
When `renyi_alpha="auto"` (the default), the code searches
`renyi_alpha_interval=(1/3, 10)` and uses the alpha that maximizes the Renyi
mutual-information score. The selected values are returned in
`result["renyi_alpha_scores"]`.

Install `infomeasure` before using the Renyi option:

```bash
pip install infomeasure
```

## Information-Theoretic Prediction Limit

For one or more dimensionless inputs `X` and scalar output `Y`, the
project can estimate the squared-error lower bound

```text
epsilon_LB = exp(2 * (h(Y) - I(X;Y))) / (2 * pi * e)
```

and compare it with test-set mean squared error from Gaussian process
regression (GPR).
`benchmark_surrogate_models(...)` reports dimensionless
normalized errors by dividing both the raw bound and test MSE by
`Var(Y_train)`:

```text
epsilon_LB_norm = epsilon_LB_raw / Var(Y_train)
epsilon_f_norm  = MSE_test / Var(Y_train)
eta_f           = epsilon_LB_norm / epsilon_f_norm
```

The raw values remain available as `epsilon_lb_raw` and `epsilon_f_raw`.

`Example/Keyhole/Keyhole.ipynb` and `Example/Rayleigh problem/Rayleigh_problem.ipynb`
demonstrate this comparison using the first MIDL-learned dominant group as `X` in
log coordinates. The benchmark API also
accepts a matrix of dimensionless input groups for additional experiments; the
reduced coordinate is reported in the example because joint nearest-neighbor
information estimates are biased in small multidimensional datasets.
