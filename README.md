<div align="center">

# Variance-guided Dimensionless Learning (SI-DL)

**Bao-Yuan Zhao · Lei Zhang · Guowei He**<br>
The State Key Laboratory of Nonlinear Mechanics, Institute of Mechanics, Chinese Academy of Sciences<br>
School of Engineering Sciences, University of Chinese Academy of Sciences

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-536e70?style=flat-square)](SI-DL-main/requirements.txt)
[![Core code](https://img.shields.io/badge/Core-SI__DL.py-087f8c?style=flat-square)](SI-DL-main/SI_DL.py)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-9_cases-245b78?style=flat-square)](#benchmarks)

[Overview](#research-overview) · [Method](#method) · [Benchmarks](#benchmarks) · [Run locally](#run-locally) · [Citation](#citation)

</div>

## Research overview

Dimensional analysis based on the Buckingham–Π theorem transforms dimensional physical relationships into dimensionless groups, but the admissible dimensionless coordinates are not unique and may still be high-dimensional. **Sobol-index-based dimensionless learning (SI-DL)** is a variance-guided, model-free framework for identifying dominant dimensionless groups directly from data.

Rather than evaluating candidate groups through a prescribed regression model or an indirect information-theoretic proxy, SI-DL scores each candidate dimensionless representation by the fraction of output variance explained by its conditional expectation (the Sobol index). The accompanying paper validates SI-DL across a mathematical benchmark (heteroscedastic noise, small samples, and outliers), laser keyhole melting experiments, turbulent pipe flow (Colebrook–White and Nikuradse rough-pipe data), the chaotic Malkus–Howard–Lorenz waterwheel, and four canonical physics benchmarks.

## Method

Within the dimensional null space ($D_{\mathrm{in}}\omega = 0$), SI-DL searches for a $c$-dimensional dimensionless input representation $\boldsymbol{\Pi}_A$ that maximizes the Sobol index:

```math
S_{\Pi_0}(\boldsymbol{\Pi}_A) = \frac{\mathrm{Var}(\mathbb{E}[\Pi_0 \mid \boldsymbol{\Pi}_A])}{\mathrm{Var}(\Pi_0)}
```

By the law of total variance, maximizing the Sobol index is equivalent to minimizing the attainable $L^2$ prediction error of the best possible measurable predictor:

```math
\frac{\mathcal{E}_{\min}(\boldsymbol{\Pi}_A)}{\mathrm{Var}(\Pi_0)} = 1 - S_{\Pi_0}(\boldsymbol{\Pi}_A)
```

Key properties of the framework:

- **Model-free and objective criterion:** candidate dimensionless groups are assessed without prescribing a surrogate model class, and the Sobol index is invariant under invertible reparametrizations of the candidate input group.
- **Direct link to attainable $L^2$ error:** provides an exact characterization of the minimum achievable $L^2$ error, avoiding the loose lower bound of mutual-information-based methods under non-Gaussian or heteroscedastic residuals.
- **Nonparametric estimation and robustness:** estimates the conditional expectation with a leave-one-out Gaussian-kernel smoother (5-fold cross-validated bandwidth) and a covariance-based Sobol estimator, with a Tukey biweight reweighting extension for outliers.
- **Incremental dimension selection:** determines the required reduced dimension $c$ from incremental Sobol-score saturation in both noise-free and noisy settings.

![Performance comparison on the mathematical example](Mathematical%20Example/combined_model_error_robustness.png)

## Benchmarks

| Category | Case | Samples | Code / Notebook | Data & CSV | Figure |
|---|---|---:|---|---|---|
| Mathematical | $u(x,y) = \sin(x+y)$ (error, sample size, noise) | 500 | [plot_combined_summary.py](Mathematical%20Example/plot_combined_summary.py) | [Mathematical Example](Mathematical%20Example/) | [Fig. 1](Mathematical%20Example/combined_model_error_robustness.png) |
| Mathematical | Heteroscedastic Gaussian noise ($\alpha = 0, 5$) | 500 | [run_experiment.py](Mathematical%20Example/heteroscedastic/run_experiment.py) | [csv](Mathematical%20Example/heteroscedastic/csv/) | [Fig. 2](Mathematical%20Example/heteroscedastic/figures/comparison_true_direction.png) |
| Mathematical | Outlier robustness (0%–10% outliers) | 500 | [run_outliers_experiment.py](Mathematical%20Example/outliers/run_outliers_experiment.py) | [csv](Mathematical%20Example/outliers/csv/) | [Fig. 3](Mathematical%20Example/outliers/outliers.png) |
| Engineering | Laser keyhole melting + 1,000-resample bootstrap | 90 | [keyhole.ipynb](Keyhole/keyhole.ipynb) · [bootstrap_keyhole.py](Keyhole/bootstrap_keyhole.py) | [data](Keyhole/data/) · [csv](Keyhole/csv/) | [Fig. 5](Keyhole/figures/bootstrap_intervals.png) |
| Pipe flow | Colebrook–White equation (2D basis invariance) | 10,000 | [colebrook.ipynb](Colebrook/colebrook.ipynb) · [plot_topview.py](Colebrook/plot_topview.py) | [csv](Colebrook/csv/) | [Fig. 6](Colebrook/figures/topview.png) |
| Pipe flow | Nikuradse rough-pipe experimental dataset | 436 | [run_nikuradse.py](Nikuradse/run_nikuradse.py) · [plot_nikuradse_4panel.py](Nikuradse/plot_nikuradse_4panel.py) | [data](Nikuradse/data/) · [csv](Nikuradse/csv/) | [Fig. 7](Nikuradse/figures/nikuradse_4panel.png) |
| Dynamical system | Malkus–Howard–Lorenz chaotic waterwheel | 10,000 | [malkus.ipynb](Malkus/malkus.ipynb) | [csv](Malkus/csv/) | Table IV |
| Additional cases | Rayleigh · Blasius · Rayleigh–Bénard · MHD | 182–1,000 | [plot_addition.py](plot_addition.py) | [Rayleigh](Rayleigh/) · [Blasius](Blasius/) · [Benard](Benard/) · [MHD](MHD/) | [Fig. 8](Addition.png) |
| Appendix B | Sobol-index estimator comparison (Gaussian kernel, KNN, KRR) | 50–5,000 | [compare_estimators.py](estimator_comparison/compare_estimators.py) | [csv](estimator_comparison/estimator_comparison.csv) | [Fig. 9](estimator_comparison/estimator_comparison.png) |
| Appendix C | 5-fold CV bandwidth selection across all physical benchmarks | — | [plot_cv_bandwidth_all7.py](plot_cv_bandwidth_all7.py) | Table VI | [Fig. 10](cv_bandwidth_all7.png) |

![Validation on the Nikuradse rough-pipe dataset](Nikuradse/figures/nikuradse_4panel.png)

## Run locally

Use **Python 3.10+**, then install the dependencies from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r SI-DL-main/requirements.txt
```

Core implementations:

- [`SI-DL-main/SI_DL.py`](SI-DL-main/SI_DL.py): Sobol-index estimator, Tukey-reweighted robust extension, Buckingham–Π null-space basis construction, and differential evolution search.
- [`Compare/MI-DL/midl.py`](Compare/MI-DL/midl.py): mutual-information-based dimensionless learning baseline used for comparisons.

## Citation

If you use SI-DL in your research, please cite:

Bao-Yuan Zhao, Lei Zhang, and Guowei He. *Variance-guided Dimensionless Learning* (2026).

```bibtex
@article{zhao2026sidl,
  title   = {Variance-guided Dimensionless Learning},
  author  = {Bao-Yuan Zhao and Lei Zhang and Guowei He},
  year    = {2026}
}
```

## Acknowledgements

This work was supported by the CAS Project for Young Scientists in Basic Research (YSBR-136) and the NSFC Excellence Research Group Program for "Multiscale Problems in Nonlinear Mechanics" (No. 12588201).
