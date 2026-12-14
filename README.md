# Variance-guided Dimensionless Learning (SI-DL)

Source code, datasets, and reproducibility scripts for:

> **Variance-guided Dimensionless Learning**  
> Bao-Yuan Zhao, Lei Zhang, and Guowei He  
> *The State Key Laboratory of Nonlinear Mechanics, Institute of Mechanics, Chinese Academy of Sciences*  
> *School of Engineering Sciences, University of Chinese Academy of Sciences*

## Repository Structure

| Path | Paper Reference | Description |
| :--- | :--- | :--- |
| `SI-DL-main/` | Sec. II & III | Core implementation of Sobol-index-based dimensionless learning (`SI_DL.py`) |
| `Compare/MI-DL/` | Sec. IV.A & IV.B | Mutual-information-based dimensionless learning baseline (`midl.py`) |
| `Mathematical Example/` | Sec. IV.A (Figs. 1–3) | Mathematical benchmark $u(x,y)=\sin(x+y)$: model error, sample size, noise (`plot_combined_summary.py`), heteroscedastic noise (`heteroscedastic/`), and outlier robustness (`outliers/`) |
| `Keyhole/` | Sec. IV.B (Table I, Figs. 4–5) | Laser keyhole melting experimental benchmark and 1,000-resample material-stratified bootstrap uncertainty analysis (`keyhole.ipynb`, `bootstrap_keyhole.py`, `plot_bootstrap.py`) |
| `Colebrook/` | Sec. IV.C (Table II, Fig. 6) | Colebrook–White turbulent pipe-flow benchmark and 2D basis-invariance landscape (`colebrook.ipynb`, `plot_topview.py`) |
| `Nikuradse/` | Sec. IV.C (Table III, Fig. 7) | Nikuradse sand-grain rough-pipe experimental validation across smooth, transitional, and fully rough regimes (`run_nikuradse.py`, `plot_nikuradse_4panel.py`) |
| `Malkus/` | Sec. IV.D (Table IV) | Malkus–Howard–Lorenz chaotic waterwheel ODE benchmark (`malkus.ipynb`) |
| `Rayleigh/`, `Blasius/`, `Benard/`, `MHD/` | Sec. IV.E (Table V, Fig. 8) | Additional physical validation cases combined by `plot_addition.py` into `Addition.{png,pdf,eps}` |
| `estimator_comparison/` | Appendix B (Fig. 9) | Comparison of leave-one-out Gaussian-kernel smoother, 5-fold CV KNN, and RBF KRR (`compare_estimators.py`) |
| `plot_cv_bandwidth_all7.py` | Appendix C (Table VI, Fig. 10) | 5-fold cross-validation bandwidth-selection curves across all physical benchmarks (`cv_bandwidth_all7.{png,pdf,eps}`) |

## Requirements

Python 3.10+ with packages listed in `SI-DL-main/requirements.txt`:

```bash
pip install -r SI-DL-main/requirements.txt
```
