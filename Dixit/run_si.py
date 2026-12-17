"""Run SI-DL on the turbulent skin friction dataset (Dixit et al., 2024)."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.optimize import differential_evolution

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / 'SI-DL-main'))
import SI_DL as si

OUTPUT = BASE / 'results' / 'selected_h01919'
DE_SEED = 1096
CV_SEED = 50
FOLDS = 5
GRID = np.geomspace(0.01, 0.50, 25)
DIMENSIONS = np.array([[1, 2, 3, 1, 1, 1], [-1, -1, -2, 0, 0, 0]], float)
BASIS = np.asarray(si.calc_basis(DIMENSIONS, 4))


def score(lp, y):
    return si.cross_validated_explained_variance_score(
        lp, y, bandwidths=GRID, cv=FOLDS, random_state=CV_SEED)


def run():
    with np.load(BASE / 'data' / 'dixit_table_I.npz') as data:
        X, y, dataset = data['X'], data['Y'], data['dataset']
    assert X.shape == (192, 6) and len(np.unique(dataset)) == 44
    log_x = np.log(X)

    def coordinate(params):
        w = si.params_to_omegas(params, BASIS, 1)[0]
        return w, np.einsum('ij,j->i', log_x, w)

    def objective(params):
        w, lp = coordinate(params)
        if np.max(np.abs(w)) <= 1.e-12:
            return 1.e6
        return -score(lp, y)['S_cov']

    opt = differential_evolution(
        objective, [(-2., 2.)] * len(BASIS), seed=DE_SEED, maxiter=500,
        popsize=10, tol=1.e-4, polish=True, updating='immediate', workers=1)
    if not opt.success:
        raise RuntimeError(opt.message)
    w, _ = coordinate(opt.x)
    w = w / w[0]
    np.testing.assert_allclose(DIMENSIONS @ w, 0., atol=1.e-12)
    lp = np.einsum('ij,j->i', log_x, w)
    fit = score(lp, y)
    np.testing.assert_allclose(fit['S_cov'], -opt.fun, rtol=0., atol=1.e-10)
    grouped = [1 + w[2], -w[5], -w[2], w[4] + w[5]]
    u, nu, m, d, ds, th = X.T
    terms = np.column_stack((u*d/nu, ds/th, u*nu/m, ds/d))
    np.testing.assert_allclose(np.einsum('ij,j->i', np.log(terms), grouped),
                               lp, rtol=0., atol=1.e-11)
    error = fit['m_hat'] - y
    mse, variance = np.mean(error**2), np.var(y)
    curve = [dict(h=b['bandwidth'], nmse=b['cv_mse']/variance, mse=b['cv_mse'],
                  fold_mse_std=b['cv_mse_std']) for b in fit['bandwidth_cv_results']]
    assert len(curve) == 25 and min(curve, key=lambda p:p['nmse'])['h'] == fit['bandwidth']
    result = dict(
        seed=DE_SEED, cv_seed=CV_SEED, cv_folds=FOLDS, n=len(y), h=fit['bandwidth'],
        maxiter=500, nit=int(opt.nit), success=bool(opt.success), evaluations=int(opt.nfev),
        exponents=w.tolist(), grouped=grouped,
        order=['Re_delta', 'H', 'U_inf*nu/M', 'delta_star/delta'],
        S_cov=fit['S_cov'], S_cov_raw=fit['S_cov_raw'],
        cv_nmse=fit['bandwidth_cv_mse']/variance,
        loo=dict(rmse=np.sqrt(mse), nmse=mse/variance, nrmse_std=np.sqrt(mse)/np.std(y),
                 rel_l2=np.sqrt(np.mean(error**2)/np.mean(y**2)), mape=np.mean(abs(error/y))),
        cv_curve=curve)
    print({k:result[k] for k in ('seed','nit','h','S_cov','cv_nmse','grouped','loo')}, flush=True)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    (OUTPUT / 'selection.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    np.savez_compressed(OUTPUT / 'predictions.npz', X=X, Y=y, dataset=dataset,
                        all192_SI_DL_pi=np.exp(lp), all192_SI_DL_loo=fit['m_hat'])
    return result


if __name__ == '__main__':
    run()
