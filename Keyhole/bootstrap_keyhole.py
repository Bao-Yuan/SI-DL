"""Material-stratified, source-group-LOO bootstrap; CV-selected Gaussian bandwidth 0.0707.
Run: ../.venv/bin/python bootstrap_keyhole.py (from Keyhole), or use absolute path.
Intervals are marginal percentile intervals conditional on the three materials and bandwidth.
"""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import sys,json,argparse
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'SI-DL-main'))
import SI_DL
BANDWIDTH=float(np.geomspace(0.01,0.5,25)[12])
RADIUS=5.0*BANDWIDTH
COLS=['etaP','Vs','rho','cp','Tl-T0','r0','alpha']
D=np.array([[2,1,-3,2,0,1,2],[-3,-1,0,-2,0,0,-1],[1,0,1,0,0,0,0],[0,0,0,-1,1,0,0]])
B=np.asarray(SI_DL.calc_basis(D,3))
DATA=pd.read_csv(ROOT/'data/dataset_keyhole.csv')
LOGX=np.log(DATA[COLS].to_numpy());Y=DATA['e*'].to_numpy()
GROUPS=[np.flatnonzero(DATA.source.to_numpy()==v) for v in sorted(DATA.source.unique())]
def score(u,y,ids):
    # Match current mirrored, standardized, radius-truncated kernel. Exclude all
    # copies of the held-out original measurement, including their mirror images.
    std=np.std(u);std=std if std>0 else 1.
    fit=np.concatenate([u,2*u.min()-u,2*u.max()-u]);src=np.tile(np.arange(len(u)),3)
    dist=np.abs(u[:,None]-fit[None,:])/std
    valid=ids[:,None]!=ids[src][None,:]
    mask=(dist<=RADIUS)&valid
    empty=~mask.any(axis=1)
    for i in np.flatnonzero(empty):
        nearest=np.argsort(dist[i])[:8];nearest=nearest[valid[i,nearest]]
        if not len(nearest): nearest=np.argsort(np.where(valid[i],dist[i],np.inf))[:8];nearest=nearest[valid[i,nearest]]
        mask[i,nearest]=True
    w=np.exp(-.5*(dist/BANDWIDTH)**2)*mask
    sums=w.sum(axis=1);under=sums<=np.finfo(float).eps
    w[under]=mask[under];sums=w.sum(axis=1)
    m=np.sum(w*y[src][None,:],axis=1)/sums
    yc=y-y.mean();return float(np.clip(yc@(m-m.mean())/(yc@yc),0,1))
def run(rep):
    rng=np.random.default_rng(20261209+rep)
    ids=np.concatenate([rng.choice(g,len(g),replace=True) for g in GROUPS])
    x=LOGX[ids];y=Y[ids]
    def objective(a):
        w=SI_DL.params_to_omegas(a,B,1)[0]
        return -score(x@w,y,ids) if np.max(abs(w))>1e-12 else 1e6
    best=None
    for restart in range(2):
        r=differential_evolution(objective,[(-2,2)]*3,maxiter=80,popsize=10,seed=rep*2+restart,polish=True)
        if best is None or r.fun<best.fun: best=r
    w=SI_DL.params_to_omegas(best.x,B,1)[0];stable=abs(w[5])>1e-8
    normalized=w*(-3/w[5]) if stable else np.full(7,np.nan)
    return dict(replicate=rep,score=-best.fun,success=bool(best.success),normalization_valid=stable,n_unique=len(np.unique(ids)),nfev=best.nfev,**dict(zip(COLS,normalized)))
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--replicates',type=int,default=1000);parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    # Check score equivalence on non-resampled observations.
    exp_df=pd.read_csv(ROOT/'csv/exponents.csv').query('method == "SI-DL"').set_index('variable')
    exp_col='r0_fixed_minus3_exponent' if 'r0_fixed_minus3_exponent' in exp_df.columns else 'exponent'
    w=exp_df.loc[COLS,exp_col].to_numpy()
    u=LOGX@w
    expected=SI_DL.explained_variance_score(u,Y,bandwidth=BANDWIDTH)['S_cov']
    actual=score(u,Y,np.arange(len(Y)));assert abs(expected-actual)<1e-10,(expected,actual)
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(run,range(args.replicates)):
            rows.append(row)
            if len(rows)%20==0:
                pd.DataFrame(rows).to_csv(ROOT/'csv/bootstrap_samples.csv',index=False);print(f'{len(rows)}/{args.replicates}',flush=True)
    samples=pd.DataFrame(rows);samples.to_csv(ROOT/'csv/bootstrap_samples.csv',index=False)
    known=[2,-1,-2,-2,-2,-3,-1];summary=[]
    for c,k,point in zip(COLS,known,w):
        lo,median,hi=np.nanpercentile(samples[c],[5,50,95]);summary.append(dict(variable=c,point_estimate=point,median=median,ci_lower=lo,ci_upper=hi,known_ke_squared=k,known_within_interval=bool(lo<=k<=hi)))
    table=pd.DataFrame(summary);table.to_csv(ROOT/'csv/bootstrap_intervals.csv',index=False)
    (ROOT/'csv/bootstrap_settings.json').write_text(json.dumps(dict(replicates=args.replicates,restarts=2,bandwidth=BANDWIDTH,seed=20261209,maxiter=80,popsize=10,leave_out='all copies of original observation',interval='marginal percentile 90%',success_count=int(samples.success.sum()),invalid_normalizations=int((~samples.normalization_valid).sum()),baseline_score=actual),indent=2))
    from plot_bootstrap import plot_results
    plot_results()
    print(table.to_string(index=False),flush=True)
if __name__=='__main__':main()
