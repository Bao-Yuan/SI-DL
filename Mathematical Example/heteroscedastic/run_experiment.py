"""Separate 2x2 heteroscedastic experiment (noise 10%, 30%; alpha 0, 5); original model_error is unchanged."""
from pathlib import Path
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import sys
import numpy as np
import pandas as pd
from scipy.integrate import quad
from sklearn.model_selection import train_test_split
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,RBF
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from concurrent.futures import ProcessPoolExecutor

ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1]
sys.path[:0]=[str(PROJECT/'SI-DL-main'),str(PROJECT/'Compare/MI-DL')]
import SI_DL,midl
for folder in ['csv','figures']:(ROOT/folder).mkdir(exist_ok=True)

NOISE_RATIOS=[0.10,0.30]
ALPHAS=[0,5]
N_SAMPLES=500
SI_BANDWIDTH=0.02

# x+y has triangular density on [0,10]; integrals are population quantities.
def expectation(f):
    return quad(lambda t:f(np.sin(t))*t/25,0,5,epsabs=1e-12,epsrel=1e-12)[0]+quad(lambda t:f(np.sin(t))*(10-t)/25,5,10,epsabs=1e-12,epsrel=1e-12)[0]

MEAN=expectation(lambda u:u);VAR=expectation(lambda u:u*u)-MEAN**2
rng=np.random.default_rng(42);x=rng.uniform(0,5,N_SAMPLES);y=rng.uniform(0,5,N_SAMPLES);u0=np.sin(x+y);z=rng.normal(size=N_SAMPLES)
TRAIN,TEST=train_test_split(np.arange(N_SAMPLES),test_size=.25,random_state=42)
THETA=np.linspace(0,np.pi,241)

def run_case(pair):
    ratio,alpha=pair;c=ratio*np.sqrt(VAR)
    moment=expectation(lambda u:(1+alpha*u*u)**2)
    logmoment=expectation(lambda u:np.log((1+alpha*u*u)**2))
    factor=np.exp(logmoment)/moment
    sigma=c*(1+alpha*u0*u0)/np.sqrt(moment);u=u0+sigma*z
    denom=float(np.var(u[TRAIN],ddof=0));ref=c*c/denom
    tag=f'noise{round(ratio*100):02d}_alpha{alpha}'
    pd.DataFrame(dict(x=x,y=y,u0=u0,z=z,sigma=sigma,u=u,train=np.isin(np.arange(N_SAMPLES),TRAIN))).to_csv(ROOT/f'csv/{tag}_samples.csv',index=False)
    rows=[]
    for index,theta in enumerate(THETA):
        v=np.cos(theta)*x+np.sin(theta)*y
        info=midl.information_lower_bound(v,u,k_neighbors=6,random_state=42)
        score=SI_DL.explained_variance_score(v,u,bandwidth=SI_BANDWIDTH)
        model=make_pipeline(StandardScaler(),GaussianProcessRegressor(kernel=ConstantKernel(1,constant_value_bounds='fixed')*RBF(1,length_scale_bounds='fixed'),alpha=1e-12,normalize_y=False,optimizer=None,random_state=42))
        model.fit(v[TRAIN,None],u[TRAIN]);prediction=model.predict(v[TEST,None]);mse=np.mean((u[TEST]-prediction)**2)
        rows.append(dict(theta_over_pi=theta/np.pi,mi_error=info['epsilon_lb']/denom,si_error=(1-score['S_cov'])*np.var(u,ddof=0)/denom,si_error_raw=(1-score['S_cov_raw'])*np.var(u,ddof=0)/denom,gpr_error=mse/denom,gpr_raw_mse=mse,bandwidth=score['bandwidth'],reference=ref,mi_theory=c*c*factor/denom))
        if index%60==0:print(tag,index+1,'/241',flush=True)
    pd.DataFrame(rows).to_csv(ROOT/f'csv/{tag}_errors.csv',index=False)
    return dict(tag=tag,noise_ratio=ratio,alpha=alpha,c=c,population_var_u0=VAR,normalizer_squared=moment,logmoment=logmoment,mi_to_si_ratio=factor,noise_variance=expectation(lambda a:c*c*(1+alpha*a*a)**2/moment),n_mi_si=len(u),n_gpr_train=len(TRAIN),n_gpr_test=len(TEST),full_output_variance=float(np.var(u,ddof=0)),train_output_variance=denom,si_theory_raw=c*c,mi_theory_raw=c*c*factor,reference_normalized=ref,si_theory_normalized=ref,mi_theory_normalized=c*c*factor/denom)

def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':13.5,'axes.linewidth':1.1,'savefig.facecolor':'white'})
    summary=pd.read_csv(ROOT/'csv/theory_summary.csv')
    t_grid=np.linspace(0.,10.,500);u_clean_grid=np.sin(t_grid)

    fig=plt.figure(figsize=(8.6,6.4))
    outer=GridSpec(2,2,figure=fig,hspace=0.19,wspace=0.13,left=0.105,right=0.97,top=0.945,bottom=0.095)

    for row in summary.itertuples():
        i=NOISE_RATIOS.index(row.noise_ratio);j=ALPHAS.index(int(row.alpha))
        inner=outer[i,j].subgridspec(2,1,height_ratios=[0.85,1.85],hspace=0.05)
        ax_top=fig.add_subplot(inner[0,0])
        ax_bot=fig.add_subplot(inner[1,0])

        d=pd.read_csv(ROOT/f'csv/{row.tag}_errors.csv')
        samp=pd.read_csv(ROOT/f'csv/{row.tag}_samples.csv')
        t=samp.x.to_numpy()+samp.y.to_numpy();u_vals=samp.u.to_numpy()
        sig_grid=row.c*(1.+row.alpha*u_clean_grid**2)/np.sqrt(row.normalizer_squared)

        # Top strip: opaque tint colors ensure identical rendering in PNG and EPS.
        ax_top.fill_between(t_grid,u_clean_grid-2*sig_grid,u_clean_grid+2*sig_grid,color='#f5ded7',lw=0,zorder=1)
        ax_top.scatter(t,u_vals,s=6.5,color='#6b8db5',edgecolors='none',zorder=2)
        ax_top.plot(t_grid,u_clean_grid,color='#222222',lw=1.25,zorder=3)
        ax_top.set_xlim(0,10);ax_top.set_ylim(-1.95,1.95)
        ax_top.set_xticks([]);ax_top.set_yticks([-1,0,1])
        if j!=0:ax_top.set_yticklabels([])
        else:ax_top.set_ylabel(r'$u$',fontsize=14)
        ax_top.tick_params(axis='y',labelsize=12)
        ax_top.grid(color='#eceff2',lw=.5);ax_top.set_axisbelow(True)
        panel_tag=['(a)','(b)','(c)','(d)'][i*2+j]
        ax_top.set_title(panel_tag,loc='left',fontsize=14.5,fontweight='bold',pad=5)
        ax_top.set_title(rf'Noise $= {row.noise_ratio:.0%},\ \alpha = {int(row.alpha)}$'.replace('%',r'\%'),loc='center',fontsize=14.5,pad=5)

        # Bottom panel: zoomed log error curves
        for col,label,color in [('mi_error','MI-DL','#3268a8'),('si_error','SI-DL','#d26b4f'),('gpr_error','GPR','#398267')]:
            ax_bot.plot(d.theta_over_pi,d[col],lw=2.0,color=color,label=label)
        ax_bot.axhline(row.reference_normalized,color='#222222',ls='--',lw=1.7,zorder=4,label='SI theory')
        ax_bot.axhline(row.mi_theory_normalized,color='#784b9c',ls='-.',lw=1.7,zorder=5,label='MI theory')
        ax_bot.axvline(.25,color='#b8bec4',ls=':',lw=1,zorder=0)

        ax_bot.set_yscale('log')
        ax_bot.set_xlim(.20,.30)
        if i==0:
            ax_bot.set_ylim(2.2e-3,2.2e-1)
            ax_bot.set_yticks([0.003,0.01,0.03,0.1])
            ax_bot.set_yticklabels(['0.003','0.01','0.03','0.1'])
        else:
            ax_bot.set_ylim(2.2e-2,3.0e-1)
            ax_bot.set_yticks([0.03,0.05,0.1,0.2])
            ax_bot.set_yticklabels(['0.03','0.05','0.1','0.2'])
        ax_bot.set_xticks([.20,.25,.30])
        if j!=0:ax_bot.set_yticklabels([])
        else:ax_bot.set_ylabel('Normalized MSE',fontsize=14)
        if i==1:ax_bot.set_xlabel(r'$\theta/\pi$',fontsize=14.5)
        else:ax_bot.set_xticklabels([])
        ax_bot.tick_params(labelsize=12.5)
        ax_bot.grid(color='#e5e8eb',lw=.6);ax_bot.set_axisbelow(True)

        if i==0 and j==0:
            ax_bot.legend(
                loc='upper center',
                bbox_to_anchor=(0.5,1.0),
                ncol=2,
                frameon=False,
                fontsize=11.5,
                handlelength=1.6,
                handletextpad=0.45,
                columnspacing=0.85,
                labelspacing=0.22,
                borderaxespad=0.25,
            )

    for ext in ['png','eps']:fig.savefig(ROOT/f'figures/comparison_true_direction.{ext}',dpi=250,bbox_inches='tight',pad_inches=0.05)
    plt.close(fig)

def main():
    pairs=[(c,a) for c in NOISE_RATIOS for a in ALPHAS]
    with ProcessPoolExecutor(max_workers=4) as pool:rows=list(pool.map(run_case,pairs))
    table=pd.DataFrame(rows);table.to_csv(ROOT/'csv/theory_summary.csv',index=False)
    assert np.allclose(table.noise_variance,table.si_theory_raw,atol=1e-12)
    assert np.allclose(table.reference_normalized,table.si_theory_normalized)
    assert np.allclose(table[table.alpha==0].mi_to_si_ratio,1)
    assert (table[table.alpha>0].mi_to_si_ratio<1).all()
    print(table.to_string(index=False),flush=True);plot()

if __name__=='__main__':main()
