"""Plot the selected fit and all 25 cross-validation errors."""
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator, FuncFormatter
if __package__:
    from .groups import pressure_groups
else:
    from groups import pressure_groups

BASE = Path(__file__).resolve().parent
FIG = BASE / 'figures'
FIG.mkdir(exist_ok=True)
RESULTS = BASE / 'results' / 'selected_h01919'

ink='#1b2835'
mpl.rcParams.update({'font.family':'DejaVu Serif','font.size':11.5,'mathtext.fontset':'stix',
  'axes.edgecolor':ink,'axes.labelcolor':ink,'text.color':ink,'axes.linewidth':1,
  'xtick.color':ink,'ytick.color':ink,'xtick.direction':'in','ytick.direction':'in',
  'xtick.major.size':4.5,'ytick.major.size':4.5,'axes.axisbelow':True,
  'xtick.major.pad':5,'ytick.major.pad':5,'ps.fonttype':42,'svg.fonttype':'path'})

def save(fig,name):
    for ext in ('png','eps'):
        fig.savefig(FIG/f'{name}.{ext}',dpi=215,bbox_inches='tight',pad_inches=.065,facecolor='white')
    plt.close(fig)

def points(a,x,y,groups):
    for ind,name,color,marker in groups:
        a.scatter(x[ind],y[ind],s=32 if marker!='^' else 39,c=color,marker=marker,
                  linewidth=.42,edgecolor='white',zorder=4,label=f'{name}  ($n={len(ind)}$)')
    a.tick_params(which='both',top=True,right=True)
    a.grid(which='major',color='#e4e9ed',lw=.6)

def full_friction_axis(a):
    """Use equal increments of 100 u_tau/U_inf for both full-data figures."""
    a.set_yscale('linear')
    a.set_ylim(1.85,5.80)
    a.yaxis.set_major_locator(FixedLocator(np.arange(2,5.51,.5)))
    a.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
    a.yaxis.set_minor_locator(NullLocator())

def full_si(chosen, z, beta):
    """Show all 192 observations in the three pressure classes."""
    w=np.asarray(chosen['exponents'])
    x = z['all192_SI_DL_pi']
    y = z['Y'] * 100
    np.testing.assert_allclose(x,np.exp(np.einsum('ij,j->i',np.log(z['X']),w)),rtol=1e-12)
    fig,a=plt.subplots(figsize=(6.7,4.65))
    a.set_xscale('log')
    full_friction_axis(a)
    a.set_xlim(x.min()/1.05, x.max()*1.05)
    ticks = [3,4,5,6,8,10,12]
    a.set_xticks(ticks,labels=[str(v) for v in ticks])
    a.xaxis.set_minor_locator(NullLocator())
    points(a,x,y,pressure_groups(z['dataset'], beta))
    a.legend(loc='upper right',frameon=False,fontsize=11.2,handletextpad=.2,borderpad=.3)
    a.set_xlabel(r'$\Pi_{\mathrm{SI}}$',fontsize=17,labelpad=3)
    a.set_ylabel(r'$10^2\,u_\tau/U_\infty$',fontsize=17,labelpad=4)
    a.text(.045,.142,r'SI-DL  ($N=192$)',fontsize=13,transform=a.transAxes)
    a.text(.045,.051,r'$h^* = $'+format(chosen['h'],'.5f'),
           fontsize=12.4,transform=a.transAxes)
    save(fig,'dixit_si_192_h01919')

def bandwidth_curve(chosen):
    """Normalized validation errors at the final SI-DL direction."""
    grid = np.array([row['h'] for row in chosen['cv_curve']])
    values = np.array([row['nmse'] for row in chosen['cv_curve']])
    k = int(values.argmin())
    assert grid[k] == chosen['h'] and values[k] == chosen['cv_nmse']
    fig, ax = plt.subplots(figsize=(5.65,3.65))
    ax.set_xscale('log')
    ax.plot(grid,values,color='#1664a4',marker='o',ms=4.4,lw=1.55,zorder=2)
    ax.axvline(grid[k],ls='--',color='#dc8575',lw=1.05)
    ax.scatter(grid[k],values[k],s=57,c='#c64832',zorder=4,edgecolor='white',
               linewidth=.7,label=r'$h^*='+format(grid[k],'.5f')+'$')
    ax.set_xticks([.01,.02,.05,.1,.2,.5],labels=['0.01','0.02','0.05','0.10','0.20','0.50'])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(which='major',color='#e4e9ed',lw=.65)
    ax.set_xlabel(r'Bandwidth $h$',fontsize=14)
    ax.set_ylabel('5-fold CV norm. MSE',fontsize=13)
    ax.legend(loc='upper center',frameon=False,handletextpad=.25,fontsize=11.5)
    ax.margins(y=.085)
    ax.tick_params(top=True,right=True,which='both')
    save(fig,'dixit_cv_192_h01919')


def main():
    chosen = json.loads((RESULTS / 'selection.json').read_text())
    with np.load(RESULTS / 'predictions.npz') as pred, np.load(BASE / 'data' / 'dixit_table_I.npz') as table:
        for field in ('X', 'Y', 'dataset'):
            np.testing.assert_array_equal(pred[field], table[field])
        full_si(chosen, pred, table['beta'])
    bandwidth_curve(chosen)


if __name__ == '__main__':
    main()
