"""Plot group posteriors for the two code assignments. Requires numpy and matplotlib."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def probability(x, snr, groups):
    centers = np.array([-3., -1., 1., 3.])
    logw = -snr * (x[:, None] - centers)**2 / 10
    w = np.exp(logw - logw.max(axis=1, keepdims=True))
    return (w @ np.array([float(g == 'B') for g in groups])) / w.sum(axis=1)

def make_figure(output):
    x = np.linspace(-4, 4, 1601)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.77))
    fig.subplots_adjust(left=.077, right=.975, top=.76, bottom=.19, wspace=.15)
    dark, mid, grid = '#182741','#52617A','#DBE2E9'
    colors = ['#64748B','#182741']
    groups = {'A': '#9A5B13', 'B': '#0F766E'}
    for ax, code in zip(axes, ['BAAB','ABAB']):
        ax.set_title(code, fontsize=14, weight='bold', color=dark, loc='left', pad=27)
        ax.set(xlim=(-4,4), ylim=(-.03,1.03), xticks=[-3,-1,1,3], yticks=[0,.5,1])
        ax.tick_params(colors=mid,labelsize=10,length=0,pad=6)
        for side, sp in ax.spines.items():
            sp.set_visible(side in ['left','bottom'])
            sp.set_color(grid)
        ax.axhline(.5, color=mid,lw=1,ls=(0,(3,3)))
        for v,g in zip([-3,-1,1,3],code):
            ax.axvline(v, color=grid, lw=.9, zorder=0)
            ax.text(v,1.07,g,ha='center',va='bottom',color=groups[g],fontsize=11,weight='bold')
        for j,snr in enumerate([1,5]):
            y=probability(x,snr,code)
            ax.plot(x,y, color=colors[j], lw=2.3, label=f'SNR = {snr}', ls=['--','-'][j])
            if code=='ABAB':
                v=probability(np.array([1.]),snr,code)[0]
                ax.scatter(1,v,c=colors[j],edgecolors='white',s=49,zorder=3)
                ax.annotate(f'{v:.1%}',(1,v),xytext=(7,8 if j==0 else -15),textcoords='offset points',color=colors[j],fontsize=10)
        ax.set_xlabel(r'Noisy coordinate $r$',color=mid,fontsize=10,labelpad=6)
    axes[0].set_ylabel(r'$P(G=B\mid r)$',color=dark,fontsize=11)
    axes[1].legend(loc='upper right',bbox_to_anchor=(1.03,1.32),ncol=2,frameon=False,fontsize=10,columnspacing=1.2,labelcolor=dark)
    fig.savefig(output,dpi=190,facecolor='white')
    plt.close(fig)
if __name__ == "__main__":
    make_figure(Path('abab-baab.png'))
