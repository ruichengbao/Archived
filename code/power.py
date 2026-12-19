"""Compute the regularized powers in Fig. S3. Use --quick for a coarser grid."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import solve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import landscape as base
import bounded as finite

ROOT=base.ROOT
DATA=ROOT/'data'
FIGS=ROOT


def penalty_work(T: float, beta: float, n: int=240):
    """Exact piecewise-linear quadratic minimization for L=1,M=0,alpha=1,rho=3."""
    dt=T/n
    D=np.eye(n)
    D[np.arange(1,n),np.arange(n-1)]=-1
    mass=np.diag(np.r_[np.full(n-1,2*dt/3),dt/3])
    off=np.full(n-1,dt/6)
    mass+=np.diag(off,1)+np.diag(off,-1)
    integral=np.r_[np.full(n-1,dt),dt/2]
    H=.5*(D.T@D)/dt+(beta-.5)*mass+np.outer(integral,integral)/(2*(T+2))
    H[-1,-1]+=.75
    linear=-2*integral/(T+2)
    x=solve(2*H,-linear,assume_a='pos')
    total=float(x@H@x+linear@x+2/(T+2))
    external=total-beta*float(x@mass@x)
    residual=float(np.max(np.abs(2*H@x+linear)))
    return external,total,residual


def run(quick=False):
    DATA.mkdir(exist_ok=True);FIGS.mkdir(exist_ok=True)
    n=48 if quick else 96
    durations=np.unique(np.r_[np.linspace(.8,8,25 if not quick else 8),np.linspace(9,36,22 if not quick else 6)])
    rows=[]; warm_R=None; warm_s=None
    for T in durations:
        _,sol=finite.solve_global(1.,3.,float(T),1.,0.,2.,n,continuation=warm_R)
        warm_R=sol.control
        Ws,_,_,s=base.saturating_force_optimum(1.,3.,float(T),1.,0.,s0=1.,N=n,x0=warm_s)
        warm_s=s[1:]
        W2,_,r2=penalty_work(float(T),2.,n=120 if quick else 240)
        W06,_,r06=penalty_work(float(T),.6,n=120 if quick else 240)
        rows.append(dict(T=T,W_finite_R=sol.work,W_saturation=Ws,W_beta2_external=W2,
                         W_beta06_external=W06,P_finite_R=-sol.work/T,P_saturation=-Ws/T,
                         P_beta2=-W2/T,P_beta06=-W06/T,finite_R_projected_kkt=sol.projected_kkt,
                         saturation_max_abs_s=float(np.max(np.abs(s))),
                         beta_max_gradient=max(r2,r06),intervals=n))
    table=pd.DataFrame(rows)
    suffix='_quick' if quick else ''
    table.to_csv(DATA/f'power_regularizations{suffix}.csv',index=False)
    mesh=[]
    if not quick:
        for T in (5.,10.,30.):
            row={"T":T}
            for nn in (64,128):
                _,r=finite.solve_global(1.,3.,T,1.,0.,2.,nn)
                sw,_,_,s=base.saturating_force_optimum(1.,3.,T,1.,0.,N=nn)
                row[f'W_range_n{nn}']=r.work
                row[f'W_saturation_n{nn}']=sw
                row[f'max_abs_s_n{nn}']=float(np.max(np.abs(s)))
            mesh.append(row)
        pd.DataFrame(mesh).to_csv(DATA/'power_regularizations_mesh.csv',index=False)
    summary={"method":"exact constant-control propagation; unbounded-extension tanh minimization; exact piecewise-linear quadratic penalty",
             "intervals":n,"penalty_intervals":120 if quick else 240,
             "finite_range_power_limit":2/9,"saturation_power_limit":.5,
             "max_finite_range_kkt":float(table.finite_R_projected_kkt.max()),
             "max_penalty_gradient":float(table.beta_max_gradient.max()),
             "largest_saturation_extension":float(table.saturation_max_abs_s.max()),
             "penalty_beta2_max_signed_power":float(table.P_beta2.max()),
             "penalty_beta06_max_signed_power":float(table.P_beta06.max()),
             "mesh_checks":mesh}
    (DATA/f'power_regularizations_summary{suffix}.json').write_text(json.dumps(summary,indent=2)+'\n')
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9,
                         "legend.fontsize": 7, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6))
    tc = base.critical_time(1., 3.)
    for letter, a in zip("abc", ax):
        a.set_xlabel(r"duration $T$")
        a.text(.03, .91, f"({letter})", transform=a.transAxes, fontsize=8)
    for a, column, limit, label, title in zip(
        ax[:2], ["P_finite_R", "P_saturation"], [2/9, .5],
        ["finite range", "saturating force"],
        [r"$|R|\leq R_{\max}$", r"$g(s)=\alpha s_0\tanh(s/s_0)$"]
    ):
        a.plot(table["T"], table[column], "o-", ms=2.0, lw=1.1, label=label)
        a.axhline(limit, color=".35", ls="--", lw=1, label=r"$P_\infty$")
        a.set_title(title)
        a.set_ylim(-.02, limit * 1.1)
    ax[0].axvline(tc, color=".25", ls=":", lw=1, label=r"$T_c$")
    ax[0].set_ylabel(r"$P_{\rm ext}=-W_{\rm ext}/T$")
    ax[2].plot(table["T"], table.P_beta2, lw=1.8, label=r"physical $\beta=2$")
    ax[2].plot(table["T"], table.P_beta06, lw=1.8, label=r"underweighted $\beta=0.6$")
    ax[2].axhline(0, color=".35", lw=.7)
    ax[2].set_xlim(-.3, 19)
    ax[2].set_ylim(-.35, .035)
    ax[2].set_title("hidden-cost optimum")
    for a in ax:
        a.legend(frameon=False, loc="lower right")
    fig.tight_layout(w_pad=.35, pad=.45)
    stem=f'figS10_power_regularizations{suffix}'
    fig.savefig(FIGS/f'{stem}.pdf',bbox_inches='tight')

    fig.savefig(FIGS/f'{stem}.png',dpi=220,bbox_inches='tight')

    plt.close(fig)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick',action='store_true')
    run(parser.parse_args().quick)
