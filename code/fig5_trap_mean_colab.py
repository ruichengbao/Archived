#!/usr/bin/env python3
"""Recompute End Matter Fig. 5 in one Colab cell or as a standalone script.

(a) ACTUAL neighboring trap separations: |lambda2-lambda1|, |lambda3-lambda2| <= 3.
(b) Neighboring MEAN particle separations: |<x2-x1>|, |<x3-x2>| <= 1.
Both panels use rho=3, kappa=1, cyclic trap endpoints, a stationary initial
state, and a free final mean. Endpoint jumps are included in the work.

No data downloads or other local Python files are required. Dependencies:
NumPy, SciPy, Matplotlib (already installed in Colab). Paste this entire file
into ONE Colab cell and run it. The default recomputes every curve and kink;
it typically takes 10--30 minutes on a single CPU, depending on the machine.

Command-line examples:
  python fig5_trap_mean_colab.py
  python fig5_trap_mean_colab.py --quick
  python fig5_trap_mean_colab.py --quick --stop 13 --outdir smoke_test
  python fig5_trap_mean_colab.py --reuse

For a quick Colab preview, set NOTEBOOK_QUICK=True below before running.
Caches are reused ONLY when --reuse or NOTEBOOK_REUSE=True is explicitly set.
PDF/PNG figures, raw curves, optimized paths, and kink information are saved.
The finite-dimensional minimization uses multistart local optimization; its
results are numerical optima, not a formal global-optimality certificate.
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
import sys, json, csv, time, argparse
from pathlib import Path
from contextlib import nullcontext
import numpy as np
from scipy.signal import lfilter
from scipy.optimize import minimize, brentq
import matplotlib
IN_NOTEBOOK = "ipykernel" in sys.modules or "google.colab" in sys.modules
if not IN_NOTEBOOK:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None

NOTEBOOK_QUICK = False
NOTEBOOK_REUSE = False
NOTEBOOK_OUTPUT = "fig5_trap_mean_results"
VERSION = "fig5-self-contained-v1"
RHO, KAPPA = 3.0, 1.0
# Complex notation q=q1+i*q2 and R=R1+i*R2 represents the two orthonormal
# relative coordinates. For either mean or trap differences u=(u12,u23),
# q or R = C[0]*u12+C[1]*u23. The center of mass remains at zero.
C = np.array([-1/np.sqrt(2)-1j/np.sqrt(6), -1j*np.sqrt(2/3)])
BLUE, RED = "#1f5fa8", "#c0392b"
# At a printed width of one PRL column (3.4 inches), labels are 10 pt and
# tick labels 8.5 pt. Sharing the vertical scale leaves room for square panels.
STYLE = {"font.size":9, "axes.titlesize":10, "axes.labelsize":10,
         "legend.fontsize":8.5, "xtick.labelsize":8.5, "ytick.labelsize":8.5,
         "axes.linewidth":.65, "lines.linewidth":1.25, "legend.frameon":False,
         "legend.handlelength":1.6, "savefig.dpi":300,
         "pdf.fonttype":42, "ps.fonttype":42}


def to_differences(q):
    """Invert the orthonormal relative-coordinate transformation."""
    return np.column_stack([-np.sqrt(2)*q.real,
                           q.real/np.sqrt(2)-np.sqrt(3/2)*q.imag])


def total_angle(q):
    radius = np.abs(q)
    mask = radius > max(1e-5, 1e-3*float(np.max(radius)))
    angles = np.unwrap(np.angle(q[mask]))
    return float((angles[-1]-angles[0])/np.pi) if len(angles)>1 else 0.0


class TrapRange:
    name, bound = "trap", 3.0
    description = "actual trap differences |lambda2-lambda1|, |lambda3-lambda2| <= 3"

    def nodes(self, T, npu, nmin):
        return max(nmin, int(np.ceil(npu*T)))

    def evaluate(self, z, T, gradient=True):
        """Exact propagation and exact jump-work for constant trap controls.

        q[j+1]=e*q[j]+b*R[j]. With cyclic trap endpoints, telescoping all
        jump energies gives W=sum_j R[j].(q[j+1]-q[j]).
        """
        u = np.asarray(z).reshape(-1,2); N = len(u); R = u@C
        A = -RHO+1j*KAPPA
        e = np.exp(A*T/N); b = np.expm1(A*T/N)/A; d = e-1
        qe = lfilter([b], [1,-e], R)
        q = np.r_[0j, qe[:-1]]
        work = float(np.vdot(R, d*q+b*R).real)
        if not gradient:
            return work, np.r_[0j,qe]
        adj = lfilter([np.conj(d)], [1,-np.conj(e)], R[::-1])[::-1]
        g = d*q+2*b.real*R+np.conj(b)*np.r_[adj[1:],0j]
        return work, (np.conj(C)[None,:]*g[:,None]).real.ravel()

    def slope(self, z, T):
        # Envelope derivative: differentiate at fixed normalized controls.
        eps = 1e-4
        return (self.evaluate(z,T+eps,False)[0]-
                self.evaluate(z,T-eps,False)[0])/(2*eps)

    def resample(self, z, N):
        u = np.asarray(z).reshape(-1,2)
        old = (np.arange(len(u))+.5)/len(u)
        new = (np.arange(N)+.5)/N
        return np.column_stack([np.interp(new,old,u[:,j]) for j in (0,1)]).ravel()

    def seed(self, N, half_turns, phase, sign=1):
        t = (np.arange(N)+.5)/N
        R = self.bound*np.exp(1j*(sign*np.pi*half_turns*t+phase))
        return np.clip(to_differences(R).ravel(),-self.bound,self.bound)

    def onset_slope(self):
        mu = np.hypot(RHO,KAPPA)
        return -2*self.bound**2*KAPPA**2/(2*RHO+mu)**2


class MeanRange:
    name, bound = "mean", 1.0
    description = "mean particle differences |<x2-x1>|, |<x3-x2>| <= 1"

    def nodes(self, T, npu, nmin):
        # Round down for the mean path, with a minimum of nmin intervals.
        return max(nmin, int(npu*T))

    def evaluate(self, z, T, gradient=True):
        """Exact quadratic work of a piecewise-linear mean path.

        The local increments give an O(N) evaluation of the quadratic form.
        A linear segment stays inside the convex mean-range rhombus
        when its two endpoints do.
        """
        u = np.asarray(z).reshape(-1,2)
        q = np.r_[0j,u@C]; dq = np.diff(q); h = T/len(u)
        kinetic = float(np.vdot(dq,dq).real/h)
        work = (kinetic-KAPPA*np.sum((np.conj(q[:-1])*q[1:]).imag)
                +.5*RHO*abs(q[-1])**2)
        if not gradient:
            return float(work), q
        g = np.zeros_like(q)
        g[:-1] -= 2*dq/h; g[1:] += 2*dq/h
        g[:-1] += 1j*KAPPA*q[1:]
        g[1:] -= 1j*KAPPA*q[:-1]
        g[-1] += RHO*q[-1]
        return float(work), (np.conj(C)[None,:]*g[1:,None]).real.ravel()

    def slope(self, z, T):
        q = np.r_[0j,np.asarray(z).reshape(-1,2)@C]
        kinetic = np.vdot(np.diff(q),np.diff(q)).real/(T/(len(q)-1))
        return float(-kinetic/T)

    def resample(self, z, N):
        u = np.vstack([[0.,0.],np.asarray(z).reshape(-1,2)])
        old = np.linspace(0,1,len(u)); new = np.linspace(0,1,N+1)
        return np.column_stack([np.interp(new,old,u[:,j]) for j in (0,1)])[1:].ravel()

    def seed(self, N, half_turns, phase, sign=1):
        t = np.arange(1,N+1)/N
        q = 1.4*self.bound*np.minimum(1.,6*t)*np.exp(1j*(sign*np.pi*half_turns*t+phase))
        return to_differences(q).ravel()

    def onset_slope(self):
        # Exact critical-mode amplitude for the present rho=3,kappa=1
        # rhombus; its optimal |initial velocity| is sqrt(2)*a*kappa/3.
        return -2*self.bound**2*KAPPA**2/9


def optimize(problem, z, T, refine=False):
    bound = problem.bound
    result = minimize(lambda u:problem.evaluate(u,T), np.clip(z,-bound,bound),
                      jac=True, method="L-BFGS-B", bounds=[(-bound,bound)]*len(z),
                      options={"maxiter":50000 if problem.name=="mean" else 15000,
                               "ftol":1e-16 if problem.name=="mean" else 1e-15,
                               "gtol":1e-11 if problem.name=="mean" else (5e-11 if refine else 2e-10),
                               "maxls":50,"maxcor":10 if problem.name=="mean" else 15})
    return float(result.fun),result.x,result


def diagnostics(problem,z,T):
    W,q = problem.evaluate(z,T,False)
    g = problem.evaluate(z,T)[1]; b = problem.bound
    return {"T":float(T),"W":float(W),"slope":float(problem.slope(z,T)),
            "winding_pi":total_angle(q),"N":int(len(z)//2),
            "projected_gradient":float(np.max(abs(z-np.clip(z-g,-b,b))))}


def save_scan(out,problem,config,rows,paths,complete):
    metadata = {"version":VERSION,"config":config,"complete":bool(complete),"rows":rows}
    (out/(problem.name+"_scan.json")).write_text(json.dumps(metadata,indent=2))
    np.savez_compressed(out/(problem.name+"_paths.npz"),
                        **{f"z{i}":z for i,z in enumerate(paths)})
    with (out/(problem.name+"_curve.csv")).open("w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def run_scan(problem,Ts,npu,nmin,out,reuse):
    config={"rho":RHO,"kappa":KAPPA,"bound":problem.bound,"npu":npu,
            "nmin":nmin,"durations":Ts.tolist(),"constraint":problem.description}
    cache=out/(problem.name+"_scan.json");pathfile=out/(problem.name+"_paths.npz")
    if reuse and cache.exists() and pathfile.exists():
        data=json.loads(cache.read_text())
        if data.get("version")==VERSION and data.get("complete") and data.get("config")==config:
            with np.load(pathfile) as p:
                paths=[p[f"z{i}"].copy() for i in range(len(data["rows"]))]
            print(f"[{problem.name}] explicitly reusing compatible completed scan",flush=True)
            return data["rows"],paths
        print(f"[{problem.name}] cache is incomplete or incompatible; recomputing",flush=True)
    elif reuse:
        print(f"[{problem.name}] no completed cache; computing",flush=True)
    print(f"[{problem.name}] fresh scan: {len(Ts)} durations, {npu:g} intervals/unit",flush=True)
    rows,paths,keep=[],[],[]; started=time.time()
    Tc=2*(np.pi-np.arctan(KAPPA/RHO))/KAPPA
    for i,T in enumerate(Ts):
        N=problem.nodes(T,npu,nmin)
        if T<=Tc:
            best=np.zeros(2*N)
        else:
            candidates=[problem.resample(z,N) for z in keep]
            broad=i%(8 if problem.name=="trap" else 10)==0 or not keep
            if problem.name=="trap":
                max_half=int(KAPPA*T/np.pi)+3
                current=int(np.floor(rows[-1]["winding_pi"])) if rows else 0
            else:
                max_half=int(KAPPA*T/(2*np.pi))+3
                current=int(round(abs(rows[-1]["winding_pi"]))) if rows else 0
            halfs=range(max_half+1) if broad else range(max(0,current-1),current+3)
            phases=(0.,np.pi/2,np.pi/3) if problem.name=="mean" or broad else (0.,np.pi/2)
            signs=(1,-1) if not keep else (1,)
            candidates.extend(problem.seed(N,h,p,sg) for sg in signs for h in halfs for p in phases)
            sols=sorted((optimize(problem,z,T) for z in candidates),key=lambda item:item[0])
            value,best,_=sols[0]
            keep=[];values=[]
            for W,z,_ in sols:
                if all(abs(W-v)>1e-9 for v in values):
                    keep.append(z);values.append(W)
                if len(keep)>=(6 if problem.name=="mean" else 5):break
            if value>-1e-11:best=np.zeros_like(best)
        row=diagnostics(problem,best,T);rows.append(row);paths.append(best)
        if i%5==0 or i==len(Ts)-1:
            print(f"[{problem.name}] {i+1:3d}/{len(Ts)} T={T:6.2f} W={row['W']:+.7f} "
                  f"slope={row['slope']:+.6f} angle/pi={row['winding_pi']:.3f} "
                  f"elapsed={(time.time()-started)/60:.1f} min",flush=True)
            save_scan(out,problem,config,rows,paths,i==len(Ts)-1)
    return rows,paths


def refine_crossings(problem,rows,paths,npu,nmin,factor,quick=False):
    """Continue each competing branch separately at a FIXED mesh.

    A collapsed pair is not treated as a zero of the work difference. If a
    metastable branch disappears at an endpoint, search for a bracket where
    both distinct minima exist before using Brent's root finder.
    """
    Tc=2*(np.pi-np.arctan(KAPPA/RHO))/KAPPA
    crossings=[{"T":float(Tc),"kind":"analytic onset","slope_left":0.,
                "slope_right":problem.onset_slope(),"slope_jump":problem.onset_slope()}]
    warnings=[]
    for i in range(1,len(rows)):
        if rows[i-1]["W"]>-1e-9 or rows[i]["slope"]-rows[i-1]["slope"]>=-.008:continue
        lo,hi=rows[i-1]["T"],rows[i]["T"]
        N=(max(nmin,int(npu*hi)) if problem.name=="mean"
           else max(nmin,int(np.ceil(npu*factor*(lo+hi)/2))))
        zl,zr=problem.resample(paths[i-1],N),problem.resample(paths[i],N)
        memo={}
        def pair(T):
            T=float(T)
            if T not in memo:
                wl,l,_=optimize(problem,zl,T,True);wr,r,_=optimize(problem,zr,T,True)
                distance=min(np.linalg.norm(l-r),np.linalg.norm(l+r))/(problem.bound*np.sqrt(len(l)))
                memo[T]=(wl-wr,wl,wr,l,r,distance)
            return memo[T]
        pad=.35 if quick else .18
        a,b=max(Tc+1e-5,lo-pad),hi+pad
        pa,pb=pair(a),pair(b)
        bracket=None
        if pa[5]>1e-3 and pb[5]>1e-3 and pa[0]<-1e-10 and pb[0]>1e-10:
            bracket=(a,b)
        else:
            valid=[]
            for t in np.linspace(a,b,25):
                p=pair(t)
                if p[5]>1e-3 and abs(p[0])>1e-10:valid.append((t,p[0]))
            for left,right in zip(valid,valid[1:]):
                if left[1]<0<right[1]:bracket=(left[0],right[0]);break
        if bracket is None:
            warnings.append(f"{problem.name}: no distinct-branch crossing isolated in [{lo:g},{hi:g}]")
            continue
        def difference(T):
            p=pair(T)
            if p[5]<1e-3:raise ValueError("competing branches merged inside bracket")
            return p[0]
        try:
            tx=brentq(difference,*bracket,xtol=2e-7)
        except ValueError as exc:
            warnings.append(f"{problem.name}: [{lo:g},{hi:g}]: {exc}");continue
        _,wl,wr,l,r,distance=pair(tx)
        dl,dr=diagnostics(problem,l,tx),diagnostics(problem,r,tx)
        jump=dr["slope"]-dl["slope"]
        if jump>=-.002:
            warnings.append(f"{problem.name}: nontransverse candidate near T={tx:g} not marked");continue
        record={"T":float(tx),"kind":"numerical branch crossing","N":N,
                "source_bracket":[lo,hi],"W":float((wl+wr)/2),
                "slope_left":dl["slope"],"slope_right":dr["slope"],"slope_jump":jump,
                "winding_left_pi":dl["winding_pi"],"winding_right_pi":dr["winding_pi"],
                "work_mismatch":float(abs(wl-wr)),"branch_distance":float(distance)}
        crossings.append(record)
        print(f"[{problem.name}] crossing T={tx:.6f}, slope jump={jump:+.6f}, N={N}",flush=True)
    for warning in warnings:print("Refinement note:",warning,flush=True)
    return sorted(crossings,key=lambda row:row["T"]),warnings


def slope_points(rows,crossings,start,stop):
    points=[(r["T"],r["slope"]) for r in rows]
    for kink in crossings:
        t=kink["T"]
        if start<=t<=stop:
            points=[p for p in points if abs(p[0]-t)>1e-9]
            points.extend([(t,kink["slope_left"]),(t,kink["slope_right"])])
    # Python's stable sort preserves the left/right order at a kink.
    points.sort(key=lambda p:p[0]);return np.asarray(points)


def draw_slope(ax,points,color):
    cuts=np.where(np.diff(points[:,1])<-.008)[0]+1
    for idx in np.split(np.arange(len(points)),cuts):
        if len(idx):ax.plot(points[idx,0],points[idx,1],color=color)


def make_figure(out,Ts,trap_rows,trap_kinks,mean_rows,mean_paths,mean_kinks,show):
    plt.rcParams.update(STYLE)
    fig,ax=plt.subplots(1,2,figsize=(3.4,1.9),sharey=True)
    fig.subplots_adjust(left=.16,right=.972,bottom=.25,top=.90,wspace=.14)
    for a,rows,kinks,color,label in (
        (ax[0],trap_rows,trap_kinks,RED,"(a)"),
        (ax[1],mean_rows,mean_kinks,BLUE,"(b)")):
        draw_slope(a,slope_points(rows,kinks,Ts[0],Ts[-1]),color)
        for k in kinks:
            if Ts[0]<=k["T"]<=Ts[-1]:a.axvline(k["T"],color=".7",ls=":",lw=.6)
        a.set_xlim(Ts[0],Ts[-1]);a.set_ylim(-.285,.02)
        a.set_xlabel(r"duration $T$",labelpad=2)
        a.set_xticks([5,25,45] if Ts[-1]-Ts[0]>35 else np.linspace(Ts[0],Ts[-1],3))
        a.set_yticks([0,-.1,-.2])
        a.tick_params(pad=2,length=2.5)
        # Panel letters are outside the axes, clear of curves and markers.
        a.text(0,1.02,label,transform=a.transAxes,fontsize=10,
               ha="left",va="bottom")
    ax[0].set_ylabel(r"$\mathrm{d}W^*/\mathrm{d}T$",labelpad=2)
    ax[1].tick_params(axis="y",left=False,labelleft=False)
    # The retained panel-(b) mean path, at T=29 in the default run.
    target=min(29.,float(Ts[-1]));j=int(np.argmin(abs(Ts-target)));Tshow=Ts[j]
    q=MeanRange().evaluate(mean_paths[j],float(Tshow),False)[1]
    # Pin the symmetry-related choice in the inset to the published orientation.
    # The stored numerical optimizer and its work are unchanged.
    if q[-1].real > 0:
        q = -q
    corners=np.array([[1,1],[1,-1],[-1,-1],[-1,1],[1,1]])@C
    # The inset occupies the empty upper-right region (y > -0.11),
    # above the work curves. Its time T=29 is specified in the caption.
    inset=ax[1].inset_axes([.56,.59,.40,.37])
    inset.fill(corners.real,corners.imag,color=".93",lw=0)
    inset.plot(corners.real,corners.imag,color=".5",lw=.6)
    inset.plot(q.real,q.imag,color=BLUE,lw=.9)
    inset.plot(q[-1].real,q[-1].imag,"o",color=".15",ms=2.4)
    inset.plot(0,0,"+",color=".15",ms=4,mew=.8)
    inset.set_aspect("equal");inset.set_xticks([]);inset.set_yticks([])
    pdf=out/"fig5_counting_trap.pdf";png=out/"fig5_counting_trap.png"
    fig.savefig(pdf);fig.savefig(png,dpi=300)
    print("\nFigure outputs:",pdf.resolve(),png.resolve(),sep="\n  ",flush=True)
    if show:plt.show()
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick",action="store_true",default=NOTEBOOK_QUICK,help="coarse full-range preview")
    parser.add_argument("--reuse",action="store_true",default=NOTEBOOK_REUSE,help="explicitly reuse compatible completed scans")
    parser.add_argument("--outdir",default=NOTEBOOK_OUTPUT)
    parser.add_argument("--start",type=float,default=3.)
    parser.add_argument("--stop",type=float,default=45.)
    parser.add_argument("--step",type=float,default=None)
    parser.add_argument("--trap-npu",type=float,default=None)
    parser.add_argument("--mean-npu",type=float,default=None)
    parser.add_argument("--no-show",action="store_true")
    args,unknown=parser.parse_known_args()  # ignores Colab/IPython's -f argument
    if args.stop<=args.start:parser.error("--stop must exceed --start")
    step=args.step if args.step is not None else (1. if args.quick else .25)
    tnpu=args.trap_npu if args.trap_npu is not None else (8. if args.quick else 48.)
    mnpu=args.mean_npu if args.mean_npu is not None else (2. if args.quick else 3.)
    if min(step,tnpu,mnpu)<=0:parser.error("step and mesh densities must be positive")
    nmin=50 if args.quick else 80
    Ts=np.arange(args.start,args.stop+step*1e-6,step)
    if Ts[-1]<args.stop-1e-8:Ts=np.r_[Ts,args.stop]
    out=Path(args.outdir);out.mkdir(parents=True,exist_ok=True)
    print(f"rho={RHO:g}, kappa={KAPPA:g}; cyclic trap endpoints; final mean is free.")
    print("Panel (a):",TrapRange.description)
    print("Panel (b):",MeanRange.description)
    print("Fresh computation is the default; cache reuse:",bool(args.reuse))
    if args.quick:print("QUICK PREVIEW: coarse meshes; use the default run for the manuscript figure.")
    started=time.time()
    tr,tz=run_scan(TrapRange(),Ts,tnpu,nmin,out,args.reuse)
    mr,mz=run_scan(MeanRange(),Ts,mnpu,nmin,out,args.reuse)
    print("Refining branch crossings at fixed meshes ...",flush=True)
    tk,tw=refine_crossings(TrapRange(),tr,tz,tnpu,nmin,1 if args.quick else 4,args.quick)
    mk,mw=refine_crossings(MeanRange(),mr,mz,mnpu,nmin,1,args.quick)
    info={"version":VERSION,"rho":RHO,"kappa":KAPPA,"quick":bool(args.quick),
          "trap_constraint":TrapRange.description,"mean_constraint":MeanRange.description,
          "trap_kinks":tk,"mean_kinks":mk,"refinement_notes":tw+mw}
    (out/"fig5_kinks.json").write_text(json.dumps(info,indent=2))
    make_figure(out,Ts,tr,tk,mr,mz,mk,IN_NOTEBOOK and not args.no_show)
    print(f"Marked crossings (including onset): trap={len(tk)}, mean={len(mk)}")
    print("Raw data:",out.resolve()/"trap_curve.csv",out.resolve()/"mean_curve.csv",
          out.resolve()/"fig5_kinks.json",sep="\n  ")
    print(f"Completed in {(time.time()-started)/60:.1f} min.",flush=True)


if __name__=="__main__":
    # In Colab, NumPy may already have been imported. Environment variables
    # alone then do not limit BLAS threads; apply a runtime limit as well.
    context=threadpool_limits(limits=1) if threadpool_limits is not None else nullcontext()
    with context:
        main()
