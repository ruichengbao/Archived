#!/usr/bin/env python3
"""Reproduce Figs. 2, 4, S1 and S4-S6 of arXiv:2607.20420v2.

Use python figures.py --only 2 S1 for a short run. See README.md for
the separate calculation of Fig. 5 and the other panels.
"""
import argparse
import os
import sys
import time
import numpy as np
from scipy.optimize import minimize, brentq
from scipy.linalg import expm
import matplotlib
IN_NOTEBOOK = "ipykernel" in sys.modules
if not IN_NOTEBOOK:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

OUT = "revised_figures"
_MEMO = {}                                           # data shared between figures within one run

# colors: one meaning per color across all figures
cB, cG, cR = "#1f5fa8", "#e0a020", "#c0392b"      # |s|<=s_max or one wall / saturating force / |R|<=R_max or two walls
cK = "0.15"
STYLE = {"font.size": 7.5, "axes.titlesize": 7.8, "axes.labelsize": 7.8, "legend.fontsize": 6.6,
         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.4,
         "legend.frameon": False, "legend.handlelength": 1.6, "savefig.dpi": 300}


def _style():
    plt.rcParams.update(STYLE)


if IN_NOTEBOOK:                                     # sharper previews in the notebook (the saved files are vector PDFs)
    try:
        from matplotlib_inline.backend_inline import set_matplotlib_formats
        set_matplotlib_formats("retina")
    except Exception:
        pass


def _save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name + ".pdf")
    fig.savefig(path)                                 # vector PDF, the file used in the manuscript
    print("   wrote", path, flush=True)
    if IN_NOTEBOOK:
        plt.show()
    plt.close(fig)


def _memo(key, compute):
    if key not in _MEMO:
        _MEMO[key] = compute()
    return _MEMO[key]

# ==============================================================================================
# 1. Linear dimer: exact solutions, exact cyclic branches under |s|<=a, direct transcription
# ==============================================================================================
# ---------------------------------------------------------------- exact unregularized solution
def Delta(alpha, rho, T):
    return 2 * alpha**2 * np.cos(alpha * T) + alpha * (rho + 1) * np.sin(alpha * T) + rho * (1 - np.cos(alpha * T))

def Tc(alpha, rho):
    """First positive zero of Delta_alpha (critical duration)."""
    w = abs(alpha)
    f = lambda T: Delta(w, rho, T)
    Ts = np.linspace(1e-6, 2 * np.pi / w, 40001)
    v = f(Ts)
    i = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0][0]
    return brentq(f, Ts[i], Ts[i + 1], xtol=1e-14)

def W_unreg(alpha, rho, T, L, M):
    """Closed-form minimum work (valid for T < Tc)."""
    if abs(alpha) < 1e-12:
        return 2 * L**2 / (T + 2) + M**2 * (2 + (rho - 1) * T) / (4 * (rho * T + 2))
    C, S = np.cos(alpha * T), np.sin(alpha * T); Q = 1 - C
    K = 2 * alpha**2 * C + alpha * rho * S
    return (K * L**2 - alpha * Q * L * M + (K + (rho - 1) * Q) * M**2 / 4) / Delta(alpha, rho, T)

def T_ext(alpha, rho):
    """First zero of K: beyond it the rigid-translation optimum extracts work (M=0)."""
    w = abs(alpha)
    return (np.pi - np.arctan(2 * w / rho)) / w

# ---------------------------------------------------------------- exact cyclic hard-bound branches
def cyclic_constants(alpha, rho):
    w = abs(alpha)
    d = np.arctan(rho / (2 * w)); h = np.sin(d); k = np.cos(d)
    return dict(w=w, delta=d, h=h, k=k, E=2 * w - h * k, C0=1.5 * np.pi + d, tau0=1.5 * np.pi + d + 1 - h)

def one_wall_family(alpha, rho, a, family, q):
    """Exact one-wall stationary branches for |s|<=a, cyclic target.  Returns T(q), W(q), P(q)."""
    c = cyclic_constants(alpha, rho); w, d, h, E = c['w'], c['delta'], c['h'], c['E']
    S = np.sqrt(1 - q**2); H = np.sqrt(1 - h**2 * q**2)
    th = np.arccos(-q); ph = np.arcsin(h * q)
    if family == 'SS':
        Lph, P = th + d + ph, E * q - S - h * H
    elif family == 'A':
        Lph, P = 2 * np.pi - th + d + ph, E * q + S - h * H
    elif family == 'B':
        Lph, P = th + np.pi + d - ph, E * q - S + h * H
    T = (Lph + P) / w
    W = -w * a**2 * P / (2 * (1 + q))
    return T, W, P

def two_wall_W(alpha, rho, a, T):
    c = cyclic_constants(alpha, rho)
    W = -c['w'] * a**2 / 2 * (c['w'] * np.asarray(T) - c['C0'])
    return np.where(c['w'] * np.asarray(T) >= c['tau0'], W, np.nan)

def one_wall_branch_curve(alpha, rho, a, nq=40001):
    """The relevant one-wall branch (SS continued into A), as a curve (T, W, q) ordered by q along the branch."""
    q = np.linspace(1e-9, 1.0, nq)
    Tss, Wss, Pss = one_wall_family(alpha, rho, a, 'SS', q)
    Ta, Wa, Pa = one_wall_family(alpha, rho, a, 'A', q)
    m1 = Pss >= 0; m2 = Pa >= 0
    # SS part (q increasing up to 1), then A part (q decreasing from 1)
    T = np.r_[Tss[m1], Ta[m2][::-1]]; W = np.r_[Wss[m1], Wa[m2][::-1]]; qq = np.r_[q[m1], q[m2][::-1]]
    return T, W, qq

def cyclic_hard_envelope(alpha, rho, a, Tgrid):
    """Exact optimal cyclic work under |s|<=a (lower envelope of zero, one-wall, two-wall)."""
    Tb, Wb, qb = one_wall_branch_curve(alpha, rho, a)
    W1 = np.full_like(Tgrid, np.nan, dtype=float)
    # use only the part of the branch before its duration maximum (fold)
    imax = np.argmax(Tb)
    Tm, Wm = Tb[:imax + 1], Wb[:imax + 1]
    o = np.argsort(Tm)
    inside = (Tgrid >= Tm.min()) & (Tgrid <= Tm.max())
    W1[inside] = np.interp(Tgrid[inside], Tm[o], Wm[o])
    W2 = two_wall_W(alpha, rho, a, Tgrid)
    Wstar = np.fmin(np.fmin(np.where(np.isnan(W1), 0.0, W1), np.where(np.isnan(W2), np.inf, W2)), 0.0)
    return Wstar, W1, W2

def T_one_to_two(alpha, rho, a=1.0):
    """Duration at which the one-wall and two-wall branches cross (second kink); nan if no crossing."""
    c = cyclic_constants(alpha, rho)
    if c['E'] <= 1 - c['h']:
        return np.nan
    Tb, Wb, qb = one_wall_branch_curve(alpha, rho, a, nq=400001)
    imax = np.argmax(Tb)
    Tm, Wm = Tb[:imax + 1], Wb[:imax + 1]
    D = Wm - (-c['w'] * a**2 / 2 * (c['w'] * Tm - c['C0']))
    ok = c['w'] * Tm >= c['tau0']
    idx = np.where(ok[:-1] & ok[1:] & (np.sign(D[:-1]) != np.sign(D[1:])))[0]
    if len(idx) == 0:
        return np.nan
    i = idx[0]
    return Tm[i] - D[i] * (Tm[i + 1] - Tm[i]) / (D[i + 1] - D[i])

def one_wall_path(alpha, rho, a, T, n=600):
    """Exact one-wall optimal path s(t) at duration T (SS or A family)."""
    c = cyclic_constants(alpha, rho); w, d, h = c['w'], c['delta'], c['h']
    Tb, Wb, qb = one_wall_branch_curve(alpha, rho, a, nq=200001)
    imax = np.argmax(Tb)
    j = np.argmin(np.abs(Tb[:imax + 1] - T)); q = qb[j]
    # determine family: SS for the first part, A after q reached 1
    fam = 'SS' if j <= np.argmax(qb) else 'A'
    cc = q * a / (1 + q); Af = a - cc
    th = np.arccos(-q); ph = np.arcsin(h * q)
    th0 = th if fam == 'SS' else 2 * np.pi - th
    Tsol, Wsol, P = one_wall_family(alpha, rho, a, fam, np.array([q]))
    p = P[0] / w; psi = d + ph
    t = np.linspace(0, T, n); s = np.empty_like(t)
    t1 = th0 / w; t2 = t1 + p
    m = t <= t1; s[m] = cc + Af * np.cos(w * t[m] - th0)
    m = (t > t1) & (t <= t2); s[m] = a
    m = t > t2; s[m] = cc + Af * np.cos(w * (t[m] - t2))
    return t, s

def two_wall_path(alpha, rho, a, T, n=600):
    c = cyclic_constants(alpha, rho); w, d, h = c['w'], c['delta'], c['h']
    tot = T - c['C0'] / w
    pm = 0.5 * (tot + (1 - h) / w); pp = 0.5 * (tot - (1 - h) / w)
    t = np.linspace(0, T, n); s = np.empty_like(t)
    t1 = np.pi / (2 * w); t2 = t1 + pp; t3 = t2 + np.pi / w; t4 = t3 + pm
    m = t <= t1; s[m] = a * np.sin(w * t[m])
    m = (t > t1) & (t <= t2); s[m] = a
    m = (t > t2) & (t <= t3); s[m] = a * np.cos(w * (t[m] - t2))
    m = (t > t3) & (t <= t4); s[m] = -a
    m = t > t4; s[m] = -a * np.cos(w * (t[m] - t4))
    return t, s

# ---------------------------------------------------------------- direct transcription solvers
def _lin_mats(T, n):
    """Matrices for piecewise-linear s on n intervals (nodes 1..n, s_0=0)."""
    h = T / n
    Kk = np.zeros((n + 1, n + 1)); Mm = np.zeros((n + 1, n + 1))
    for i in range(n):
        Kk[i:i + 2, i:i + 2] += np.array([[1, -1], [-1, 1]]) / h
        Mm[i:i + 2, i:i + 2] += h * np.array([[2, 1], [1, 2]]) / 6
    c = np.full(n + 1, h); c[0] = c[-1] = h / 2
    return Kk[1:, 1:], Mm[1:, 1:], c[1:]

def solve_hard_s(alpha, rho, T, L, M, a, n=100, starts=None, rng=None):
    """min J over piecewise-linear s with |s|<=a, linear force g=alpha s."""
    Kk, Mm, c = _lin_mats(T, n)
    e = np.zeros(n); e[-1] = 1
    # J = 1/2 s^T H s + b^T s + const, with int sdot^2 = s^T Kk s and int s^2 = s^T Mm s
    H = Kk - alpha**2 * Mm + alpha**2 * np.outer(c, c) / (T + 2) + 0.5 * rho * np.outer(e, e)
    b = -2 * L * alpha * c / (T + 2) - 0.5 * M * e
    const = 2 * L**2 / (T + 2) + M**2 / 4
    return _box_qp(H, b, const, a, n, starts, rng)

def _box_qp(H, b, const, a, n, starts, rng):
    f = lambda z: (0.5 * z @ H @ z + b @ z + const, H @ z + b)
    rng = rng or np.random.default_rng(0)
    t = np.arange(1, n + 1) / n
    S = list(starts or [])
    S += [np.zeros(n), 1e-3 * rng.standard_normal(n)]
    for amp in (a, 0.5 * a):
        for k in (1, 2, 3):
            S.append(amp * np.clip(3 * np.sin(k * np.pi * t), -1, 1))
            S.append(-amp * np.clip(3 * np.sin(k * np.pi * t), -1, 1))
    best = None
    for z0 in S:
        r = minimize(f, np.clip(z0, -a, a), jac=True, method='L-BFGS-B', bounds=[(-a, a)] * n,
                     options={'maxiter': 20000, 'ftol': 1e-15, 'gtol': 1e-11})
        if best is None or r.fun < best.fun - 1e-12:
            best = r
    return best.fun, best.x

def R_maps(T, n, rho):
    """Piecewise-constant R on n intervals; exact s.  Returns quadratic data for
    K2 = int sdot^2, S2 = int s^2, Z = int s, and s_T, as functions of R."""
    h = T / n; E1 = np.exp(-rho * h); E2 = np.exp(-2 * rho * h)
    A = np.zeros((n + 1, n))
    for i in range(n):
        A[i + 1] = E1 * A[i]; A[i + 1, i] += (1 - E1) / rho
    K2 = np.zeros((n, n)); S2 = np.zeros((n, n)); Zv = np.zeros(n)
    for i in range(n):
        ei = np.zeros(n); ei[i] = 1
        u = A[i] - ei / rho
        K2 += rho / 2 * (1 - E2) * np.outer(u, u)
        Zv += h * ei / rho + (1 - E1) / rho * u
        S2 += h * np.outer(ei, ei) / rho**2 + (1 - E1) / rho**2 * (np.outer(ei, u) + np.outer(u, ei)) \
              + (1 - E2) / (2 * rho) * np.outer(u, u)
    return A, K2, S2, Zv

def solve_finite_R(alpha, rho, T, L, M, Rmax, n=80, starts=None, rng=None):
    A, K2, S2, Zv = R_maps(T, n, rho)
    sT = A[n]
    # J = (2L - alpha Zv.R)^2/(2(T+2)) + K2/2 - alpha^2 S2/2 + (M - sT.R)^2/4 + (rho-1)(sT.R)^2/4
    H = alpha**2 * np.outer(Zv, Zv) / (T + 2) + K2 - alpha**2 * S2 + 0.5 * np.outer(sT, sT) + 0.5 * (rho - 1) * np.outer(sT, sT)
    H = 0.5 * (H + H.T)
    b = -2 * L * alpha * Zv / (T + 2) - 0.5 * M * sT
    const = 2 * L**2 / (T + 2) + M**2 / 4
    f, R = _box_qp(H, b, const, Rmax, n, starts, rng)
    return f, R, A @ R

def solve_saturating(alpha, rho, T, L, M, s0, n=80, starts=None, nq=4):
    """Smooth saturation g(s) = alpha s0 tanh(s/s0); piecewise-linear s with Gauss quadrature."""
    h = T / n
    xg, wg = np.polynomial.legendre.leggauss(nq); xg = 0.5 * (xg + 1); wg = 0.5 * wg * h
    def fun(z):
        s = np.r_[0.0, z]
        ds = np.diff(s)
        K = 0.5 * np.sum(ds**2) / h
        # quadrature points: s(x) = s_i + x ds_i
        sq = s[:-1, None] + xg[None, :] * ds[:, None]
        g = alpha * s0 * np.tanh(sq / s0); gp = alpha / np.cosh(sq / s0)**2
        G = np.sum(wg[None, :] * g)
        U = 0.5 * np.sum(wg[None, :] * g**2)
        sT = s[-1]
        J = (2 * L - G)**2 / (2 * (T + 2)) + K - U + (M - sT)**2 / 4 + (rho - 1) * sT**2 / 4
        # gradient
        dJ_dG = -(2 * L - G) / (T + 2)
        wgt = wg[None, :] * (dJ_dG * gp - g * gp)          # d/d(sq) of (dJ/dG*G - U)
        grad = np.zeros_like(s)
        grad[:-1] += np.sum(wgt * (1 - xg[None, :]), axis=1)
        grad[1:] += np.sum(wgt * xg[None, :], axis=1)
        grad[1:] += ds / h; grad[:-1] -= ds / h
        grad[-1] += -(M - sT) / 2 + (rho - 1) * sT / 2
        return J, grad[1:]
    t = np.arange(1, n + 1) / n
    S = list(starts or []) + [np.zeros(n), 1e-3 * np.sin(np.pi * t)]
    for amp in (0.3, 1.0, 2.0, 4.0):
        S += [amp * s0 * np.sin(np.pi * t), -amp * s0 * np.sin(np.pi * t), amp * s0 * np.sin(2 * np.pi * t)]
    best = None
    for z0 in S:
        r = minimize(fun, z0, jac=True, method='L-BFGS-B', options={'maxiter': 20000, 'ftol': 1e-15, 'gtol': 1e-11})
        if best is None or r.fun < best.fun - 1e-12:
            best = r
    return best.fun, best.x


# ==============================================================================================
# 2. Three-particle network with cyclic nonreciprocal couplings (repeated kinks)
# ==============================================================================================
RHO, KAPPA, A_BOUND = 3.0, 1.0, 1.0
P = np.array([[-2 / 3, -1 / 3], [1 / 3, -1 / 3], [1 / 3, 2 / 3]])          # x = P (s12, s23), center fixed
Qo = np.array([[1, -1, 0], [1, 1, -2]]).T / np.array([np.sqrt(2), np.sqrt(6)])


def network(rho=RHO, kappa=KAPPA):
    bp = (rho - 1) / 3 + kappa / np.sqrt(3); bm = (rho - 1) / 3 - kappa / np.sqrt(3)
    d = -(bp + bm)
    return np.array([[d, bm, bp], [bp, d, bm], [bm, bp, d]])


def build(T, n, B):
    """Quadratic form: W = 1/2 z^T H z, z = (u_1..u_n), u_i = (s12, s23)(t_i); Hk = kinetic part."""
    h = T / n
    K = 0.5 * (B - B.T); S = 0.5 * (B + B.T)
    G = P.T @ P; KA = P.T @ K @ P; TT = P.T @ (np.eye(3) - S) @ P
    N = 2 * (n + 1)
    Hk = np.zeros((N, N)); Ha = np.zeros((N, N))
    for i in range(n):
        a, b = slice(2 * i, 2 * i + 2), slice(2 * i + 2, 2 * i + 4)
        Hk[a, a] += 2 * G / h; Hk[b, b] += 2 * G / h; Hk[a, b] -= 2 * G / h; Hk[b, a] -= 2 * G / h
        Ha[b, a] -= KA; Ha[a, b] -= KA.T                                   # - x_{i+1}^T K x_i
    H = Hk + 0.5 * (Ha + Ha.T)
    H[-2:, -2:] += TT
    return H[2:, 2:], Hk[2:, 2:]


def local_min(H, a, z0):
    f = lambda z: (0.5 * z @ H @ z, H @ z)
    r = minimize(f, np.clip(z0, -a, a), jac=True, method='L-BFGS-B', bounds=[(-a, a)] * len(z0),
                 options={'maxiter': 50000, 'ftol': 1e-16, 'gtol': 1e-11})
    return r.fun, r.x


def to_q(z):
    u = np.vstack([[0.0, 0.0], z.reshape(-1, 2)])
    return (Qo.T @ (P @ u.T)).T


def winding(z):
    q = to_q(z); r = np.hypot(q[:, 0], q[:, 1])
    th = np.unwrap(np.arctan2(q[:, 1], q[:, 0])[r > 1e-3])
    return th[-1] - th[0] if len(th) > 1 else 0.0


def circle_start(n, a, half_turns, phase, sign):
    t = np.arange(1, n + 1) / n
    th = sign * np.pi * half_turns * t + phase
    ramp = np.minimum(1.0, 6 * t)
    q = 1.4 * a * ramp * np.vstack([np.cos(th), np.sin(th)])
    u = np.linalg.lstsq(P, Qo @ q, rcond=None)[0]
    return u.T.ravel()


def resample(z, n_new):
    u = np.vstack([[0.0, 0.0], z.reshape(-1, 2)])
    t_old = np.linspace(0, 1, len(u)); t_new = np.linspace(0, 1, n_new + 1)
    return np.c_[np.interp(t_new, t_old, u[:, 0]), np.interp(t_new, t_old, u[:, 1])][1:].ravel()


def scan(Ts, nodes_per_unit=4.0, nmin=80, a=A_BOUND, verbose=True):
    B = network()
    sign = None
    rows, keep, zs = [], [], []
    for it, T in enumerate(Ts):
        n = max(nmin, int(nodes_per_unit * T))
        H, Hk = build(T, n, B)
        cands = [resample(z, n) for z in keep]
        if sign is None:
            sign_list = (1, -1)
        else:
            sign_list = (sign,)
        mmax = int(KAPPA * T / (2 * np.pi)) + 3
        m_now = int(round(abs(rows[-1][3]) / np.pi)) if rows else 0
        broad = (it % 10 == 0)
        ms = range(0, mmax + 1) if broad else range(max(0, m_now - 1), m_now + 3)
        for sg in sign_list:
            for m in ms:
                for ph in (0.0, np.pi / 2, np.pi / 3):
                    cands.append(circle_start(n, a, m, ph, sg))
        sols = sorted((local_min(H, a, z0) for z0 in cands), key=lambda s: s[0])
        best_W, best_z = sols[0]
        # keep a few distinct low-lying solutions for continuation
        keep = []
        for W, z in sols:
            if all(abs(W - W2) > 1e-9 for W2, _ in keep):
                keep.append((W, z))
            if len(keep) >= 6:
                break
        keep = [z for _, z in keep]
        th = winding(best_z)
        if sign is None and abs(th) > 1.0:
            sign = int(np.sign(th))
        slope = -(0.5 * best_z @ Hk @ best_z) / T
        rows.append((T, best_W, slope, th, n))
        zs.append(best_z)
        if verbose and (it % 20 == 0 or it == len(Ts) - 1):
            print(f"   scan T={T:6.2f}  W*={best_W:+.5f}  dW*/dT={slope:+.5f}  winding={th / np.pi:+.2f} pi", flush=True)
    return np.array(rows), zs


def refine_kinks(rows, zs, a=A_BOUND, nodes_per_unit=4.0, nmin=80, jump=0.008):
    """Locate each kink between neighbouring scan points T_i < T_{i+1} with a slope jump.
    The branch optimal at T_i (left) and the one optimal at T_{i+1} (right) are continued with warm starts;
    bisection on the sign of W_right - W_left gives the crossing (a right branch that does not yet exist
    collapses onto the left one and is treated as not optimal)."""
    B = network()
    out, brackets = [], []
    sl = rows[:, 2]
    for i in range(1, len(rows)):
        if sl[i] - sl[i - 1] > -jump:
            continue
        T1, T2 = rows[i - 1, 0], rows[i, 0]
        n = max(nmin, int(nodes_per_unit * T2))
        zl, zr = resample(zs[i - 1], n), resample(zs[i], n)
        def solve_from(T, z):
            H, Hk = build(T, n, B)
            W, z = local_min(H, a, z)
            return W, z, -(0.5 * z @ Hk @ z) / T
        if rows[i - 1, 1] > -1e-9:                       # onset from the idle protocol
            lo, hi = T1, T2
            while hi - lo > 1e-5:
                mid = 0.5 * (lo + hi)
                W, _, _ = solve_from(mid, zr)
                lo, hi = (lo, mid) if W < -1e-10 else (mid, hi)
            W, z, s = solve_from(hi, zr)
            out.append((hi, s, winding(z) / np.pi, 0.0))
            brackets.append(None)
            print(f"onset at T={hi:.4f}: right slope {s:+.5f}")
            continue
        lo, hi = T1, T2
        while hi - lo > 1e-5:
            mid = 0.5 * (lo + hi)
            Wl, zl_m, _ = solve_from(mid, zl)
            Wr, zr_m, _ = solve_from(mid, zr)
            if Wr < Wl - 1e-11:
                hi = mid
            else:
                lo = mid
        Wl, zl_m, s_l = solve_from(lo, zl); Wr, zr_m, s_r = solve_from(hi, zr)
        T_k = 0.5 * (lo + hi)
        out.append((T_k, s_r - s_l, winding(zl_m) / np.pi, winding(zr_m) / np.pi))
        brackets.append((T1, T2, zs[i - 1], zs[i]))
        print(f"kink at T={T_k:.4f}: slope jump {s_r - s_l:+.5f}, winding {winding(zl_m)/np.pi:.2f}pi -> {winding(zr_m)/np.pi:.2f}pi")
    return np.array(out), brackets


def refine_fine(T1, T2, zl, zr, nodes_per_unit, a=A_BOUND, pad_lo=0.4, pad_hi=0.2, tol=1e-4):
    """Relocate one kink on a finer mesh: the two scan solutions bracketing it are resampled to n nodes and
    re-optimized; bisection on W_right - W_left over the widened bracket [T1 - pad_lo, T2 + pad_hi]."""
    B = network()
    n = max(80, int(nodes_per_unit * (T2 + pad_hi)) + 1)
    zl, zr = resample(zl, n), resample(zr, n)
    def solve_from(T, z):
        H, Hk = build(T, n, B)
        W, z = local_min(H, a, z)
        return W, z, -(0.5 * z @ Hk @ z) / T
    lo, hi = T1 - pad_lo, T2 + pad_hi
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        Wl, _, _ = solve_from(mid, zl)
        Wr, _, _ = solve_from(mid, zr)
        lo, hi = (lo, mid) if Wr < Wl - 1e-11 else (mid, hi)
    _, zl_m, s_l = solve_from(lo, zl); _, zr_m, s_r = solve_from(hi, zr)
    return 0.5 * (lo + hi), s_r - s_l, winding(zl_m) / np.pi, winding(zr_m) / np.pi, n


def disk_exact(T, kappa=KAPPA, rho=RHO, A=1.0):
    Th = np.linspace(-np.pi, kappa * T / 2 + 2 * np.pi, 400001)
    v = Th**2 / T - kappa * Th + kappa * np.sin(Th) + rho * (1 - np.cos(Th))
    j = np.argmin(v)
    return A**2 * v[j], Th[j]


def disk_kinks(nmax=12, kappa=KAPPA, rho=RHO):
    return np.array([2 * ((2 * k + 1) * np.pi - np.arctan(kappa / rho)) / kappa for k in range(nmax)])


# ==============================================================================================
# 3. General multiparticle Ornstein-Uhlenbeck networks (anomaly, exact T_c, T_c <= 2 pi/kappa)
# ==============================================================================================
def expm_and_Phi(A, T):
    N = A.shape[0]
    Z = np.zeros((2 * N, 2 * N)); Z[:N, :N] = A; Z[:N, N:] = np.eye(N)
    E = expm(Z * T)
    return E[:N, :N], E[:N, N:]


def det_fun(T, Gam, k, F):
    K = 0.5 * (F - F.T); S = 0.5 * (F + F.T)
    eA, Ph = expm_and_Phi(np.linalg.solve(Gam, K), T)
    return np.linalg.det(2 * Gam @ eA + (k - S - K) @ Ph)


def first_zero(f, Tmax, nT=1500):
    Ts = np.linspace(1e-4, Tmax, nT); v = np.array([f(T) for T in Ts])
    idx = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
    return brentq(f, Ts[idx[0]], Ts[idx[0] + 1], xtol=1e-12) if len(idx) else np.inf


def kappa_of(Gam, F):
    Gi = np.diag(1 / np.sqrt(np.diag(Gam)))
    return np.linalg.norm(Gi @ (0.5 * (F - F.T)) @ Gi, 2)


def trap_work(qf, qdf, qddf, T, Gam, k, F, n=400000):
    """Original definition: smooth part int lamdot^T k (lam - q) dt plus the two endpoint jumps."""
    t = np.linspace(0, T, n + 1)
    q, qd, qdd = qf(t), qdf(t), qddf(t)
    ki = np.linalg.inv(k)
    lam = q + ki @ (Gam @ qd - F @ q)
    lamd = qd + ki @ (Gam @ qdd - F @ qd)
    W = np.trapezoid(np.einsum('it,ij,jt->t', lamd, k, lam - q), t)
    W += 0.5 * lam[:, 0] @ k @ lam[:, 0]                       # jump 0 -> lam(0+), q(0)=0
    qT = q[:, -1]
    W += 0.5 * qT @ k @ qT - 0.5 * (lam[:, -1] - qT) @ k @ (lam[:, -1] - qT)   # jump lam(T-) -> 0
    return W


def check_ou_networks():
    # (ii) the dimer
    for a, b in ((1.8, 0.2), (2.2, -0.2), (2.0, 0.0)):
        F = np.array([[-a, a], [b, -b]])
        rho, al = 1 + a + b, (a - b) / 2
        D = lambda T: 2 * al**2 * np.cos(al * T) + al * (rho + 1) * np.sin(al * T) + rho * (1 - np.cos(al * T))
        tg = first_zero(lambda T: det_fun(T, np.eye(2), np.eye(2), F), 2 * np.pi / abs(al) + 1)
        td = first_zero(D, 2 * np.pi / abs(al) + 1)
        print(f"dimer (a,b)=({a},{b}): T_c from general determinant {tg:.10f}, from Delta_alpha {td:.10f}")

    # (iii) random translation-invariant networks with unequal frictions and stiffnesses
    rng = np.random.default_rng(7)
    worst = 0.0
    for N in (3, 4, 6, 8):
        for trial in range(4):
            while True:
                F = rng.normal(0, 0.6, (N, N)); F -= np.diag(F.sum(axis=1))
                Gam = np.diag(rng.uniform(0.5, 2.0, N)); k = np.diag(rng.uniform(0.5, 2.0, N))
                if np.all(np.linalg.eigvals(np.linalg.solve(Gam, k - F)).real > 0.05):
                    break
            kap = kappa_of(Gam, F)
            tc = first_zero(lambda T: det_fun(T, Gam, k, F), 2 * np.pi / kap + 2)
            worst = max(worst, tc * kap / (2 * np.pi))
            print(f"N={N}: kappa={kap:.4f}  T_c={tc:.5f}  2pi/kappa={2*np.pi/kap:.5f}")
    print(f"max T_c*kappa/(2 pi) over all samples = {worst:.4f}  (bound: <= 1)")

    # (i) work identity for a circular loop of the mean configuration
    N = 4
    F = rng.normal(0, 0.6, (N, N)); F -= np.diag(F.sum(axis=1))
    Gam = np.diag([1.0, 1.3, 0.7, 1.1]); k = np.diag([1.0, 0.8, 1.5, 1.2])
    Gih = np.diag(1 / np.sqrt(np.diag(Gam)))
    Kt = Gih @ (0.5 * (F - F.T)) @ Gih
    U, sv, Vt = np.linalg.svd(Kt); kap = sv[0]; e1, e2 = Vt[0], U[:, 0]
    Aamp = 0.7
    for T in (np.pi / kap, 2 * np.pi / kap, 4 * np.pi / kap):
        Om = 2 * np.pi / T
        for sgn in (1, -1):
            qf = lambda t: Gih @ (Aamp * (np.outer(e1, np.cos(Om * t) - 1) + np.outer(e2, sgn * np.sin(Om * t))))
            qdf = lambda t: Gih @ (Aamp * Om * (np.outer(e1, -np.sin(Om * t)) + np.outer(e2, sgn * np.cos(Om * t))))
            qddf = lambda t: Gih @ (Aamp * Om**2 * (np.outer(e1, -np.cos(Om * t)) + np.outer(e2, -sgn * np.sin(Om * t))))
            Wd = trap_work(qf, qdf, qddf, T, Gam, k, F)
            Wf = 4 * np.pi**2 * Aamp**2 / T - 2 * np.pi * Aamp**2 * sgn * (e2 @ Kt @ e1)
            print(f"loop T*kappa/2pi={T*kap/(2*np.pi):.2f} orientation {sgn:+d}: W(direct)={Wd:+.10f}  W(formula)={Wf:+.10f}")
# ==============================================================================================
# 4. Motor-inspired bounded force (SM Sec. S9.C.3)
# ==============================================================================================
# Load-dependent detachment k_off(r) = k_off^0 exp(-chi r), constant attachment k_on = k_off^0 exp(A_m):
# attached fraction p(r) = 1/(1 + exp(-A_m - chi r)).  Force F_m p(r) on each bead (support takes the reaction),
# averaged over the stationary Gaussian relative fluctuations (variance 2/rho), measured from the initial state.
MOTOR = dict(Fm=80.0, Am=-0.4, chi=0.04, rho=3.0, smax=10.0)
_GHX, _GHW = np.polynomial.hermite.hermgauss(32)


def motor_force(s, Fm=MOTOR["Fm"], Am=MOTOR["Am"], chi=MOTOR["chi"], rho=MOTOR["rho"]):
    """Mean center force g_m(s) = F_m{E[p(s+eta)] - E[p(eta)]}, eta ~ N(0, 2/rho).  Returns (g, dg/ds)."""
    s = np.asarray(s, float)
    eta = np.sqrt(2.0) * np.sqrt(2.0 / rho) * _GHX
    p = 1.0 / (1.0 + np.exp(-Am - chi * (s[..., None] + eta)))
    pbar = p @ _GHW / np.sqrt(np.pi)
    dpbar = (chi * p * (1 - p)) @ _GHW / np.sqrt(np.pi)
    p0 = (1.0 / (1.0 + np.exp(-Am - chi * eta))) @ _GHW / np.sqrt(np.pi)
    return Fm * (pbar - p0), Fm * dpbar


def solve_force_box(gfun, rho, T, smax, z0, n=120, nq=4):
    """Local minimum of the cyclic reduced work
         J[s] = G^2/(2(T+2)) + 1/2 int sdot^2 - 1/2 int g(s)^2 + rho s_T^2/4,   G = int g(s) dt,  s(0) = 0,
    under |s| <= smax.  Piecewise-linear s on n intervals, Gauss-Legendre quadrature for the force terms."""
    h = T / n
    xg, wg = np.polynomial.legendre.leggauss(nq)
    xg = 0.5 * (xg + 1); wg = 0.5 * wg * h

    def fun(z):
        s = np.r_[0.0, z]; ds = np.diff(s)
        sq = s[:-1, None] + xg[None, :] * ds[:, None]
        g, gp = gfun(sq)
        G = np.sum(wg * g); U = 0.5 * np.sum(wg * g**2); sT = s[-1]
        J = G**2 / (2 * (T + 2)) + 0.5 * np.sum(ds**2) / h - U + rho * sT**2 / 4
        wgt = wg * (G / (T + 2) - g) * gp
        grad = np.zeros_like(s)
        grad[:-1] += np.sum(wgt * (1 - xg), axis=1); grad[1:] += np.sum(wgt * xg, axis=1)
        grad[1:] += ds / h; grad[:-1] -= ds / h
        grad[-1] += rho * sT / 2
        return J, grad[1:]
    r = minimize(fun, np.clip(z0, -smax, smax), jac=True, method="L-BFGS-B", bounds=[(-smax, smax)] * n,
                 options={"maxiter": 50000, "ftol": 1e-16, "gtol": 1e-11})
    return r.fun, r.x


def wall_class(z, smax, tol=1e-6):
    """+1 / -1: one wall (upper / lower), 2: both walls, 0: idle, 9: no wall contact."""
    up = np.any(z >= smax * (1 - tol)); dn = np.any(z <= -smax * (1 - tol))
    if up and dn:
        return 2
    if up or dn:
        return 1 if up else -1
    return 0 if np.max(np.abs(z)) < 1e-4 * smax else 9


def follow_branch(Ts, i0, z_init, cls, gfun, rho, smax, n):
    """Continue the local minimum of wall class `cls` along the grid Ts, from index i0 in both directions."""
    W = np.full(len(Ts), np.nan); Z = [None] * len(Ts)
    z = z_init.copy()
    for i in range(i0, len(Ts)):
        f, z = solve_force_box(gfun, rho, Ts[i], smax, z, n)
        if wall_class(z, smax) != cls:
            break
        W[i], Z[i] = f, z.copy()
    z = Z[i0] if Z[i0] is not None else z_init.copy()
    for i in range(i0 - 1, -1, -1):
        f, z = solve_force_box(gfun, rho, Ts[i], smax, z, n)
        if wall_class(z, smax) != cls:
            break
        W[i], Z[i] = f, z.copy()
    return W, Z


def motor_transitions(par=MOTOR, n=120, Ts=None, verbose=True):
    """Zero, one-wall and two-wall branches of the cyclic motor problem; kinks T1 (idle -> one wall) and
    T2 (one wall -> two walls) with the slope jumps of W*/smax^2."""
    rho, smax = par["rho"], par["smax"]
    gfun = lambda s: motor_force(s, par["Fm"], par["Am"], par["chi"], rho)
    Ts = np.round(np.arange(5.2, 9.61, 0.02), 4) if Ts is None else Ts
    t = np.arange(1, n + 1) / n
    guess1 = smax * np.clip(3 * np.sin(np.pi * t), -1, 1)
    guess2 = smax * np.clip(3 * np.sin(2 * np.pi * t), -1, 1)
    i1 = int(np.argmin(np.abs(Ts - 7.0))); i2 = int(np.argmin(np.abs(Ts - 9.2)))
    Wp, Zp = follow_branch(Ts, i1, guess1, 1, gfun, rho, smax, n)
    Wm, Zm = follow_branch(Ts, i1, -guess1, -1, gfun, rho, smax, n)
    W2, Z2 = follow_branch(Ts, i2, guess2, 2, gfun, rho, smax, n)
    W2b, Z2b = follow_branch(Ts, i2, -guess2, 2, gfun, rho, smax, n)        # other visiting order
    use_b = np.nan_to_num(W2b, nan=np.inf) < np.nan_to_num(W2, nan=np.inf)
    W2 = np.where(use_b, W2b, W2); Z2 = [b if u else a for a, b, u in zip(Z2, Z2b, use_b)]
    one_up = np.nanmin(Wp) <= np.nanmin(Wm)
    W1, Z1, side = (Wp, Zp, +1) if one_up else (Wm, Zm, -1)

    def nearest(T, Z):
        return Z[int(np.argmin([abs(T - x) if z is not None else np.inf for x, z in zip(Ts, Z)]))]

    def solve_at(T, z0, cls):
        f, z = solve_force_box(gfun, rho, T, smax, z0, n)
        return (f if wall_class(z, smax) == cls else np.nan), z

    def solve_near(T, Z, cls):
        return solve_at(T, nearest(T, Z), cls)[0]

    def slope(T, Z, cls, d=1e-3):
        _, z0 = solve_at(T, nearest(T, Z), cls)
        return (solve_at(T + d, z0, cls)[0] - solve_at(T - d, z0, cls)[0]) / (2 * d)

    k = np.where((W1[:-1] > 0) & (W1[1:] <= 0))[0][0]
    T1 = brentq(lambda T: solve_near(T, Z1, side), Ts[k], Ts[k + 1], xtol=1e-7)
    D = W2 - W1
    k = np.where((D[:-1] > 0) & (D[1:] <= 0))[0][0]
    T2 = brentq(lambda T: solve_near(T, Z2, 2) - solve_near(T, Z1, side), Ts[k], Ts[k + 1], xtol=1e-7)
    jump1 = slope(T1, Z1, side) / smax**2
    jump2 = (slope(T2, Z2, 2) - slope(T2, Z1, side)) / smax**2
    aloc = gfun(np.array([0.0]))[1][0]
    out = dict(Ts=Ts, W1=W1, W2=W2, T1=T1, T2=T2, jump1=jump1, jump2=jump2, side=side, aloc=aloc,
               Tc_loc=Tc(aloc, rho), n=n)
    for Tsel, Z in ((6.8, Z1), (9.1, Z2)):
        j = int(np.argmin(np.abs(Ts - Tsel))); out[f"path_{Tsel}"] = np.r_[0.0, Z[j]]; out[f"Tpath_{Tsel}"] = Ts[j]
    if verbose:
        print(f"motor force: local slope alpha_loc = {aloc:.6f} (a_loc = {(rho - 1) / 2 + aloc:.4f}, "
              f"b_loc = {(rho - 1) / 2 - aloc:.4f}),  T_c(alpha_loc) = {out['Tc_loc']:.4f}")
        print(f"kinks: T1 = {T1:.5f} (idle -> one wall at s = {'+' if side > 0 else '-'}s_max), "
              f"T2 = {T2:.5f} (one wall -> two walls);  slope jumps of W*/s_max^2: {jump1:+.5f}, {jump2:+.5f}")
    return out


def _motor_data():
    return _memo("motor", motor_transitions)


def check_motor_robustness():
    """Both kinks for A_m and s_max varied by about +-20% around the values of Fig. S5 (a few minutes)."""
    for Am in (-0.48, -0.40, -0.32):
        for smax in (8.0, 10.0, 11.0):
            par = dict(MOTOR, Am=Am, smax=smax)
            try:
                d = motor_transitions(par, Ts=np.round(np.arange(5.0, 10.01, 0.05), 4), verbose=False)
                print(f"A_m={Am:+.2f}, s_max={smax:4.1f}:  T1={d['T1']:.4f}  T2={d['T2']:.4f}  "
                      f"jumps {d['jump1']:+.4f} {d['jump2']:+.4f}")
            except Exception as e:                                  # pragma: no cover
                print(f"A_m={Am:+.2f}, s_max={smax:4.1f}: {e}")


# ==============================================================================================
# 4b. Stepwise force (SM Sec. S9.C.3, Fig. S6)
# ==============================================================================================
# m groups of active elements engage one after another at |s| = a_k = k d; g^2 rises by the same amount at each
# step, so the plateaus are g_k = g_1 sqrt(k).  Cyclic problem, with no bound on s or on the controls.
# Each regime (step reached on the side visited first, step reached on the other side) is a smooth branch of
# local minima, followed in T by warm starts; W*(T) is their lower envelope and the kinks are branch crossings.
STAIR = dict(rho=3.0, m=3, d=0.5, g1=1.5, w=0.08, n=120)
ST_A = STAIR["d"] * np.arange(1, STAIR["m"] + 1)                    # thresholds a_k
ST_G = STAIR["g1"] * np.sqrt(np.arange(1, STAIR["m"] + 1))          # plateaus g_k
ST_H = np.diff(np.r_[0.0, ST_G])                                    # step heights
ST_TGRID = np.round(np.arange(0.6, 5.2001, 0.02), 6)
ST_REGIMES = [(1, 0), (2, 0), (3, 0), (2, 3), (3, 3)]               # in the order they become optimal
ST_SEEDS = {(1, 0): 1.6, (2, 0): 2.4, (3, 0): 3.3, (2, 3): 4.1, (3, 3): 4.8}
ST_LABELS = {(1, 0): "step 1", (2, 0): "step 2", (3, 0): "step 3", (2, 3): "steps 2, 3", (3, 3): "steps 3, 3"}
ST_COLORS = {(1, 0): "#9cc3e6", (2, 0): "#5b93cc", (3, 0): cB, (2, 3): "#e8907f", (3, 3): cR}
_ST_XG, _ST_WG = np.polynomial.legendre.leggauss(4)


def stair_force(s):
    """Odd stepwise force g(s) and its derivative."""
    s = np.asarray(s, float)
    g = np.zeros_like(s); dg = np.zeros_like(s)
    for a, h in zip(ST_A, ST_H):
        for sgn in (1.0, -1.0):
            th = np.tanh((s - sgn * a) / STAIR["w"])
            g += 0.5 * h * th; dg += 0.5 * h * (1 - th**2) / STAIR["w"]
    return g, dg


def stair_solve(T, z0, n=STAIR["n"]):
    """Local minimum of the cyclic work over piecewise-linear s with s(0)=0 (4-point Gauss quadrature, L-BFGS-B)."""
    h = T / n; xg = 0.5 * (_ST_XG + 1); wg = 0.5 * _ST_WG * h; rho = STAIR["rho"]

    def fun(z):
        s = np.r_[0.0, z]; ds = np.diff(s)
        g, dg = stair_force(s[:-1, None] + xg[None, :] * ds[:, None])
        G = np.sum(wg * g); sT = s[-1]
        J = G**2 / (2 * (T + 2)) + 0.5 * np.sum(ds**2) / h - 0.5 * np.sum(wg * g**2) + rho * sT**2 / 4
        w = wg * (G / (T + 2) - g) * dg
        grad = np.zeros_like(s)
        grad[:-1] += np.sum(w * (1 - xg), axis=1); grad[1:] += np.sum(w * xg, axis=1)
        grad[1:] += ds / h; grad[:-1] -= ds / h; grad[-1] += rho * sT / 2
        return J, grad[1:]
    r = minimize(fun, z0, jac=True, method="L-BFGS-B", options={"maxiter": 50000, "ftol": 1e-16, "gtol": 1e-11})
    return r.fun, r.x


def stair_regime(z):
    """(step reached on the side visited first, step reached on the other side); 0 = side not used."""
    k_up, k_dn = int(np.sum(np.max(z) > ST_A)), int(np.sum(-np.min(z) > ST_A))
    i_up = int(np.argmax(z > ST_A[0])) if k_up else len(z)
    i_dn = int(np.argmax(z < -ST_A[0])) if k_dn else len(z)
    return (k_up, k_dn) if i_up <= i_dn else (k_dn, k_up)


def stair_seed(reg, n=STAIR["n"]):
    """Initial guess: dwell above the requested step(s), first at s > 0, then (if used) at s < 0."""
    t = np.arange(1, n + 1) / n
    k1, k2 = reg
    if k2 == 0:
        return (ST_A[k1 - 1] + 0.2) * np.clip(3 * np.sin(np.pi * t), -1, 1)
    lobe = np.clip(3 * np.sin(2 * np.pi * t), -1, 1)
    return np.where(t < 0.5, (ST_A[k1 - 1] + 0.2) * lobe, (ST_A[k2 - 1] + 0.2) * lobe)


def stair_follow(reg):
    """Branch of local minima with a fixed regime, continued from its seed duration in both directions."""
    T0 = ST_SEEDS[reg]
    f0, z0 = stair_solve(T0, stair_seed(reg))
    if stair_regime(z0) != reg:
        raise RuntimeError(f"seed for {reg} converged to {stair_regime(z0)}")
    out = {T0: (f0, z0)}
    for grid in (ST_TGRID[ST_TGRID > T0], ST_TGRID[ST_TGRID < T0][::-1]):
        z = z0.copy()
        for T in grid:
            f, z = stair_solve(T, z)
            if stair_regime(z) != reg:
                break
            out[float(T)] = (f, z.copy())
    Ts = np.array(sorted(out))
    return dict(reg=reg, T=Ts, W=np.array([out[x][0] for x in Ts]), Z=[out[x][1] for x in Ts])


def stair_value(br, T):
    """Work of branch br at duration T, re-optimized from the nearest stored path."""
    for j in np.argsort(np.abs(br["T"] - T))[:3]:
        f, z = stair_solve(T, br["Z"][j])
        if stair_regime(z) == br["reg"]:
            return f
    return np.interp(T, br["T"], br["W"])


def stair_transitions(verbose=True):
    """Branches of the five regimes and the five kinks of W*(T) (with slope jumps)."""
    branches = []
    for reg in ST_REGIMES:
        branches.append(stair_follow(reg))
        if verbose:
            print(f"   {ST_LABELS[reg]:>10s}: followed on T in [{branches[-1]['T'][0]:.2f}, {branches[-1]['T'][-1]:.2f}]",
                  flush=True)
    idle = dict(reg=(0, 0), T=ST_TGRID, W=np.zeros_like(ST_TGRID))
    kinks, jumps = [], []
    for b1, b2 in zip([idle] + branches[:-1], branches):
        Tc = np.intersect1d(np.round(b1["T"], 6), np.round(b2["T"], 6))
        dW = np.interp(Tc, b2["T"], b2["W"]) - np.interp(Tc, b1["T"], b1["W"])
        k = np.where((dW[:-1] > 0) & (dW[1:] <= 0))[0][0]
        v1 = (lambda T: 0.0) if b1 is idle else (lambda T, b=b1: stair_value(b, T))
        Tk = brentq(lambda T: stair_value(b2, T) - v1(T), Tc[k], Tc[k + 1], xtol=1e-6)
        dT = 2e-3
        jump = ((stair_value(b2, Tk + dT) - stair_value(b2, Tk - dT)) - (v1(Tk + dT) - v1(Tk - dT))) / (2 * dT)
        kinks.append(Tk); jumps.append(jump)
        if verbose:
            print(f"   kink at T = {Tk:.3f}: {ST_LABELS.get(b1['reg'], 'idle')} -> {ST_LABELS[b2['reg']]}, "
                  f"slope jump {jump:+.3f}", flush=True)
    return dict(branches=branches, kinks=kinks, jumps=jumps)


def _stair_data():
    return _memo("stair", stair_transitions)


# ==============================================================================================
# 5. Figures
# ==============================================================================================
def _protocol(alpha, rho, T, L, M, n=2001):
    """Exact optimal mean paths and controls (Letter, Eqs. (8), (16), (17)); checks the boundary conditions."""
    t = np.linspace(0.0, T, n)
    if abs(alpha) < 1e-12:
        y = L * t / (T + 2); yd = np.full_like(t, L / (T + 2))
        s = M * t / (rho * T + 2); sd = np.full_like(t, M / (rho * T + 2))
    else:
        C, S = np.cos(alpha * T), np.sin(alpha * T)
        Mat = np.array([[2 + S / alpha, (1 - C) / alpha],
                        [-4 * S + 2 * rho * (C - 1) / alpha, 4 * C + 2 * rho * S / alpha]])
        A, B = np.linalg.solve(Mat, [L, M])
        y = (A * np.sin(alpha * t) + B * (1 - np.cos(alpha * t))) / alpha
        s = 2 * (A * (np.cos(alpha * t) - 1) + B * np.sin(alpha * t)) / alpha
        yd = A * np.cos(alpha * t) + B * np.sin(alpha * t)
        sd = 2 * (-A * np.sin(alpha * t) + B * np.cos(alpha * t))
    Y, R = y + yd - alpha * s, sd + rho * s
    assert abs(2 * yd[-1] - alpha * s[-1] - (L - y[-1])) < 1e-9 and abs(2 * sd[-1] + rho * s[-1] - M) < 1e-9
    W = L * (L - y[-1]) + 0.25 * M * (M - s[-1])
    return dict(t=t, y=y, s=s, yd=yd, sd=sd, Y=Y, R=R, W=W)


def _with_jumps(t, f, f0, fT):
    return np.r_[t[0], t, t[-1]], np.r_[f0, f, fT]


def fig2_protocols():
    """Letter Fig. 2: optimal protocols for translation without a change of separation."""
    _style()
    rho, T, L, M, a_nr = 3.0, 4.0, 1.0, 0.0, 0.6
    rec, nr = _protocol(0.0, rho, T, L, M), _protocol(a_nr, rho, T, L, M)
    print(f"W_rec = {rec['W']:.6f},  W_nr = {nr['W']:.6f}")
    c_ctrl, c_mean, c_R, c_s, c_l1, c_l2 = "#0b4f8a", "#5fa8e0", "#c0392b", "#f0a030", "#6a3d9a", "#2a9d6f"
    fig, ax = plt.subplots(2, 2, figsize=(3.4, 3.25))
    fig.subplots_adjust(left=0.13, right=0.985, bottom=0.12, top=0.885, wspace=0.42, hspace=0.62)
    (a, b), (c, d) = ax
    for sol, ls in ((rec, "-"), (nr, "--")):
        tt, YY = _with_jumps(sol["t"], sol["Y"], 0.0, L); a.plot(tt, YY, color=c_ctrl, ls=ls)
        a.plot(sol["t"], sol["y"], color=c_mean, ls=ls)
        tt, RR = _with_jumps(sol["t"], sol["R"], 0.0, M); b.plot(tt, RR, color=c_R, ls=ls)
        b.plot(sol["t"], sol["s"], color=c_s, ls=ls)
        tt, L1 = _with_jumps(sol["t"], sol["Y"] - 0.5 * sol["R"], 0.0, L - 0.5 * M); c.plot(tt, L1, color=c_l1, ls=ls)
        tt, L2 = _with_jumps(sol["t"], sol["Y"] + 0.5 * sol["R"], 0.0, L + 0.5 * M)
        c.plot(tt, L2, color=c_l2, ls=ls, **({} if ls == "-" else {"dashes": (4, 2)}))   # reciprocal: on top of L1
    a.set_title("(a) center")
    a.legend(handles=[Line2D([], [], color=c_ctrl, label=r"$Y^*$"), Line2D([], [], color=c_mean, label=r"$y^*$")],
             loc="upper left", handlelength=1.4, borderaxespad=0.2)
    b.set_title("(b) separation")
    b.legend(handles=[Line2D([], [], color=c_R, label=r"$R^*$"), Line2D([], [], color=c_s, label=r"$s^*$")],
             loc="upper left", handlelength=1.4, borderaxespad=0.2)
    c.set_title("(c) individual traps")
    c.text(0.38, 0.92, r"$\tilde\lambda_2^*$", color=c_l2, fontsize=8, ha="center", va="bottom")
    c.text(3.3, -1.38, r"$\tilde\lambda_1^*$", color=c_l1, fontsize=8, ha="center")
    c.text(1.7, -0.2, "$\\tilde\\lambda_{1}^*\\!=\\!\\tilde\\lambda_2^*$\n(reciprocal)", color="0.3", fontsize=6.3,
           ha="center", va="center", multialignment="center", linespacing=1.15)
    t = nr["t"]
    gain_rate = 2 * a_nr * nr["s"] * nr["yd"]; drag_rate = 2 * nr["yd"]**2 + 0.5 * nr["sd"]**2
    cum = lambda f: np.r_[0, np.cumsum(0.5 * np.diff(t) * (f[1:] + f[:-1]))]
    d.plot(t, cum(gain_rate), color="#1f6fb2", label="gain")
    d.plot(t, cum(drag_rate), color="#e07b00", ls="-.", label="drag")
    d.set_title(r"(d) work balance, $\alpha=0.6$", fontsize=7.0)
    d.legend(loc="upper left", handlelength=1.8, borderaxespad=0.2)
    for axx in ax.ravel():
        axx.set_xlabel(r"time $t$", labelpad=1); axx.set_xlim(-0.08, T + 0.08); axx.tick_params(pad=1.5, length=2.5)
    a.set_ylim(-0.08, 1.15); b.set_ylim(-0.12, 3.15); c.set_ylim(-1.65, 1.9); d.set_ylim(-0.03, 0.86)
    fig.legend(handles=[Line2D([], [], color="0.25", ls="-", label=r"reciprocal ($\alpha=0$)"),
                        Line2D([], [], color="0.25", ls="--", label=r"nonreciprocal ($\alpha=0.6$)")],
               loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.0), fontsize=6.8)
    _save(fig, "fig1_protocols")                 # file name used by main_revised.tex (Fig. 2 of the Letter)


def _fig4_data():
    return _memo("fig4", _fig4_compute)


def _fig4_compute():
    al, rho, smax, s0, Rmax = 1.0, 3.0, 1.0, 1.0, 3.0
    print("   translation (L=1): three regularizations on 49 durations ...", flush=True)
    Ta = np.linspace(0.8, 7.2, 49)
    tr = {"hard": [], "sat": [], "R": []}
    zh = zs = zr = None
    for T in Ta:                                                     # translation L = 1, M = 0
        f, zh = solve_hard_s(al, rho, T, 1.0, 0.0, smax, n=90, starts=[zh] if zh is not None else None); tr["hard"].append(f)
        f, zs = solve_saturating(al, rho, T, 1.0, 0.0, s0, n=90, starts=[zs] if zs is not None else None); tr["sat"].append(f)
        f, zr, _ = solve_finite_R(al, rho, T, 1.0, 0.0, Rmax, n=90, starts=[zr] if zr is not None else None); tr["R"].append(f)

    def cyclic(Ts):
        WR, ampR, amps = [], [], []
        zr = zs = None
        for T in Ts:
            f, zr, _ = solve_finite_R(al, rho, T, 0.0, 0.0, Rmax, n=90, starts=[zr] if zr is not None else None)
            WR.append(f); ampR.append(np.max(np.abs(zr)) / Rmax if f < -1e-10 else 0.0)
            f, zs = solve_saturating(al, rho, T, 0.0, 0.0, s0, n=90, starts=[zs] if zs is not None else None)
            amps.append(np.max(np.abs(zs)) / s0 if f < -1e-12 else 0.0)
        return np.array(WR), np.array(ampR), np.array(amps)
    print("   cyclic protocol: onset and two kinks ...", flush=True)
    Tb = np.linspace(3.6, 6.2, 53); WRb, ampRb, ampsb = cyclic(Tb)
    Tc_grid = np.linspace(3.6, 8.6, 41); WRc, _, _ = cyclic(Tc_grid)
    d = dict(Ta=Ta, tr_hard=np.array(tr["hard"]), tr_sat=np.array(tr["sat"]), tr_R=np.array(tr["R"]), Tb=Tb, WRb=WRb,
             ampRb=ampRb, ampsb=ampsb, Tc_grid=Tc_grid, WRc=WRc, tc=Tc(al, rho), t12=T_one_to_two(al, rho, smax))
    return d


def fig4_regularization():
    """Letter Fig. 4: regularized optima for alpha = 1, rho = 3."""
    _style()
    al, rho, smax = 1.0, 3.0, 1.0
    D = _fig4_data()
    tc, t12 = Tc(al, rho), T_one_to_two(al, rho, smax)
    print(f"T_c = {tc:.6f},  T_1->2 (|s|<=1) = {t12:.6f}")
    Tun = np.linspace(0.8, tc - 0.02, 300); Wun = np.array([W_unreg(al, rho, T, 1.0, 0.0) for T in Tun])
    fig, ax = plt.subplots(2, 2, figsize=(3.4, 3.5))
    fig.subplots_adjust(left=0.135, right=0.985, bottom=0.09, top=0.875, wspace=0.42, hspace=0.6)
    (a, b), (c, d) = ax
    # (a) translation
    a.axvspan(tc, 7.3, color="0.92", lw=0)
    a.plot(Tun, Wun, color="k", ls=":")
    a.plot(D["Ta"], D["tr_hard"], color=cB); a.plot(D["Ta"], D["tr_sat"], color=cG)
    a.plot(D["Ta"], D["tr_R"], color=cR, ls="--")
    a.set_xlim(0.8, 7.2); a.set_ylim(-5.2, 1.0)
    a.set_xlabel(r"duration $T$", labelpad=1); a.set_ylabel(r"$W^*$", labelpad=1)
    a.set_title(r"(a) translation, $L=1$")
    a.text(tc + 0.1, -4.6, r"$T_c$", fontsize=7)
    # (b) cyclic onset: exact jump of the hard-bound amplitudes at T_c, continuous onset for saturation
    b.axvline(tc, color="0.6", ls=":", lw=0.8)
    step_x, step_y = [3.6, tc, tc, 6.2], [0, 0, 1, 1]
    b.plot(step_x, step_y, color=cB)
    b.plot(step_x, step_y, color=cR, ls="--")
    m = D["Tb"] > tc
    b.plot(np.r_[3.6, tc, D["Tb"][m]], np.r_[0, 0, D["ampsb"][m]], color=cG)
    b.set_xlim(3.6, 6.2); b.set_ylim(-0.05, 1.12)
    b.set_xlabel(r"duration $T$", labelpad=1); b.set_ylabel("normalized amplitude", labelpad=1)
    b.set_title("(b) cyclic, onset")
    b.text(tc - 0.08, 0.55, r"$T_c$", fontsize=7, ha="right")
    # (c) cyclic work: two kinks
    Tfine = np.linspace(3.6, 8.6, 2001)
    Wh, W1, _ = cyclic_hard_envelope(al, rho, smax, Tfine)
    c.axhline(0, color="k", ls=":", lw=1.0)
    mm = ~np.isnan(W1)
    c.plot(Tfine[mm], W1[mm], color="k", ls="-.", lw=0.9)
    c.plot(Tfine, Wh, color=cB); c.plot(D["Tc_grid"], D["WRc"], color=cR, ls="--")
    c.axvline(tc, color="0.6", ls=":", lw=0.8); c.axvline(t12, color="0.6", ls=":", lw=0.8)
    c.set_xlim(3.6, 8.6); c.set_ylim(-1.55, 0.36)
    c.set_xlabel(r"duration $T$", labelpad=1); c.set_ylabel(r"$W^*$ (cyclic)", labelpad=1)
    c.set_title("(c) cyclic, two kinks")
    c.text(tc + 0.08, 0.13, r"$T_c$", fontsize=7); c.text(t12 + 0.08, 0.13, r"$T_{1\to2}$", fontsize=7)
    c.text(6.72, -0.17, "one wall", fontsize=6, ha="left", va="center")
    # (d) protocols
    for T, ls, lab, fn in ((5.55, "-", r"$T=5.55$: one wall", one_wall_path),
                           (7.35, "--", r"$T=7.35$: two walls", two_wall_path)):
        t, s = fn(al, rho, smax, T)
        d.plot(t / T, s / smax, color=cB, ls=ls, label=lab)
    d.axhline(1, color="0.6", lw=0.6); d.axhline(-1, color="0.6", lw=0.6); d.axhline(0, color="k", ls=":", lw=0.8)
    d.set_xlabel(r"time $t/T$", labelpad=1); d.set_ylabel(r"$s^*/s_{\max}$", labelpad=1)
    d.set_title(r"(d) cyclic, $|s|\leq s_{\max}$")
    d.set_xlim(0, 1); d.set_ylim(-1.15, 2.2); d.set_yticks([-1, 0, 1])
    d.set_xticks([0, 0.5, 1]); d.set_xticklabels(["0", "0.5", "1"])        # keeps the last label inside the figure
    d.legend(loc="upper center", handlelength=1.8, borderaxespad=0.15, fontsize=6.2)
    for axx in ax.ravel():
        axx.tick_params(pad=1.5, length=2.5)
    fig.legend(handles=[Line2D([], [], color=cB, label=r"$|s|\leq s_{\max}$"),
                        Line2D([], [], color=cG, label="saturating force"),
                        Line2D([], [], color=cR, ls="--", label=r"$|R|\leq R_{\max}$")],
               loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.0), fontsize=6.8, columnspacing=1.2)
    _save(fig, "fig3_regularization")            # file name used by main_revised.tex (Fig. 4 of the Letter)


def _triad_data():
    """Three-particle scan T = 3..45 (max(80,3T) time nodes), kinks, optimal paths and competing branches."""
    def compute():
        B = network()
        print("   three-particle network: eigenvalues of I-B:", np.round(np.linalg.eigvals(np.eye(3) - B), 4), flush=True)
        t0 = time.time()
        rows, zs = scan(np.arange(3.0, 45.0 + 1e-9, 0.25), nodes_per_unit=3.0)
        print(f"   scan finished in {time.time() - t0:.0f} s; locating the kinks ...", flush=True)
        kinks, brackets = refine_kinks(rows, zs, nodes_per_unit=3.0)
        d = dict(rows=rows, kinks=kinks, Tn=disk_kinks(), brackets=[b for b in brackets if b is not None])
        for Tsel in (22.0, 29.0):
            j = int(np.argmin(np.abs(rows[:, 0] - Tsel))); d[f"q_T{int(Tsel)}"] = to_q(zs[j])
        print("   following the competing branches up to T = 34 ...", flush=True)
        d["branches"] = triad_branches(rows, zs, Tmax=34.0)
        return d
    return _memo("triad", compute)


def triad_branches(rows, zs, Tmax=34.0, ext=2.0):
    """Competing smooth branches: the optimum of the scan is cut at its kinks, and each piece is continued as a
    local minimum (warm starts) up to `ext` beyond both ends (stopped if the path jumps to another winding)."""
    B = network()
    keep = rows[:, 0] <= Tmax + 1e-9
    rows, zs = rows[keep], zs[:int(keep.sum())]
    Ts = rows[:, 0]
    cuts = np.where(np.diff(rows[:, 2]) < -0.008)[0] + 1            # first index after each kink
    edges = np.r_[0, cuts, len(Ts)]
    out = []
    for a0, a1 in zip(edges[:-1], edges[1:]):
        if np.all(rows[a0:a1, 1] > -1e-9):
            continue                                                # idle segment
        mid = (a0 + a1 - 1) // 2
        seg = {mid: (rows[mid, 1], rows[mid, 3])}
        for step in (+1, -1):
            z = zs[mid]; th_prev = rows[mid, 3]; i = mid
            lo, hi = Ts[a0] - ext, Ts[a1 - 1] + ext
            while True:
                i += step
                if i < 0 or i >= len(Ts) or not (lo - 1e-9 <= Ts[i] <= hi + 1e-9):
                    break
                n = max(80, int(3.0 * Ts[i])); H, Hk = build(Ts[i], n, B)
                W, z = local_min(H, A_BOUND, resample(z, n))
                th = winding(z)
                if abs(th - th_prev) > 0.25 * np.pi:
                    break
                seg[i] = (W, th); th_prev = th
        idx = sorted(seg)
        out.append(np.array([[Ts[j], seg[j][0], seg[j][1]] for j in idx]))
    return out


def _triad_branch_data():
    d = _triad_data()
    m = d["rows"][:, 0] <= 34.0 + 1e-9
    return d["rows"][m], d["branches"]


def disk_curve(T, kappa=1.0, rho=3.0):
    """Exact disk optimum (r = 1): W*(T), dW*/dT = -Theta*^2/T^2 (envelope theorem), Theta*(T)."""
    W = np.empty_like(T); S = np.empty_like(T); Th = np.empty_like(T)
    for j, t in enumerate(T):
        th = np.linspace(kappa * t / 2 - 2 * np.pi, kappa * t / 2 + 2 * np.pi, 40001)
        v = th**2 / t - kappa * th + kappa * np.sin(th) + rho * (1 - np.cos(th))
        k = np.argmin(v); W[j] = v[k]; S[j] = -th[k]**2 / t**2; Th[j] = th[k]
    return W, S, Th


def dimer_slope_curve(alpha, rho, a=1.0, Tmin=2.0, Tmax=10.0):
    """Exact dW*/dT for the cyclic linear dimer under |s| <= a."""
    w = abs(alpha); tc = Tc(alpha, rho); t12 = T_one_to_two(alpha, rho, a)
    Tb, Wb, qb = one_wall_branch_curve(alpha, rho, a, nq=200001)
    imax = np.argmax(Tb); Tm, qm = Tb[:imax + 1], qb[:imax + 1]; o = np.argsort(Tm)
    T = np.linspace(Tmin, Tmax, 4001); sl = np.zeros_like(T)
    m1 = (T > tc) & (T < t12)
    sl[m1] = -w**2 * a**2 / (2 * (1 + np.interp(T[m1], Tm[o], qm[o]))**2)
    sl[T >= t12] = -w**2 * a**2 / 2
    return T, sl, tc, t12


def rhombus_q():
    U = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1], [1, 1]], float)
    return (Qo.T @ (P @ U.T)).T


def _path_panel(ax, q, T, theta, cmap, title):
    # Work and winding are unchanged by inversion. Use the representative
    # with a negative final q1 in both panels of Fig. S4.
    if q[-1, 0] > 0:
        q = -q
    V = rhombus_q()
    ax.fill(V[:, 0], V[:, 1], color="0.95", lw=0); ax.plot(V[:, 0], V[:, 1], color="0.55", lw=0.6)
    seg = np.stack([q[:-1], q[1:]], axis=1)
    lc = LineCollection(seg, cmap=cmap, norm=plt.Normalize(0, 1), lw=1.3, capstyle="round")
    lc.set_array(np.linspace(0, 1, len(seg))); ax.add_collection(lc)
    ax.plot(0, 0, "+", color=cK, ms=6, mew=0.9)
    ax.plot(q[-1, 0], q[-1, 1], "o", color=cmap(1.0), ms=3.5)
    ax.set_aspect("equal"); ax.set_xlim(-0.82, 0.82); ax.set_ylim(-1.32, 1.32)
    ax.set_xlabel(r"$q_1$", labelpad=1); ax.set_ylabel(r"$q_2$", labelpad=1)
    ax.set_title(title)
    return lc


def figS4_counting():
    """SM Fig. S4: counting kinks."""
    _style()
    d = _triad_data()
    rows, kinks = d["rows"], d["kinks"]
    fig = plt.figure(figsize=(7.0, 4.25))
    gs = fig.add_gridspec(2, 6, left=0.075, right=0.975, bottom=0.08, top=0.94, wspace=1.15, hspace=0.42)
    a, b, c = fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6])
    dd, ee = fig.add_subplot(gs[1, 1:3]), fig.add_subplot(gs[1, 3:5])
    # (a) Multiple kinks and the competing smooth branches (fixed winding); kinks = crossings
    rows_b, br = _triad_branch_data()
    Tend = rows_b[-1, 0]
    a.plot(rows_b[:, 0], rows_b[:, 1], color="0.78", lw=4.2, solid_capstyle="butt", label="optimum")
    a.plot([3.0, kinks[0, 0]], [0.0, 0.0], color="k", ls=":", lw=1.0)
    shades = LinearSegmentedColormap.from_list("br", ["#f4a582", "#67001f"])
    for k, b_ in enumerate(br):
        a.plot(b_[:, 0], b_[:, 1], color=shades(k / max(1, len(br) - 1)), lw=1.0,
               label="branches" if k == len(br) // 2 else None)
    for x in kinks[:, 0][kinks[:, 0] < Tend]:
        a.axvline(x, color="0.7", ls=":", lw=0.6)
    a.set_xlim(3, Tend); a.set_ylim(rows_b[-1, 1] - 0.15, 0.25)
    a.set_xlabel(r"duration $T$", labelpad=1); a.set_ylabel(r"$W$", labelpad=1)
    a.set_title("(a) Multiple kinks")
    a.legend(loc="lower left", fontsize=6.3, borderaxespad=0.2)
    # inset: the crossing of two branches at the kink near T = 25.7
    tk = kinks[np.argmin(np.abs(kinks[:, 0] - 25.8)), 0]; w0, w1 = tk - 1.9, tk + 1.9
    ins = a.inset_axes([0.5, 0.56, 0.47, 0.41])
    m = (rows_b[:, 0] >= w0) & (rows_b[:, 0] <= w1)
    ins.plot(rows_b[m, 0], rows_b[m, 1], color="0.78", lw=4.2, solid_capstyle="butt")
    ylo, yhi = np.inf, -np.inf
    for k, b_ in enumerate(br):
        mm = (b_[:, 0] >= w0) & (b_[:, 0] <= w1)
        if mm.sum() > 2 and b_[0, 0] < tk + 0.5 and b_[-1, 0] > tk - 0.5:
            ins.plot(b_[mm, 0], b_[mm, 1], color=shades(k / max(1, len(br) - 1)), lw=1.1)
            ylo, yhi = min(ylo, b_[mm, 1].min()), max(yhi, b_[mm, 1].max())
    ins.axvline(tk, color="0.6", ls=":", lw=0.6)
    ins.set_xlim(w0, w1); ins.set_ylim(ylo - 0.03, yhi + 0.03)
    ins.set_xticks([]); ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_linewidth(0.6); sp.set_color("0.4")
    a.indicate_inset_zoom(ins, edgecolor="0.5", lw=0.5)
    # (b) Winding-duration of the optimal internal path
    b.plot(rows[:, 0], rows[:, 3] / np.pi, color=cR, lw=1.2)
    for k in kinks[:, 0]:
        b.axvline(k, color="0.7", ls=":", lw=0.6)
    b.set_xlim(3, 45); b.set_ylim(-0.2, 6.6); b.set_yticks(range(0, 7))
    b.set_xlabel(r"duration $T$", labelpad=1); b.set_ylabel(r"winding $\Theta/\pi$", labelpad=1)
    b.set_title("(b) Winding-duration")
    # (c) circular range: exact slope, jumps at T_n
    Tn = d["Tn"]
    Td = np.linspace(61.0, 115.0, 1081)
    _, Sd, _ = disk_curve(Td)
    for sg in np.split(np.arange(len(Td)), np.where(np.abs(np.diff(Sd)) > 0.01)[0] + 1):
        c.plot(Td[sg], Sd[sg], color=cB)
    for x in Tn[(Tn > Td[0]) & (Tn < Td[-1])]:
        c.axvline(x, color="0.7", ls=":", lw=0.6)
    c.set_xlabel(r"duration $T$", labelpad=1); c.set_ylabel(r"$\mathrm{d}W^*/\mathrm{d}T$", labelpad=1)
    c.set_title("(c) circular range (exact)")
    # (d), (e) optimal internal paths, colored by time
    cmap = LinearSegmentedColormap.from_list("time", ["#9ecae1", "#08306b"])
    th = {T: rows[int(np.argmin(np.abs(rows[:, 0] - T))), 3] / np.pi for T in (22.0, 29.0)}
    _path_panel(dd, d["q_T22"], 22, th[22.0], cmap, rf"(d) $T=22$, $\Theta\simeq{th[22.0]:.1f}\pi$")
    lc = _path_panel(ee, d["q_T29"], 29, th[29.0], cmap, rf"(e) $T=29$, $\Theta\simeq{th[29.0]:.1f}\pi$")
    pos = ee.get_position()
    cax = fig.add_axes([pos.x1 + 0.02, pos.y0 + 0.1 * pos.height, 0.008, 0.8 * pos.height])
    cb = fig.colorbar(lc, cax=cax); cb.set_label(r"$t/T$", labelpad=2); cb.set_ticks([0, 1]); cb.ax.tick_params(labelsize=6.5)
    for axx in (a, b, c, dd, ee):
        axx.tick_params(pad=1.5, length=2.5)
    _save(fig, "figS_counting")


def _coupling_data():
    return _memo("coupling", _coupling_compute)


def _coupling_compute():
    rho = 3.0
    rows = []
    for (aa, bb) in ((1.8, 0.2), (2.2, -0.2)):
        al = (aa - bb) / 2
        t12 = T_one_to_two(al, rho, 1.0)
        Ts = np.arange(t12 - 0.6, t12 + 0.9, 0.02); Ws = []; R = None
        for T in Ts:                                    # second kink under |R| <= 3 from the numerical slope jump
            f, R, _ = solve_finite_R(al, rho, T, 0.0, 0.0, 3.0, n=100, starts=[R] if R is not None else None)
            Ws.append(f)
        sl = np.diff(Ws) / np.diff(Ts); tR = Ts[int(np.argmin(np.diff(sl))) + 1]
        rows.append((aa, bb, al, T_ext(al, rho), Tc(al, rho), t12, tR))
    return dict(rows=np.array(rows))


def figS1_coupling_signs():
    """SM Fig. S1: both-positive versus opposite-sign directional couplings at rho = 3."""
    _style()
    rho = 3.0
    rows = _coupling_data()["rows"]
    print(" a     b    alpha  T_ext     T_c       T12(|s|<=1)  T12(|R|<=3)")
    for r in rows:
        print(f"{r[0]:4.1f} {r[1]:5.1f} {r[2]:5.2f} {r[3]:8.5f} {r[4]:8.5f} {r[5]:10.5f} {r[6]:10.3f}")
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3))
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.19, top=0.9, wspace=0.28)
    for r, col, lab in zip(rows, (cB, cR), (r"$a,b>0$: $(1.8,\,0.2)$", r"$ab<0$: $(2.2,\,-0.2)$")):
        al, tex, tc, t12 = r[2], r[3], r[4], r[5]
        T = np.linspace(0.3, tc - 0.06, 400)
        ax[0].plot(T, [W_unreg(al, rho, x, 1.0, 0.0) for x in T], color=col, label=lab)
        ax[0].plot(tex, 0, "o", ms=3.5, color=col); ax[0].axvline(tc, color=col, ls=":", lw=0.9)
        Tg = np.linspace(2.5, 10.5, 1601)
        W, _, _ = cyclic_hard_envelope(al, rho, 1.0, Tg)
        ax[1].plot(Tg, W, color=col)
        ax[1].axvline(tc, color=col, ls=":", lw=0.9); ax[1].axvline(t12, color=col, ls="--", lw=0.8)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_ylim(-3, 1.2); ax[0].set_xlabel(r"duration $T$"); ax[0].set_ylabel(r"$W^*$ (translation, $L=1$)")
    ax[0].set_title(r"(a) extraction window $T_{\rm ext}<T<T_c$", fontsize=8.5)
    ax[0].legend(loc="lower left")
    ax[1].set_xlabel(r"duration $T$"); ax[1].set_ylabel(r"$W^*$ (cyclic, $|s|\leq1$)")
    ax[1].set_title(r"(b) kinks at $T_c$ (dotted) and $T_{1\to2}$ (dashed)", fontsize=8.5)
    _save(fig, "figS_coupling_signs")


def figS5_motor():
    """SM Fig. S5: protocol transitions for a motor-inspired bounded force under |s| <= s_max."""
    _style()
    d = _motor_data()
    par = MOTOR; smax, chi = par["smax"], par["chi"]
    print(f"T1 = {float(d['T1']):.5f}, T2 = {float(d['T2']):.5f}, slope jumps {float(d['jump1']):+.5f}, "
          f"{float(d['jump2']):+.5f}; alpha_loc = {float(d['aloc']):.6f}, T_c(alpha_loc) = {float(d['Tc_loc']):.4f}")
    fig, ax = plt.subplots(1, 4, figsize=(7.0, 1.95))
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.21, top=0.86, wspace=0.5)
    a, b, c, e = ax
    # (a) force
    x = np.linspace(-4, 4, 801); g, _ = motor_force(x / chi)
    a.axvspan(-chi * smax, chi * smax, color="#f3e3c3", lw=0)
    a.plot(x, g / par["Fm"], color="#2a9d6f", label="motor force")
    a.plot(x, float(d["aloc"]) * (x / chi) / par["Fm"], color="k", ls="--", lw=0.8, label="tangent at 0")
    a.axhline(0, color="0.7", lw=0.5); a.axvline(0, color="0.7", lw=0.5)
    a.text(0.75, -0.47, "accessible range", fontsize=6.0, ha="center", va="center", color="0.35")
    a.set_xlim(-4, 4); a.set_ylim(-0.55, 0.75)
    a.set_xlabel(r"$\chi s$", labelpad=1); a.set_ylabel(r"$g_{\rm m}/F_{\rm m}$", labelpad=1)
    a.set_title("(a) mean motor force")
    a.legend(loc="upper left", fontsize=6.0, borderaxespad=0.15, handlelength=1.4)
    # (b) branches and optimum
    Ts, W1, W2 = d["Ts"], d["W1"] / smax**2, d["W2"] / smax**2
    T1, T2 = float(d["T1"]), float(d["T2"])
    ok2 = np.isfinite(W2); WT2 = np.interp(T2, Ts[ok2], W2[ok2])
    m0, m1, m2 = Ts < T1, (Ts > T1) & (Ts < T2), Ts > T2
    b.plot(np.r_[Ts[m0], T1], np.zeros(m0.sum() + 1), color="k", ls=":", lw=1.0, label="idle")
    b.plot(np.r_[T1, Ts[m1], T2], np.r_[0.0, W1[m1], WT2], color=cB, label="one wall")
    b.plot(np.r_[T2, Ts[m2]], np.r_[WT2, W2[m2]], color=cR, label="two walls")
    for xk, lab in ((T1, r"$T_1$"), (T2, r"$T_2$")):
        b.axvline(xk, color="0.6", ls="--", lw=0.6); b.text(xk + 0.06, 0.035, lab, fontsize=7)
    b.set_xlim(5.2, 9.6); b.set_ylim(-0.58, 0.09)
    b.set_xlabel(r"duration $T$", labelpad=1); b.set_ylabel(r"$W/s_{\max}^2$", labelpad=1)
    b.set_title("(b) cyclic work")
    b.legend(loc="lower left", fontsize=6.0, borderaxespad=0.15)
    # (c) slope of the optimum
    Wsm = np.where(Ts < T1, 0.0, np.where(Ts < T2, W1, W2))
    sl = np.gradient(Wsm, Ts)
    for m in (Ts < T1 - 0.03, (Ts > T1 + 0.03) & (Ts < T2 - 0.03), Ts > T2 + 0.03):
        c.plot(Ts[m], sl[m], color=cK)
    c.axvline(T1, color="0.6", ls="--", lw=0.6); c.axvline(T2, color="0.6", ls="--", lw=0.6)
    c.set_xlim(5.2, 9.6); c.set_ylim(-0.33, 0.03)
    c.set_xlabel(r"duration $T$", labelpad=1); c.set_ylabel(r"$s_{\max}^{-2}\,\mathrm{d}W^*/\mathrm{d}T$", labelpad=1)
    c.set_title("(c) slope jumps")
    # (d) optimal paths
    n = int(d["n"]); tt = np.linspace(0, 1, n + 1)
    e.axhline(1, color="0.6", lw=0.6); e.axhline(-1, color="0.6", lw=0.6)
    e.plot(tt, 0 * tt, color="k", ls=":", lw=1.0, label=r"$T=5.6$")
    e.plot(tt, d["path_6.8"] / smax, color=cB, label=rf"$T={float(d['Tpath_6.8']):.1f}$")
    e.plot(tt, d["path_9.1"] / smax, color=cR, label=rf"$T={float(d['Tpath_9.1']):.1f}$")
    e.set_xlim(0, 1); e.set_ylim(-1.15, 1.15); e.set_yticks([-1, 0, 1])
    e.set_xticks([0, 0.5, 1]); e.set_xticklabels(["0", "0.5", "1"])
    e.set_xlabel(r"time $t/T$", labelpad=1); e.set_ylabel(r"$s^*/s_{\max}$", labelpad=1)
    e.set_title("(d) optimal protocols")
    e.legend(loc="lower right", fontsize=6.0, borderaxespad=0.15, handlelength=1.3)
    for axx in ax:
        axx.tick_params(pad=1.5, length=2.5)
    _save(fig, "figS_motor")


def figS6_staircase():
    """SM Fig. S6: five kinks for a force that rises in three steps of diminishing size."""
    _style()
    d = _stair_data()
    branches, kinks = d["branches"], d["kinks"]
    fig, ax = plt.subplots(1, 4, figsize=(7.0, 1.95))
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.21, top=0.86, wspace=0.5)
    a, b, c, e = ax
    # (a) force
    s = np.linspace(-2.2, 2.2, 2001)
    a.axhline(0, color="0.7", lw=0.5); a.axvline(0, color="0.7", lw=0.5)
    a.plot(s, stair_force(s)[0], color="#2a9d6f", label="stepwise force")
    a.plot(s, np.sign(s) * STAIR["g1"] * np.sqrt(np.abs(s) / STAIR["d"]), color="k", ls="--", lw=0.8,
           label=r"$g_1\sqrt{|s|/d}$")
    a.set_xlim(-2.2, 2.2); a.set_ylim(-3.3, 3.9)
    a.set_xlabel(r"extension $s$", labelpad=1); a.set_ylabel(r"$g$", labelpad=1)
    a.set_title("(a) active force"); a.legend(loc="upper left", fontsize=6.0, borderaxespad=0.15, handlelength=1.4)
    # (b) optimal work, colored by regime, and (c) its slope
    bounds = [ST_TGRID[0]] + list(kinks) + [ST_TGRID[-1]]
    m0 = ST_TGRID <= kinks[0]
    b.plot(np.r_[ST_TGRID[m0], kinks[0]], np.zeros(m0.sum() + 1), color="k", ls=":", lw=1.0, label="idle")
    c.plot(np.r_[ST_TGRID[m0], kinks[0]], np.zeros(m0.sum() + 1), color="k", ls=":", lw=1.0)
    for i, br in enumerate(branches):
        lo, hi = bounds[i + 1], bounds[i + 2]
        m = (br["T"] > lo) & (br["T"] < hi)
        TT = np.r_[lo, br["T"][m], hi]
        b.plot(TT, np.interp(TT, br["T"], br["W"]), color=ST_COLORS[br["reg"]], label=ST_LABELS[br["reg"]])
        c.plot(TT, np.interp(TT, br["T"], np.gradient(br["W"], br["T"])), color=ST_COLORS[br["reg"]])
    for Tk in kinks:
        b.axvline(Tk, color="0.6", ls=":", lw=0.6, zorder=0); c.axvline(Tk, color="0.6", ls=":", lw=0.6, zorder=0)
    Wmin = np.interp(ST_TGRID[-1], branches[-1]["T"], branches[-1]["W"])
    b.set_xlim(ST_TGRID[0], ST_TGRID[-1]); b.set_ylim(Wmin - 0.3, 0.4); b.set_xticks([1, 2, 3, 4, 5])
    b.set_xlabel(r"duration $T$", labelpad=1); b.set_ylabel(r"$W^*$", labelpad=1)
    b.set_title("(b) cyclic work")
    b.legend(loc="lower left", fontsize=6.0, borderaxespad=0.15, labelspacing=0.25, handlelength=1.4)
    c.set_xlim(ST_TGRID[0], ST_TGRID[-1]); c.set_xticks([1, 2, 3, 4, 5])
    c.set_xlabel(r"duration $T$", labelpad=1); c.set_ylabel(r"$\mathrm{d}W^*/\mathrm{d}T$", labelpad=1)
    c.set_title("(c) slope jumps")
    # (d) one optimal protocol per regime
    for x in ST_A:
        e.axhline(x, color="0.85", lw=0.5, zorder=0); e.axhline(-x, color="0.85", lw=0.5, zorder=0)
    for br in branches:
        j = int(np.argmin(np.abs(br["T"] - ST_SEEDS[br["reg"]])))
        z = np.r_[0.0, br["Z"][j]]
        e.plot(np.linspace(0, 1, len(z)), z, color=ST_COLORS[br["reg"]], lw=1.2)
    e.set_xlim(0, 1); e.set_ylim(-2.0, 2.0); e.set_xticks([0, 0.5, 1]); e.set_xticklabels(["0", "0.5", "1"])
    e.set_xlabel(r"time $t/T$", labelpad=1); e.set_ylabel(r"$s^*$", labelpad=1)
    e.set_title("(d) optimal protocols")
    for axx in ax:
        axx.tick_params(pad=1.5, length=2.5)
    _save(fig, "figS_staircase")


# ==============================================================================================
# 6. Numerical checks quoted in the SM
# ==============================================================================================
def check_dimer(cases=((3.0, 0.8), (3.0, 1.0), (3.0, 1.2), (1.5, 1.0), (1.0, 0.3), (1.0, 0.2))):
    """SM Sec. S9.C.1: direct minimization (120 nodes) vs. the exact lower envelope, |s|<=1; then |R|<=3."""
    rng = np.random.default_rng(1)

    def cyclic_hard_numeric(alpha, rho, T, n=120, starts=None):
        Kk, Mm, cvec = _lin_mats(T, n); e = np.zeros(n); e[-1] = 1
        H = Kk - alpha**2 * Mm + alpha**2 * np.outer(cvec, cvec) / (T + 2) + 0.5 * rho * np.outer(e, e)
        f, z = _box_qp(H, np.zeros(n), 0.0, 1.0, n, starts, rng)
        eps = 1e-6 * T

        def J_at(TT):
            K2, M2, c2 = _lin_mats(TT, n)
            H2 = K2 - alpha**2 * M2 + alpha**2 * np.outer(c2, c2) / (TT + 2) + 0.5 * rho * np.outer(e, e)
            return 0.5 * z @ H2 @ z
        return f, (J_at(T + eps) - J_at(T - eps)) / (2 * eps), z
    for rho, w in cases:
        tc = Tc(w, rho); cc = cyclic_constants(w, rho); t12 = T_one_to_two(w, rho, 1.0)
        Ts = np.linspace(0.6 * tc, 4.0 * tc, 140)
        We, _, _ = cyclic_hard_envelope(w, rho, 1.0, Ts)
        prev = None; Wn = []; Sn = []
        for T in Ts:
            f, s, z = cyclic_hard_numeric(w, rho, T, starts=[prev, -prev] if prev is not None else None)
            prev = z; Wn.append(f); Sn.append(s)
        jumps = np.diff(Sn)
        print(f"rho={rho}, |alpha|={w}: T_c={tc:.5f}, exact T_1->2={t12:.5f}, E-(1-h)={cc['E'] - (1 - cc['h']):+.4f}, "
              f"max|W_num - W_exact| = {np.max(np.abs(np.array(Wn) - We)):.2e}")
        for k in np.where(jumps < -0.003)[0]:
            print(f"   slope jump {jumps[k]:+.4f} between T={Ts[k]:.3f} and {Ts[k + 1]:.3f}")
    print("Trap-separation bound |R|<=3 (piecewise-constant R, 80 intervals):")
    for w in (1.0, 0.8):
        Ts = np.arange(3.0, 22.0 + 1e-9, 0.1); W = []; R = None
        for T in Ts:
            f, R, _ = solve_finite_R(w, 3.0, T, 0.0, 0.0, 3.0, n=80, starts=[R, -R] if R is not None else None, rng=rng)
            W.append(f)
        sl = np.diff(W) / np.diff(Ts); big = np.where(np.diff(sl) < -0.05)[0]
        print(f"   |alpha|={w}: slope jumps larger than 0.05 near T =", np.round(Ts[big + 1], 2))


def triad_refine(npu=9.0):
    """SM Sec. S9.C.2: relocate every kink of the three-particle scan with npu*T time nodes (~30 min)."""
    d = _triad_data()
    print(f"kinks relocated with {npu:g}T time nodes (the onset T_c = {2 * (np.pi - np.arctan(KAPPA / RHO)) / KAPPA:.4f} is exact)")
    for (T1, T2, zl, zr) in d["brackets"]:
        Tk, jump, thl, thr, n = refine_fine(T1, T2, zl, zr, npu)
        print(f"kink at T={Tk:.3f}: slope jump {jump:+.4f}, winding {thl:.2f}pi -> {thr:.2f}pi   (n={n})", flush=True)


# ==============================================================================================
# 7. Figure selection
# ==============================================================================================
def main():
    steps = {"2": fig2_protocols, "4": fig4_regularization,
             "S1": figS1_coupling_signs, "S4": figS4_counting,
             "S5": figS5_motor, "S6": figS6_staircase}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=list(steps), nargs="+",
                        help="figure labels, e.g. --only 2 4 S1")
    args = parser.parse_args()
    for label in (args.only or steps):
        print("Computing Fig.", label, flush=True)
        start = time.monotonic()
        steps[label]()
        print(f"Done in {time.monotonic() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
