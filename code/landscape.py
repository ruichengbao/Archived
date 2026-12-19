"""Work landscape (Fig. 3), pole residues (Fig. S2) and the saturating-force solver."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("revised_figures")
FIG_DIR = ROOT
DATA_DIR = ROOT / "data"
FIG_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 10.0,
    "axes.labelsize": 10.5,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.0,
    "lines.linewidth": 2.7,
    "axes.linewidth": 1.15,
    "xtick.major.width": 1.15,
    "ytick.major.width": 1.15,
    "xtick.major.size": 4.0,
    "ytick.major.size": 4.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# -----------------------------------------------------------------------------

@dataclass
class OptimalSolution:
    t: np.ndarray
    y: np.ndarray
    s: np.ndarray
    Y: np.ndarray
    R: np.ndarray
    yd: np.ndarray
    sd: np.ndarray
    work: float
    coeffs: Tuple[float, float]
    det: float
    stable: bool


def delta_function(alpha: float, rho: float, T: float) -> float:
    """Conjugate-point function Delta_alpha(T,rho)."""
    if abs(alpha) < 1e-12:
        return math.inf
    return (2.0 * alpha * alpha * math.cos(alpha * T)
            + alpha * (rho + 1.0) * math.sin(alpha * T)
            + rho * (1.0 - math.cos(alpha * T)))


def det_boundary_matrix(alpha: float, rho: float, T: float) -> float:
    if abs(alpha) < 1e-10:
        return 4.0 * (2.0 + (rho + 1.0) * T + 0.5 * rho * T * T)
    return 4.0 * delta_function(alpha, rho, T) / (alpha * alpha)


def critical_time(alpha: float, rho: float, tmax: float = 200.0) -> float:
    """First conjugate time.

    The determinant depends on time only through theta=|alpha|T and is a shifted
    sinusoid.  Searching one phase period is both faster and more reliable than
    searching a long time interval for small alpha.
    """
    if abs(alpha) < 1e-12:
        return np.inf
    a = abs(alpha)
    def Dtheta(theta: float) -> float:
        return (2.0 * a * a * math.cos(theta)
                + a * (rho + 1.0) * math.sin(theta)
                + rho * (1.0 - math.cos(theta)))
    thetas = np.linspace(1e-10, 2.0 * math.pi - 1e-10, 4000)
    prev = Dtheta(float(thetas[0]))
    last = float(thetas[0])
    for th in thetas[1:]:
        val = Dtheta(float(th))
        if prev * val < 0.0:
            theta_root = brentq(Dtheta, last, float(th))
            return float(theta_root / a)
        prev = val
        last = float(th)
    return np.inf

def solve_coefficients(alpha: float, rho: float, T: float, L: float, M: float) -> Tuple[float, float, float]:
    """Solve the 2x2 boundary system for A,B in the nonreciprocal solution."""
    if abs(alpha) < 1e-10:
        return L / (T + 2.0), 0.0, det_boundary_matrix(alpha, rho, T)
    C = math.cos(alpha * T)
    S = math.sin(alpha * T)
    mat = np.array([
        [2.0 + S / alpha, (1.0 - C) / alpha],
        [-4.0 * S + (2.0 * rho / alpha) * (C - 1.0),
         4.0 * C + (2.0 * rho / alpha) * S],
    ], dtype=float)
    rhs = np.array([L, M], dtype=float)
    A, B = np.linalg.solve(mat, rhs)
    return float(A), float(B), float(np.linalg.det(mat))


def optimal_solution(alpha: float, rho: float, T: float, L: float, M: float, n: int = 1001) -> OptimalSolution:
    """Analytic unconstrained trap-work optimum for the linear dimer."""
    t = np.linspace(0.0, T, n)
    if abs(alpha) < 1e-10:
        y = L * t / (T + 2.0)
        yd = np.full_like(t, L / (T + 2.0))
        s = M * t / (rho * T + 2.0)
        sd = np.full_like(t, M / (rho * T + 2.0))
        Y = yd + y
        R = sd + rho * s
        work = reciprocal_work(rho, T, L, M)
        return OptimalSolution(t, y, s, Y, R, yd, sd, float(work), (float(yd[0]), 0.0), det_boundary_matrix(alpha, rho, T), True)

    A, B, det = solve_coefficients(alpha, rho, T, L, M)
    C = np.cos(alpha * t)
    S = np.sin(alpha * t)
    y = (A * S + B * (1.0 - C)) / alpha
    s = 2.0 * (A * (C - 1.0) + B * S) / alpha
    yd = A * C + B * S
    sd = 2.0 * (-A * S + B * C)
    Y = yd + y - alpha * s
    R = sd + rho * s
    work = L * (L - y[-1]) + 0.25 * M * (M - s[-1])
    return OptimalSolution(t, y, s, Y, R, yd, sd, float(work), (float(A), float(B)), det, True)


def reciprocal_work(rho: float, T: float, L: float, M: float) -> float:
    return 2.0 * L * L / (T + 2.0) + M * M * (2.0 + (rho - 1.0) * T) / (4.0 * (rho * T + 2.0))


def free_particle_work(T: float, L: float, M: float) -> float:
    return (2.0 * L * L + 0.5 * M * M) / (T + 2.0)


def reciprocal_free_energy(rho: float, M: float) -> float:
    return M * M * (rho - 1.0) / (4.0 * rho)

def savefig(name: str) -> None:
    fig = plt.gcf()
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=260, bbox_inches="tight")
    plt.close(fig)

def saturating_force_optimum(alpha: float, rho: float, T: float, L: float, M: float,
                             s0: float = 1.0, N: int = 64,
                             x0: Optional[np.ndarray] = None
                             ) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Direct transcription for g(s)=alpha*s0*tanh(s/s0).

    The center coordinate is eliminated analytically.  For a prescribed
    relative path s(t), G=int g(s)dt and c=(2L-G)/(T+2), so
    ydot=(g+c)/2.  This leaves a bounded one-field functional and provides a
    compact reproducible calculation for the smooth-saturation curves.
    """
    dt = T / N
    weights = np.full(N + 1, dt)
    weights[[0, -1]] *= 0.5

    def value_gradient(z: np.ndarray) -> Tuple[float, np.ndarray]:
        s = np.r_[0.0, z]
        scaled = s / s0
        tanh_scaled = np.tanh(scaled)
        g = alpha * s0 * tanh_scaled
        gp = alpha * (1.0 - tanh_scaled * tanh_scaled)
        G = float(weights @ g)
        ds = np.diff(s)
        value = (0.5 * float(ds @ ds) / dt
                 - 0.5 * float(weights @ (g * g))
                 + (2.0 * L - G) ** 2 / (2.0 * (T + 2.0))
                 + 0.25 * (M - s[-1]) ** 2
                 + 0.25 * (rho - 1.0) * s[-1] ** 2)
        gradient = np.zeros(N + 1)
        gradient[:-1] -= ds / dt
        gradient[1:] += ds / dt
        gradient += -weights * g * gp
        gradient += -(2.0 * L - G) * weights * gp / (T + 2.0)
        gradient[-1] += 0.5 * (rho * s[-1] - M)
        return float(value), gradient[1:]

    tau = np.arange(1, N + 1, dtype=float) / N
    starts = [np.zeros(N)]
    if x0 is not None and np.size(x0) == N:
        starts.append(np.asarray(x0, dtype=float))
    for amplitude in (0.12, 0.35, 0.8, 1.5):
        seed = amplitude * s0 * np.sin(np.pi * tau)
        starts.extend((seed, -seed))
    starts.extend((s0 * np.sin(2.0 * np.pi * tau),
                   -s0 * np.sin(2.0 * np.pi * tau)))
    # A saturating force alone regularizes this problem; no extension bound.
    bounds = None
    best = None
    for start in starts:
        result = minimize(lambda z: value_gradient(z)[0], start,
                          jac=lambda z: value_gradient(z)[1],
                          method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": 1800, "ftol": 1e-13,
                                   "gtol": 1e-9, "maxls": 80})
        if best is None or result.fun < best.fun:
            best = result
    s = np.r_[0.0, best.x]
    t = np.linspace(0.0, T, N + 1)
    g = alpha * s0 * np.tanh(s / s0)
    G = float(np.trapezoid(g, t))
    c = (2.0 * L - G) / (T + 2.0)
    ydot = 0.5 * (g + c)
    y = np.zeros_like(t)
    y[1:] = np.cumsum(0.5 * (ydot[1:] + ydot[:-1]) * np.diff(t))
    return float(best.fun), t, y, s

def make_work_landscape() -> None:
    rho, L, M = 3.0, 1.0, 0.0
    alphas = np.linspace(0.0, 1.05, 170)
    Ts = np.linspace(0.35, 10.0, 180)
    W = np.full((len(Ts), len(alphas)), np.nan)
    stable = np.zeros_like(W, dtype=bool)
    tc_list = []
    for j, a in enumerate(alphas):
        tc = critical_time(a, rho, tmax=200.0)
        tc_list.append(tc)
        for i, T in enumerate(Ts):
            if T < tc - 1e-5:
                sol = optimal_solution(a, rho, T, L, M, n=401)
                W[i, j] = sol.work
                stable[i, j] = True
    rows = []
    for j, a in enumerate(alphas):
        for i, T in enumerate(Ts):
            rows.append({"alpha": a, "T": T, "W_star": W[i, j], "stable": bool(stable[i, j]), "T_c": tc_list[j]})
    pd.DataFrame(rows).to_csv(DATA_DIR / "work_landscape.csv", index=False)

    fig, ax = plt.subplots(figsize=(3.42, 2.95), constrained_layout=True)
    cmap = plt.cm.coolwarm.copy(); cmap.set_bad("0.82")
    im = ax.pcolormesh(alphas, Ts, W, shading="auto", cmap=cmap, vmin=-1.0, vmax=0.8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.055, pad=0.02); cbar.set_label(r"$W^*$")
    ax.contour(alphas, Ts, W, levels=[0.0], colors="k", linewidths=1.5)
    tc_arr = np.array(tc_list); mask = np.isfinite(tc_arr) & (tc_arr <= Ts[-1])
    ax.plot(alphas[mask], tc_arr[mask], "k--", lw=1.9, label=r"$T_c$")
    ax.text(0.82, 8.55, "ill-posed\n" + r"$\inf W=-\infty$", ha="center", fontsize=9)
    ax.text(0.50, 4.85, "negative-work\ntransport", ha="center", fontsize=9)
    ax.set_xlabel(r"nonreciprocity $\alpha$")
    ax.set_ylabel(r"duration $T$")
    ax.set_title(r"Trap-work landscape")
    ax.legend(frameon=False, loc="upper left")
    savefig("fig4_work_landscape")

def make_conjugate_scaling_figure() -> None:
    """SM figure: exact simple-pole scaling of A and B near the first conjugate time."""
    alpha, rho, L, M = 1.0, 3.0, 1.0, 0.0
    Tc = critical_time(alpha, rho)
    Cc, Sc = math.cos(alpha * Tc), math.sin(alpha * Tc)
    Qc = 1.0 - Cc
    delta_prime = alpha * (
        -2.0 * alpha * alpha * Sc
        + alpha * (rho + 1.0) * Cc
        + rho * Sc
    )
    na = 0.25 * alpha * ((4.0 * alpha * Cc + 2.0 * rho * Sc) * L - Qc * M)
    nb = 0.25 * alpha * ((4.0 * alpha * Sc + 2.0 * rho * Qc) * L + (2.0 * alpha + Sc) * M)
    residue_a = -na / delta_prime
    residue_b = -nb / delta_prime

    eps = Tc * np.geomspace(0.2, 1.e-5, 320)
    times = Tc - eps
    exact_a = np.empty_like(times)
    exact_b = np.empty_like(times)
    for idx, duration in enumerate(times):
        exact_a[idx], exact_b[idx], _ = solve_coefficients(alpha, rho, float(duration), L, M)

    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.95), constrained_layout=True)
    for letter, ax in zip("ab", axes):
        ax.set_xlim(.80, 1.)
        ax.set_xlabel(r"duration $T/T_c$")
        ax.text(.026, .965, f"({letter})", ha="left", va="top",
                weight="bold", transform=ax.transAxes)
    for label, vals, residue, color in zip(
        "AB", (exact_a, exact_b), (residue_a, residue_b), ("#0072B2", "#D62728")
    ):
        axes[0].semilogy(times / Tc, abs(vals), color=color, lw=1.7,
                         label=rf"exact $|{label}|$")
        axes[0].semilogy(times / Tc, abs(residue) / eps, color=color, lw=1.5,
                         ls="--", label=rf"$|\mathcal{{{label}}}_c|/(T_c-T)$")
        axes[1].plot(times / Tc, eps * abs(vals), color=color, lw=1.7,
                     label=rf"$(T_c-T)|{label}|$")
        axes[1].axhline(abs(residue), color=color, ls="--", lw=1.5,
                        label=rf"$|\mathcal{{{label}}}_c|={abs(residue):.6f}$")
    axes[0].set_ylabel(r"shooting coefficients $|A|,|B|$")
    axes[0].legend(frameon=False, ncol=2, loc="upper left",
                   bbox_to_anchor=(.075,1), fontsize=7.3)
    axes[1].set_ylabel("rescaled amplitudes")
    axes[1].set_ylim(.32,.80)
    axes[1].legend(frameon=False, loc="upper right", fontsize=7.3)

    pd.DataFrame({
        "T": times,
        "one_minus_T_over_Tc": eps / Tc,
        "A": exact_a,
        "B": exact_b,
        "scaled_abs_A": eps * np.abs(exact_a),
        "scaled_abs_B": eps * np.abs(exact_b),
        "Tc": Tc,
        "residue_A": residue_a,
        "residue_B": residue_b,
    }).to_csv(DATA_DIR / "conjugate_scaling.csv", index=False)
    savefig("figS_AB_conjugate_scaling")

if __name__ == "__main__":
    make_work_landscape()
    make_conjugate_scaling_figure()
