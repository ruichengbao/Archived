"""Exact propagation and multistart minimization for a bounded trap separation (Fig. S3)."""
from __future__ import annotations
from collections.abc import Iterable
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import brentq, minimize

def critical_time(alpha: float, rho: float) -> float:
    """First positive conjugate time of the unregularized linear problem."""
    magnitude = abs(alpha)
    if magnitude < 1.0e-14:
        return math.inf

    def phase_determinant(theta: float) -> float:
        return (
            2.0 * magnitude * magnitude * math.cos(theta)
            + magnitude * (rho + 1.0) * math.sin(theta)
            + rho * (1.0 - math.cos(theta))
        )

    phase = np.linspace(1.0e-10, 2.0 * math.pi - 1.0e-10, 20001)
    values = np.array([phase_determinant(float(x)) for x in phase])
    indices = np.flatnonzero(values[:-1] * values[1:] < 0.0)
    if indices.size == 0:
        raise RuntimeError("No conjugate root found in the first phase period")
    index = int(indices[0])
    theta = brentq(
        phase_determinant,
        float(phase[index]),
        float(phase[index + 1]),
        xtol=1.0e-14,
    )
    return float(theta / magnitude)


def analytic_coefficients(
    alpha: float, rho: float, duration: float, target_center: float, target_extension: float
) -> tuple[float, float]:
    """Coefficients A,B of the stable stationary branch (away from Tc)."""
    phase = alpha * duration
    cosine, sine = math.cos(phase), math.sin(phase)
    matrix = np.array(
        [
            [2.0 + sine / alpha, (1.0 - cosine) / alpha],
            [
                -4.0 * sine + 2.0 * rho * (cosine - 1.0) / alpha,
                4.0 * cosine + 2.0 * rho * sine / alpha,
            ],
        ],
        dtype=float,
    )
    return tuple(
        float(value)
        for value in np.linalg.solve(
            matrix, np.array([target_center, target_extension], dtype=float)
        )
    )


def analytic_protocol(
    alpha: float,
    rho: float,
    duration: float,
    target_center: float,
    target_extension: float,
    samples: int = 4001,
) -> dict[str, np.ndarray | float]:
    """Unconstrained stationary protocol and its boundary-form work."""
    coefficient_a, coefficient_b = analytic_coefficients(
        alpha, rho, duration, target_center, target_extension
    )
    time = np.linspace(0.0, duration, samples)
    cosine = np.cos(alpha * time)
    sine = np.sin(alpha * time)
    y = (
        coefficient_a * sine + coefficient_b * (1.0 - cosine)
    ) / alpha
    s = 2.0 * (
        coefficient_a * (cosine - 1.0) + coefficient_b * sine
    ) / alpha
    ydot = coefficient_a * cosine + coefficient_b * sine
    sdot = 2.0 * (-coefficient_a * sine + coefficient_b * cosine)
    control = sdot + rho * s
    work = target_center * (target_center - y[-1])
    work += 0.25 * target_extension * (target_extension - s[-1])
    return {
        "time": time,
        "y": y,
        "s": s,
        "R": control,
        "work": float(work),
    }

@dataclass
class QuadraticControlProblem:
    """Exact interval propagation of a piecewise-constant R control."""

    alpha: float
    rho: float
    duration: float
    target_center: float
    target_extension: float
    intervals: int

    def __post_init__(self) -> None:
        n = self.intervals
        step = self.duration / n
        decay = math.exp(-self.rho * step)
        response = (1.0 - decay) / self.rho

        # s at the beginning of each interval: s_start = P R.
        propagator = np.zeros((n, n), dtype=float)
        for row in range(n):
            columns = np.arange(row)
            propagator[row, :row] = response * decay ** (row - 1 - columns)

        integral_exp = response
        integral_exp2 = (1.0 - decay * decay) / (2.0 * self.rho)
        integral_cross = (integral_exp - integral_exp2) / self.rho
        integral_response2 = (
            step - 2.0 * integral_exp + integral_exp2
        ) / (self.rho * self.rho)

        # Exact quadratic forms for int sdot^2, int s^2, int s, and s(T).
        derivative_map = np.eye(n) - self.rho * propagator
        derivative_square = integral_exp2 * derivative_map.T @ derivative_map
        state_square = integral_exp2 * propagator.T @ propagator
        state_square += integral_cross * (propagator + propagator.T)
        state_square += integral_response2 * np.eye(n)
        state_integral = integral_exp * propagator.T @ np.ones(n)
        state_integral += (step - integral_exp) / self.rho * np.ones(n)
        terminal = response * decay ** np.arange(n - 1, -1, -1)

        hessian = 0.5 * derivative_square
        hessian -= 0.5 * self.alpha * self.alpha * state_square
        hessian += self.alpha * self.alpha * np.outer(
            state_integral, state_integral
        ) / (2.0 * (self.duration + 2.0))
        hessian += self.rho * np.outer(terminal, terminal) / 4.0
        linear = -(
            2.0 * self.target_center * self.alpha / (self.duration + 2.0)
        ) * state_integral
        linear -= 0.5 * self.target_extension * terminal
        constant = (
            2.0 * self.target_center * self.target_center / (self.duration + 2.0)
            + 0.25 * self.target_extension * self.target_extension
        )

        self.hessian = 0.5 * (hessian + hessian.T)
        self.linear = linear
        self.constant = float(constant)
        self.propagator = propagator
        self.decay = decay
        self.response = response

    def value(self, control: np.ndarray) -> float:
        return float(
            control @ self.hessian @ control
            + self.linear @ control
            + self.constant
        )

    def gradient(self, control: np.ndarray) -> np.ndarray:
        return 2.0 * self.hessian @ control + self.linear

    def reconstruct(
        self, control: np.ndarray, points_per_interval: int = 8
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return a fine time grid, exact state s, and step control R."""
        starts = self.propagator @ control
        local = np.linspace(0.0, self.duration / self.intervals, points_per_interval, endpoint=False)
        times: list[np.ndarray] = []
        states: list[np.ndarray] = []
        controls: list[np.ndarray] = []
        for index, initial in enumerate(starts):
            local_decay = np.exp(-self.rho * local)
            state = initial * local_decay
            state += control[index] * (1.0 - local_decay) / self.rho
            times.append(index * self.duration / self.intervals + local)
            states.append(state)
            controls.append(np.full_like(local, control[index]))
        terminal = self.decay * starts[-1] + self.response * control[-1]
        return (
            np.r_[np.concatenate(times), self.duration],
            np.r_[np.concatenate(states), terminal],
            np.r_[np.concatenate(controls), control[-1]],
        )


@dataclass
class LocalMinimum:
    work: float
    control: np.ndarray
    active_walls: int
    projected_kkt: float
    success: bool


def wall_count(control: np.ndarray, bound: float, tolerance: float = 2.0e-5) -> int:
    positive = int(np.count_nonzero(control >= bound - tolerance) >= 2)
    negative = int(np.count_nonzero(control <= -bound + tolerance) >= 2)
    return positive + negative


def projected_kkt_residual(
    control: np.ndarray, gradient: np.ndarray, bound: float, tolerance: float = 2.0e-7
) -> float:
    residual = gradient.copy()
    lower = control <= -bound + tolerance
    upper = control >= bound - tolerance
    residual[lower] = np.minimum(gradient[lower], 0.0)
    residual[upper] = np.maximum(gradient[upper], 0.0)
    return float(np.max(np.abs(residual)))


def deterministic_seeds(
    intervals: int,
    bound: float,
    analytic_seed: np.ndarray | None = None,
    continuation: np.ndarray | None = None,
) -> list[np.ndarray]:
    tau = (np.arange(intervals, dtype=float) + 0.5) / intervals
    seeds: list[np.ndarray] = []
    if continuation is not None:
        seeds.append(np.clip(continuation, -bound, bound))
    if analytic_seed is not None:
        seeds.append(np.clip(analytic_seed, -bound, bound))
    seeds.extend(
        [
            np.zeros(intervals),
            bound * np.ones(intervals),
            bound * np.sin(math.pi * tau),
            -bound * np.sin(math.pi * tau),
            bound * np.sin(2.0 * math.pi * tau),
            -bound * np.sin(2.0 * math.pi * tau),
            np.where(tau < 0.50, bound, -bound),
            np.where(tau < 0.50, -bound, bound),
            np.where(tau < 0.40, bound, -bound),
            np.where(tau < 0.60, bound, -bound),
        ]
    )
    return seeds


def minimize_from_seeds(
    problem: QuadraticControlProblem,
    control_bound: float,
    seeds: Iterable[np.ndarray],
) -> list[LocalMinimum]:
    candidates: list[LocalMinimum] = []
    bounds = [(-control_bound, control_bound)] * problem.intervals
    for seed in seeds:
        result = minimize(
            problem.value,
            np.clip(seed, -control_bound, control_bound),
            jac=problem.gradient,
            bounds=bounds,
            method="L-BFGS-B",
            options={
                "ftol": 2.0e-14,
                "gtol": 2.0e-10,
                "maxiter": 3500,
                "maxls": 80,
            },
        )
        gradient = problem.gradient(result.x)
        candidate = LocalMinimum(
            work=problem.value(result.x),
            control=result.x.copy(),
            active_walls=wall_count(result.x, control_bound),
            projected_kkt=projected_kkt_residual(
                result.x, gradient, control_bound
            ),
            success=bool(result.success),
        )
        # Retain distinct stationary controls, including metastable branches.
        if not any(
            np.linalg.norm(candidate.control - old.control, ord=np.inf) < 2.0e-5
            for old in candidates
        ):
            candidates.append(candidate)
    return sorted(candidates, key=lambda item: item.work)


def analytic_midpoint_seed(
    alpha: float,
    rho: float,
    duration: float,
    target_center: float,
    target_extension: float,
    intervals: int,
) -> np.ndarray | None:
    try:
        protocol = analytic_protocol(
            alpha,
            rho,
            duration,
            target_center,
            target_extension,
            samples=8 * intervals + 1,
        )
    except np.linalg.LinAlgError:
        return None
    midpoint = (np.arange(intervals, dtype=float) + 0.5) * duration / intervals
    return np.interp(midpoint, protocol["time"], protocol["R"])


def solve_global(
    alpha: float,
    rho: float,
    duration: float,
    target_center: float,
    target_extension: float,
    control_bound: float,
    intervals: int,
    continuation: np.ndarray | None = None,
) -> tuple[QuadraticControlProblem, LocalMinimum]:
    problem = QuadraticControlProblem(
        alpha,
        rho,
        duration,
        target_center,
        target_extension,
        intervals,
    )
    seed = analytic_midpoint_seed(
        alpha,
        rho,
        duration,
        target_center,
        target_extension,
        intervals,
    )
    candidates = minimize_from_seeds(
        problem,
        control_bound,
        deterministic_seeds(intervals, control_bound, seed, continuation),
    )
    if not candidates:
        raise RuntimeError("Box-constrained minimization returned no candidate")
    return problem, candidates[0]
