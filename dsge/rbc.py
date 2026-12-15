"""Basic Real Business Cycle model (social planner), log-linearized.

    max E0 sum beta^t [ln C_t + chi ln(1 - N_t)]
    s.t. C_t + K_{t+1} - (1 - delta) K_t = A_t K_t^alpha N_t^(1-alpha)
         ln A_t = rho ln A_{t-1} + eps_t

Variables are log deviations from steady state. State vector: (a, k); jump: c.
Hours are eliminated with the labor-leisure condition, n = (1 - N)(y - c).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .solver import LinearSolution, impulse_response, solve_klein


@dataclass
class RBCParams:
    alpha: float = 1 / 3
    beta: float = 0.995
    delta: float = 0.025
    rho: float = 0.979
    N: float = 1 / 3          # steady-state hours (chi is set to deliver it)


def steady_state(p: RBCParams) -> dict:
    Rk = 1 / p.beta - (1 - p.delta)            # marginal product of capital
    K_Y = p.alpha / Rk
    I_Y = p.delta * K_Y
    C_Y = 1 - I_Y
    chi = (1 - p.alpha) * (1 - p.N) / (p.N * C_Y)   # labor-leisure condition
    return dict(Rk=Rk, K_Y=K_Y, Y_K=1 / K_Y, I_Y=I_Y, C_Y=C_Y, chi=chi)


def static_output(p: RBCParams) -> np.ndarray:
    """Coefficients of y = ya*a + yk*k + yc*c after eliminating hours."""
    d = 1 - (1 - p.alpha) * (1 - p.N)
    return np.array([1.0, p.alpha, -(1 - p.alpha) * (1 - p.N)]) / d


def system(p: RBCParams) -> tuple[np.ndarray, np.ndarray]:
    """Matrices of A E[x'] = B x with x = (a, k, c)."""
    ss = steady_state(p)
    ya, yk, yc = static_output(p)
    bRk = p.beta * ss["Rk"]
    g = p.delta / ss["I_Y"]                  # = Y/K
    A = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-bRk * ya, -bRk * (yk - 1), 1 - bRk * yc],   # Euler equation
    ])
    B = np.array([
        [p.rho, 0.0, 0.0],
        [g * ya, (1 - p.delta) + g * yk, g * (yc - ss["C_Y"])],  # capital accumulation
        [0.0, 0.0, 1.0],
    ])
    return A, B


def transition_matrix(p: RBCParams) -> np.ndarray:
    """M in E[X_{t+1}] = M X_t, X = (a, k, c)."""
    A, B = system(p)
    return np.linalg.solve(A, B)


def solve(p: RBCParams | None = None) -> LinearSolution:
    p = p or RBCParams()
    A, B = system(p)
    return solve_klein(A, B, n_states=2)


def irf(p: RBCParams | None = None, shock: float = 1.0, horizon: int = 40) -> dict:
    """Responses (in %) to a TFP shock of size `shock` percent."""
    p = p or RBCParams()
    sol = solve(p)
    ss = steady_state(p)
    states, jumps = impulse_response(sol, np.array([shock, 0.0]), horizon)
    a, k, c = states[:, 0], states[:, 1], jumps[:, 0]
    ya, yk, yc = static_output(p)
    y = ya * a + yk * k + yc * c
    i = (y - ss["C_Y"] * c) / ss["I_Y"]
    n = (1 - p.N) * (y - c)
    w = y - n
    return dict(a=a, k=k, c=c, y=y, i=i, n=n, w=w)
