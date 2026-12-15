"""Three-equation New Keynesian model with an exogenous credit spread.

    x_t  = E x_{t+1} - (1/sigma) (i_t - E pi_{t+1} + s_t)      dynamic IS
    pi_t = beta E pi_{t+1} + kappa (sigma + chi) x_t           Phillips curve
    i_t  = phi_pi pi_t + phi_x x_t                             Taylor rule
    s_t  = rho_s s_{t-1} + eps_t                               credit spread

The natural rate is set to zero (only the spread shock is studied).
State: s; jumps: (x, pi).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .solver import LinearSolution, impulse_response, solve_klein


@dataclass
class NKParams:
    sigma: float = 1.0
    beta: float = 0.995
    chi: float = 1.0
    kappa: float = 0.1275
    phi_pi: float = 1.5
    phi_x: float = 0.125
    rho_s: float = 0.9
    sd_s: float = 0.25        # one standard deviation = 25 bp

    @property
    def kappa_gap(self) -> float:
        return self.kappa * (self.sigma + self.chi)


def system(p: NKParams) -> tuple[np.ndarray, np.ndarray]:
    """A E[z'] = B z with z = (s, x, pi)."""
    sg, kg = p.sigma, p.kappa_gap
    A = np.array([
        [1, 0, 0],
        [0, 1, 1 / sg],
        [0, 0, p.beta],
    ], dtype=float)
    B = np.array([
        [p.rho_s, 0, 0],
        [1 / sg, 1 + p.phi_x / sg, p.phi_pi / sg],
        [0, -kg, 1],
    ], dtype=float)
    return A, B


def determinacy_condition(p: NKParams) -> float:
    """Positive iff the Taylor rule delivers a unique equilibrium."""
    return p.kappa_gap * (p.phi_pi - 1) + (1 - p.beta) * p.phi_x


def solve(p: NKParams | None = None) -> LinearSolution:
    p = p or NKParams()
    A, B = system(p)
    return solve_klein(A, B, n_states=1)


def irf(p: NKParams | None = None, horizon: int = 20) -> dict:
    """Responses (percentage points) to a one-s.d. positive spread shock."""
    p = p or NKParams()
    sol = solve(p)
    states, jumps = impulse_response(sol, np.array([p.sd_s]), horizon + 1)
    s, x, pi = states[:, 0], jumps[:, 0], jumps[:, 1]
    i = p.phi_pi * pi + p.phi_x * x
    r = i - np.append(pi[1:], pi[-1] * p.rho_s)     # i_t - E_t pi_{t+1}
    out = dict(s=s, x=x, pi=pi, i=i, r=r, rb=r + s)
    return {k: v[:horizon] for k, v in out.items()}
