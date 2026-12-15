"""Two-sector small open economy that exports copper (resource-movement model).

Domestic good  Y_t = A_t N_Y^(1-alpha)   (numeraire, consumed)
Copper         X_t = Z   N_X^(1-alpha)   (exported at world price p_t)

One labor market (wage equalization), household with utility
ln C - chi N^(1+eta)/(1+eta), one-period foreign bonds b_{t+1} with a
debt-elastic premium 1 + r_t = (1 + r*) + psi (exp(-(b_{t+1} - b_bar)) - 1),
beta (1 + r*) = 1, and AR(1) processes for ln A_t and ln p_t.

States: (a, p, bhat) with bhat = net foreign assets as a share of steady-state
GDP; jump: c. Steady state normalized with N = 1/3, A = p = 1, b_bar = 0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .solver import LinearSolution, impulse_response, solve_klein


@dataclass
class SOEParams:
    alpha: float = 1 / 3
    beta: float = 0.995
    eta: float = 1.0           # inverse Frisch elasticity
    sX: float = 0.20           # copper income share of GDP (= copper labor share)
    psi: float = 0.001         # debt-elastic premium
    rho_a: float = 0.9
    rho_p: float = 0.9
    N: float = 1 / 3


def steady_state(p: SOEParams) -> dict:
    NX, NY = p.sX * p.N, (1 - p.sX) * p.N
    Y = NY ** (1 - p.alpha)                          # A = 1
    Z = (NX / NY) ** p.alpha                         # wage equalization with p = 1
    X = Z * NX ** (1 - p.alpha)
    GDP = Y + X
    w = (1 - p.alpha) * NY ** (-p.alpha)
    C = GDP                                          # b_bar = 0
    chi = w / (C * p.N ** p.eta)
    return dict(NX=NX, NY=NY, Y=Y, X=X, Z=Z, GDP=GDP, w=w, C=C, chi=chi)


def static_block(p: SOEParams) -> dict:
    """Each static variable as coefficients on (a, p, c)."""
    al, eta, sX = p.alpha, p.eta, p.sX
    nY = np.array([1 + eta * sX / al, -eta * sX / al, -1.0]) / (eta + al)
    nX = nY + np.array([-1 / al, 1 / al, 0.0])
    n = (1 - sX) * nY + sX * nX
    y = np.array([1.0, 0.0, 0.0]) + (1 - al) * nY
    x = (1 - al) * nX
    w = np.array([1.0, 0.0, 0.0]) - al * nY
    gdp = (1 - sX) * y + sX * (np.array([0.0, 1.0, 0.0]) + x)      # current prices
    gdp_real = (1 - sX) * y + sX * x                               # constant prices
    return dict(nY=nY, nX=nX, n=n, y=y, x=x, w=w, gdp=gdp, gdp_real=gdp_real)


def system(p: SOEParams) -> tuple[np.ndarray, np.ndarray]:
    """A E[x'] = B x with x = (a, p, bhat, c)."""
    ss = steady_state(p)
    st = static_block(p)
    ga, gp, gc = st["gdp"]
    psi_eff = p.psi * ss["GDP"]       # premium per unit of bhat
    A = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, p.beta * psi_eff, 1],               # bond Euler equation
    ], dtype=float)
    B = np.array([
        [p.rho_a, 0, 0, 0],
        [0, p.rho_p, 0, 0],
        [ga, gp, 1 / p.beta, gc - 1.0],            # budget: b' = gdp - c + b/beta
        [0, 0, 0, 1],
    ], dtype=float)
    return A, B


def solve(p: SOEParams | None = None) -> LinearSolution:
    p = p or SOEParams()
    A, B = system(p)
    return solve_klein(A, B, n_states=3)


def irf(p: SOEParams | None = None, shock: str = "copper", size: float = 10.0, horizon: int = 40) -> dict:
    """Responses (in %, CA in % of GDP) to a copper-price or domestic TFP shock."""
    p = p or SOEParams()
    sol = solve(p)
    impact = np.zeros(3)
    impact[{"tfp": 0, "copper": 1}[shock]] = size
    states, jumps = impulse_response(sol, impact, horizon + 1)
    a, pr, b, c = states[:, 0], states[:, 1], states[:, 2], jumps[:, 0]
    st = static_block(p)
    out = {k: v[0] * a + v[1] * pr + v[2] * c for k, v in st.items()}
    out.update(a=a, p=pr, c=c, bhat=b, ca=np.diff(b))
    return {k: v[:horizon] for k, v in out.items()}
