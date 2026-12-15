"""Klein (2000) / Blanchard-Kahn solver for linear rational-expectations models.

The model is written as

    A E_t[x_{t+1}] = B x_t,      x_t = (k_t, j_t)

where k_t are the n_k predetermined (state) variables, listed first, and j_t
are the forward-looking (jump) variables. The solution has the form

    j_t     = F k_t
    k_{t+1} = P k_t + shocks_{t+1}

It exists and is unique when the number of stable generalized eigenvalues
(|lambda| < 1) equals n_k, i.e. when the number of unstable roots equals the
number of jump variables (Blanchard-Kahn condition).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import ordqz


class BlanchardKahnError(RuntimeError):
    """Raised when the model has no stable solution or infinitely many."""


@dataclass
class LinearSolution:
    F: np.ndarray            # jumps  = F @ states
    P: np.ndarray            # states' = P @ states
    eigenvalues: np.ndarray  # generalized eigenvalues, sorted by modulus
    n_states: int

    @property
    def n_unstable(self) -> int:
        return int(np.sum(np.abs(self.eigenvalues) > 1))


def solve_klein(A: np.ndarray, B: np.ndarray, n_states: int, tol: float = 1e-10) -> LinearSolution:
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    n = A.shape[0]
    if A.shape != (n, n) or B.shape != (n, n):
        raise ValueError("A and B must be square matrices of the same size")

    # Generalized Schur form of the pencil (B, A): B = Q S Z^H, A = Q T Z^H.
    # The ratios S_ii / T_ii are the roots lambda of B v = lambda A v,
    # ordered with the stable ones (inside the unit circle) first.
    S, T, alpha, beta, Q, Z = ordqz(B, A, sort="iuc", output="complex")
    with np.errstate(divide="ignore", invalid="ignore"):
        eig = np.where(np.abs(beta) > tol, alpha / beta, np.inf)

    n_stable = int(np.sum(np.abs(eig) < 1 - tol))
    if n_stable < n_states:
        raise BlanchardKahnError(
            f"No stable solution: {n_stable} stable roots for {n_states} states "
            f"({n - n_stable} unstable roots for {n - n_states} jump variables)."
        )
    if n_stable > n_states:
        raise BlanchardKahnError(
            f"Indeterminacy: {n_stable} stable roots for {n_states} states "
            f"({n - n_stable} unstable roots for {n - n_states} jump variables)."
        )

    ns = n_states
    Z11, Z21 = Z[:ns, :ns], Z[ns:, :ns]
    S11, T11 = S[:ns, :ns], T[:ns, :ns]
    if np.linalg.matrix_rank(Z11) < ns:
        raise BlanchardKahnError("Rank condition fails: Z11 is singular.")

    Z11_inv = np.linalg.inv(Z11)
    F = Z21 @ Z11_inv
    P = Z11 @ np.linalg.solve(T11, S11) @ Z11_inv

    order = np.argsort(np.abs(eig))
    return LinearSolution(F=np.real_if_close(F, tol=1e6).real,
                          P=np.real_if_close(P, tol=1e6).real,
                          eigenvalues=eig[order], n_states=ns)


def impulse_response(sol: LinearSolution, impact: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Responses of states and jumps to an impulse that moves the states at t = 0.

    Returns (states, jumps) with shapes (horizon, n_states) and (horizon, n_jumps).
    """
    k = np.asarray(impact, dtype=float).copy()
    states, jumps = [], []
    for _ in range(horizon):
        states.append(k.copy())
        jumps.append(sol.F @ k)
        k = sol.P @ k
    return np.array(states), np.array(jumps)
