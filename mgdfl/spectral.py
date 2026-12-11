"""Spectral analysis of (memory-augmented) gossip, Section III of the paper.

First-order gossip      W <- M W,                       M = I - alpha L
Memory-augmented gossip W <- M W + beta (W - W_prev)

Projecting the memory recursion on the eigenvector of an eigenvalue mu of M
gives z^{c+1} = (mu + beta) z^c - beta z^{c-1}, with characteristic polynomial
r^2 - (mu + beta) r + beta = 0. For M = I - alpha L, mu = 1 - alpha lambda(L).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def laplacian_extremes(L: np.ndarray) -> tuple[float, float]:
    """Return (lambda_2(L), lambda_N(L)) of a connected graph Laplacian."""
    ev = np.sort(np.linalg.eigvalsh(L))
    if ev[1] <= 1e-10:
        raise ValueError("Graph is disconnected (lambda_2(L) == 0)")
    return float(ev[1]), float(ev[-1])


def optimal_first_order(L: np.ndarray) -> tuple[float, float]:
    """alpha* = 2 / (l2 + lN), rho* = (lN - l2) / (lN + l2)."""
    l2, lN = laplacian_extremes(L)
    return 2.0 / (l2 + lN), (lN - l2) / (lN + l2)


def optimal_memory(L: np.ndarray) -> tuple[float, float, float]:
    """Closed-form optimum of the memory-augmented consensus (paper Eqs. alpha*, beta*).

    alpha* = 4 / (sqrt(lN) + sqrt(l2))^2
    beta*  = ((sqrt(lN) - sqrt(l2)) / (sqrt(lN) + sqrt(l2)))^2
    rho_M* = sqrt(beta*)
    """
    l2, lN = laplacian_extremes(L)
    s2, sN = np.sqrt(l2), np.sqrt(lN)
    alpha = 4.0 / (sN + s2) ** 2
    beta = ((sN - s2) / (sN + s2)) ** 2
    return float(alpha), float(beta), float(np.sqrt(beta))


def _nontrivial_eigs(M: np.ndarray) -> np.ndarray:
    """Eigenvalues of symmetric M with the consensus eigenvalue 1 removed."""
    ev = np.sort(np.linalg.eigvalsh((M + M.T) / 2.0))
    return ev[:-1]


def first_order_rate(M: np.ndarray) -> float:
    """rho(M) = max(|mu_2|, |mu_N|)."""
    return float(np.max(np.abs(_nontrivial_eigs(M))))


def memory_rate(M: np.ndarray, beta: float) -> float:
    """rho_M(beta): largest root modulus of r^2 - (mu+beta) r + beta over mu != 1."""
    mu = _nontrivial_eigs(M)
    b = mu + beta
    disc = b * b - 4.0 * beta
    sq = np.sqrt(np.abs(disc))
    real_mod = np.maximum(np.abs(b + sq), np.abs(b - sq)) / 2.0
    cplx_mod = np.full_like(b, np.sqrt(max(beta, 0.0)))
    return float(np.max(np.where(disc >= 0, real_mod, cplx_mod)))


def optimal_beta(M: np.ndarray, grid: int = 4001) -> tuple[float, float]:
    """Numerically minimise rho_M(beta) over beta in [0, 1) for a fixed mixing matrix M.

    Used when MG-DFL is run on top of a mixing rule that is not I - alpha L
    (Metropolis-Hastings, Max-Degree, Jaccard, MATCHA's expected matrix).
    For M = I - alpha* L it recovers the closed-form beta*.
    """
    betas = np.linspace(0.0, 0.999, grid)
    rates = np.array([memory_rate(M, b) for b in betas])
    k = int(np.argmin(rates))
    lo, hi = betas[max(k - 1, 0)], betas[min(k + 1, grid - 1)]
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    for _ in range(80):
        c, d = hi - phi * (hi - lo), lo + phi * (hi - lo)
        if memory_rate(M, c) <= memory_rate(M, d):
            hi = d
        else:
            lo = c
    beta = (lo + hi) / 2.0
    return float(beta), memory_rate(M, beta)


def round_contraction(M: np.ndarray, beta: float, K: int) -> float:
    """Exact worst-case contraction of one K-step communication phase.

    With X^{-1} = X^0 the phase maps X^0 to p_K(M) X^0, where p_0 = 1, p_1 = mu and
    p_{c+1} = (mu + beta) p_c - beta p_{c-1}. Returns max_{mu != 1} |p_K(mu)|.
    Unlike the asymptotic factor rho_M^K, this includes the transient of the
    second-order recursion, which matters for small K.
    """
    mu = _nontrivial_eigs(M)
    prev, cur = np.ones_like(mu), mu.copy()
    if K == 0:
        return 1.0
    for _ in range(K - 1):
        prev, cur = cur, (mu + beta) * cur - beta * prev
    return float(np.max(np.abs(cur)))


@dataclass
class SpectralReport:
    mixing: str
    rho: float
    beta: float
    rho_memory: float
    K: int

    @property
    def rho_round(self) -> float:
        """Per-round contraction factor: rho^K (no memory) or rho_M^K (memory)."""
        r = self.rho_memory if self.beta > 0 else self.rho
        return r ** self.K

    def as_dict(self) -> dict:
        return {
            "mixing": self.mixing,
            "rho": self.rho,
            "beta": self.beta,
            "rho_memory": self.rho_memory,
            "K": self.K,
            "rho_round": self.rho_round,
        }
