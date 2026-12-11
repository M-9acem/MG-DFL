"""Communication graphs and mixing matrices (Section II of the paper)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np

from . import spectral

Edge = Tuple[int, int]

MIXING_RULES = ("metropolis_hastings", "max_degree", "jaccard", "laplacian", "matcha")


# --------------------------------------------------------------------------- graphs
def two_cluster_bridge(num_clients: int = 40, intra_prob: float = 0.8, seed: int = 42) -> nx.Graph:
    """Two mirrored dense clusters joined by a single bridge edge between their hubs.

    Each cluster is an Erdos-Renyi graph G(N/2, intra_prob); cluster 2 mirrors
    cluster 1 so the topology is symmetric. The single bridge makes
    lambda_2(L) small, the bridge-limited regime studied in the paper.
    """
    if num_clients < 4:
        raise ValueError("two_cluster_bridge needs at least 4 clients")
    rng = np.random.default_rng(seed)
    half = num_clients // 2
    c1, c2 = list(range(half)), list(range(half, num_clients))
    for _ in range(1000):
        G = nx.Graph()
        G.add_nodes_from(range(num_clients))
        for a in range(half):
            for b in range(a + 1, half):
                if rng.random() < intra_prob:
                    G.add_edge(c1[a], c1[b])
                    G.add_edge(c2[a], c2[b])
        if nx.is_connected(G.subgraph(c1)):
            break
    else:  # pragma: no cover
        raise RuntimeError("Could not sample a connected cluster")
    hub1 = max(c1, key=G.degree)
    hub2 = max(c2, key=G.degree)
    G.add_edge(hub1, hub2)
    G.graph.update(kind="two_cluster_bridge", bridge=(hub1, hub2), intra_prob=intra_prob, seed=seed)
    return G


def make_graph(kind: str, num_clients: int, seed: int = 42, **kw) -> nx.Graph:
    if kind == "two_cluster_bridge":
        return two_cluster_bridge(num_clients, kw.get("intra_prob", 0.8), seed)
    if kind == "ring":
        return nx.cycle_graph(num_clients)
    if kind == "complete":
        return nx.complete_graph(num_clients)
    if kind == "small_world":
        return nx.connected_watts_strogatz_graph(num_clients, kw.get("k", 4), kw.get("p", 0.1), seed=seed)
    raise ValueError(f"unknown graph kind {kind}")


def laplacian(G: nx.Graph) -> np.ndarray:
    return nx.laplacian_matrix(G, nodelist=range(G.number_of_nodes())).toarray().astype(float)


# --------------------------------------------------------------------------- mixing rules
def metropolis_hastings(G: nx.Graph) -> np.ndarray:
    n = G.number_of_nodes()
    W = np.zeros((n, n))
    for i, j in G.edges():
        W[i, j] = W[j, i] = 1.0 / (1.0 + max(G.degree(i), G.degree(j)))
    W[np.diag_indices(n)] = 1.0 - W.sum(1)
    return W


def max_degree(G: nx.Graph) -> np.ndarray:
    n = G.number_of_nodes()
    dmax = max(d for _, d in G.degree())
    W = np.zeros((n, n))
    for i, j in G.edges():
        W[i, j] = W[j, i] = 1.0 / dmax
    W[np.diag_indices(n)] = 1.0 - W.sum(1)
    return W


def jaccard(G: nx.Graph) -> np.ndarray:
    """Topology-aware Jaccard weights on closed neighbourhoods N[i] = {i} U N(i).

    y_ij = 1 - |N[i] & N[j]| / |N[i] | N[j]|, row-rescaled if a row exceeds 1,
    symmetrised by min(y_ij, y_ji), self-weight closes the row. Edges between
    structurally different nodes (the bridge) receive the largest weight,
    which is what lets information cross the bottleneck.
    """
    n = G.number_of_nodes()
    nb = [set(G.neighbors(i)) | {i} for i in range(n)]
    Y = np.zeros((n, n))
    for i in range(n):
        for j in G.neighbors(i):
            Y[i, j] = 1.0 - len(nb[i] & nb[j]) / len(nb[i] | nb[j])
        s = Y[i].sum()
        if s > 1.0:
            Y[i] /= s
    W = np.minimum(Y, Y.T)
    W[np.diag_indices(n)] = 1.0 - W.sum(1)
    return W


def laplacian_mixing(G: nx.Graph, alpha: float) -> np.ndarray:
    """Equal-weight mixing M = I - alpha L (paper Eq. (Malpha))."""
    return np.eye(G.number_of_nodes()) - alpha * laplacian(G)


# --------------------------------------------------------------------------- MATCHA
def _matching_decomposition(G: nx.Graph) -> List[List[Edge]]:
    if G.number_of_edges() == 0:
        return []
    colouring = nx.greedy_color(nx.line_graph(G), strategy="largest_first")
    groups: Dict[int, List[Edge]] = {}
    for (u, v), c in colouring.items():
        groups.setdefault(c, []).append((min(u, v), max(u, v)))
    return [sorted(groups[c]) for c in sorted(groups)]


def _edge_laplacian(edges: Sequence[Edge], n: int) -> np.ndarray:
    L = np.zeros((n, n))
    for u, v in edges:
        L[u, u] += 1
        L[v, v] += 1
        L[u, v] -= 1
        L[v, u] -= 1
    return L


@dataclass
class MatchaPlan:
    """MATCHA (Wang et al.): sample disjoint matchings, mix with I - alpha L(k)."""

    n: int
    matchings: List[List[Edge]]
    probs: np.ndarray
    alpha: float
    budget: float
    _laps: List[np.ndarray] = field(default_factory=list, repr=False)

    @classmethod
    def build(cls, G: nx.Graph, budget: float = 0.5) -> "MatchaPlan":
        n = G.number_of_nodes()
        matchings = _matching_decomposition(G)
        laps = [_edge_laplacian(m, n) for m in matchings]
        probs = cls._optimal_probs(laps, budget)
        alpha = cls._optimal_alpha(laps, probs)
        return cls(n, matchings, probs, alpha, budget, laps)

    @staticmethod
    def _optimal_probs(laps: List[np.ndarray], budget: float) -> np.ndarray:
        m = len(laps)
        uniform = np.full(m, min(budget, 1.0))
        if budget >= 1.0:
            return uniform
        try:
            import cvxpy as cp
        except ImportError:
            return uniform
        n = laps[0].shape[0]
        p = cp.Variable(m)
        Lp = sum(p[j] * laps[j] for j in range(m))
        prob = cp.Problem(cp.Maximize(cp.lambda_min(Lp + np.ones((n, n)))),
                          [p >= 0, p <= 1, cp.sum(p) <= budget * m])
        try:
            prob.solve(solver=cp.SCS, eps=1e-6, max_iters=20000)
        except Exception:  # noqa: BLE001
            return uniform
        if p.value is None:
            return uniform
        probs = np.clip(np.asarray(p.value, float), 0, 1)

        def l2(pv):
            return np.sort(np.linalg.eigvalsh(sum(pj * L for pj, L in zip(pv, laps))))[1]

        return probs if l2(probs) >= l2(uniform) - 1e-9 else uniform

    @staticmethod
    def _optimal_alpha(laps: List[np.ndarray], probs: np.ndarray) -> float:
        n = laps[0].shape[0]
        Lbar = sum(p * L for p, L in zip(probs, laps))
        Ltil = sum(p * (1 - p) * L for p, L in zip(probs, laps))
        A = np.eye(n) - np.ones((n, n)) / n
        Q = Lbar @ Lbar + 2 * Ltil

        def rho(a):
            return np.max(np.abs(np.linalg.eigvalsh(A - 2 * a * Lbar + a * a * Q)))

        hi = 2.0 / np.max(np.linalg.eigvalsh(Lbar))
        grid = np.linspace(0, hi, 2001)[1:]
        return float(grid[int(np.argmin([rho(a) for a in grid]))])

    def expected(self) -> np.ndarray:
        Lbar = sum(p * L for p, L in zip(self.probs, self._laps))
        return np.eye(self.n) - self.alpha * Lbar

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        on = rng.random(len(self.matchings)) < self.probs
        L = sum((L for L, o in zip(self._laps, on) if o), np.zeros((self.n, self.n)))
        return np.eye(self.n) - self.alpha * L


# --------------------------------------------------------------------------- factory
@dataclass
class Mixing:
    """A (possibly random) mixing rule plus the memory coefficient used with it."""

    name: str
    M: np.ndarray                      # deterministic matrix, or E[M] for MATCHA
    beta: float
    rho: float                         # first-order rate of M
    rho_memory: float                  # rate with memory beta
    matcha: Optional[MatchaPlan] = None

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return self.matcha.sample(rng) if self.matcha is not None else self.M


def build_mixing(G: nx.Graph, rule: str, memory: bool, beta: Optional[float] = None,
                 matcha_budget: float = 0.5) -> Mixing:
    """Build mixing matrix M and the memory coefficient beta.

    memory=False -> beta = 0 (plain multi-step gossip).
    memory=True and beta=None -> optimal beta*:
        * rule 'laplacian': closed-form (alpha*, beta*) of Section III;
        * other rules: beta* minimising rho_M for the fixed M (numerical).
    """
    if rule not in MIXING_RULES:
        raise ValueError(f"unknown mixing rule {rule}; choose from {MIXING_RULES}")
    L = laplacian(G)
    plan = None
    if rule == "laplacian":
        if memory:
            alpha, beta_star, _ = spectral.optimal_memory(L)
        else:
            alpha, _ = spectral.optimal_first_order(L)
            beta_star = 0.0
        M = laplacian_mixing(G, alpha)
    elif rule == "matcha":
        plan = MatchaPlan.build(G, matcha_budget)
        M = plan.expected()
        beta_star = spectral.optimal_beta(M)[0] if memory else 0.0
    else:
        M = {"metropolis_hastings": metropolis_hastings, "max_degree": max_degree, "jaccard": jaccard}[rule](G)
        beta_star = spectral.optimal_beta(M)[0] if memory else 0.0
    if not memory:
        b = 0.0
    else:
        b = beta_star if beta is None else float(beta)
    assert np.allclose(M, M.T, atol=1e-8) and np.allclose(M.sum(1), 1.0, atol=1e-8), "M must be symmetric doubly stochastic"
    return Mixing(rule, M, b, spectral.first_order_rate(M), spectral.memory_rate(M, b), plan)
