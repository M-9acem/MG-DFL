import numpy as np
import torch

from mgdfl import spectral
from mgdfl.gossip import consensus_error, gossip
from mgdfl.topology import MIXING_RULES, build_mixing, laplacian, make_graph


def _graph():
    return make_graph("two_cluster_bridge", 20, seed=1)


def test_mixing_rules_are_doubly_stochastic():
    G = _graph()
    for rule in MIXING_RULES:
        mix = build_mixing(G, rule, memory=False)
        assert np.allclose(mix.M, mix.M.T)
        assert np.allclose(mix.M.sum(1), 1)
        assert mix.rho < 1


def test_closed_form_beta_matches_numerical():
    L = laplacian(_graph())
    alpha, beta, rho_m = spectral.optimal_memory(L)
    M = np.eye(L.shape[0]) - alpha * L
    assert abs(spectral.memory_rate(M, beta) - rho_m) < 1e-6
    b_num, r_num = spectral.optimal_beta(M)
    assert abs(r_num - rho_m) < 1e-3
    # memory strictly accelerates the optimal first-order rule
    _, rho1 = spectral.optimal_first_order(L)
    assert rho_m < rho1


def test_gossip_preserves_mean_and_contracts_at_predicted_rate():
    G = _graph()
    mix = build_mixing(G, "laplacian", memory=True)
    M = torch.tensor(mix.M, dtype=torch.float64)
    X = torch.randn(20, 7, dtype=torch.float64)
    K = 120
    Y = gossip(X, lambda: M, K, mix.beta)
    assert torch.allclose(X.mean(0), Y.mean(0), atol=1e-10)
    # empirical asymptotic rate close to rho_M* (critically damped -> allow polynomial factor)
    errs = []
    gossip(X, lambda: M, K, mix.beta, track=errs)
    emp = (errs[-1] / errs[-61]) ** (1 / 120)  # squared error -> rate^2 per step
    assert abs(emp - mix.rho_memory) < 0.03
    # K-step operator matches the polynomial used by round_contraction
    for k in (1, 3, 5):
        Xc = X - X.mean(0)
        Yk = gossip(Xc, lambda: M, k, mix.beta)
        bound = spectral.round_contraction(mix.M, mix.beta, k)
        assert Yk.norm() <= bound * Xc.norm() + 1e-9


def test_memory_faster_than_plain_gossip():
    G = _graph()
    plain = build_mixing(G, "jaccard", memory=False)
    mem = build_mixing(G, "jaccard", memory=True)
    assert mem.beta > 0 and mem.rho_memory < plain.rho
    X = torch.randn(20, 5, dtype=torch.float64)
    a = consensus_error(gossip(X, lambda: torch.tensor(plain.M), 30, 0.0))
    b = consensus_error(gossip(X, lambda: torch.tensor(mem.M), 30, mem.beta))
    assert b < a
