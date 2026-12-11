#!/usr/bin/env python
"""Print the spectral quantities of Section III for every mixing rule / K on the paper topology."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mgdfl import spectral
from mgdfl.topology import build_mixing, laplacian, make_graph

G = make_graph("two_cluster_bridge", 40, seed=42)
l2, lN = spectral.laplacian_extremes(laplacian(G))
print(f"two_cluster_bridge N=40: edges={G.number_of_edges()} bridge={G.graph['bridge']} lambda2={l2:.4f} lambdaN={lN:.4f}")
print(f"{'mixing':22s} {'mem':>4s} {'beta':>7s} {'rho':>7s} {'rho_M':>7s} " + " ".join(f"K={k}:asym/exact" for k in (1, 3, 5, 8)))
for rule in ["metropolis_hastings", "max_degree", "jaccard", "matcha", "laplacian"]:
    for mem in (False, True):
        m = build_mixing(G, rule, mem)
        r = m.rho_memory if mem else m.rho
        cols = " ".join(f"{r**k:7.4f}/{spectral.round_contraction(m.M, m.beta, k):7.4f}" for k in (1, 3, 5, 8))
        print(f"{rule:22s} {str(mem):>4s} {m.beta:7.4f} {m.rho:7.4f} {m.rho_memory:7.4f} {cols}")
