"""Memory-augmented multi-step gossip (Algorithm 1, lines 11-16).

All client states are stacked into an (N, P) matrix X; one gossip step is

    X^{c+1} = M X^c + beta (X^c - X^{c-1}),      c = 0..K-1,

with X^{-1} = X^0 at the start of every communication phase, so the first
step is a plain average and the network mean is preserved at every step
(1^T M = 1^T, and 1^T X^c = 1^T X^{c-1} by induction). beta = 0 recovers
plain multi-step gossip, and K = 1, beta = 0 is standard D-SGD mixing.
"""

from __future__ import annotations

from typing import Callable, List, Optional

import torch


def gossip(X: torch.Tensor, sample_M: Callable[[], torch.Tensor], K: int, beta: float,
           track: Optional[List[float]] = None, prev: Optional[torch.Tensor] = None,
           return_prev: bool = False):
    """Run K memory-augmented gossip steps. ``sample_M`` returns the (N, N) matrix to use
    at each step (constant for deterministic rules, freshly sampled for MATCHA).

    ``prev`` is X^{-1}; None means X^{-1} = X^0 (memory reset, the default).
    With ``return_prev`` the state X^{K-1} is also returned so it can be carried
    over as the memory of the next round."""
    prev = X if prev is None else prev
    cur = X
    for _ in range(K):
        nxt = sample_M() @ cur
        if beta != 0.0:
            nxt.add_(cur - prev, alpha=beta)
        prev, cur = cur, nxt
        if track is not None:
            track.append(consensus_error(cur))
    return (cur, prev) if return_prev else cur


def consensus_error(X: torch.Tensor) -> float:
    """E = 1/N sum_i ||x_i - x_bar||^2."""
    return float(((X - X.mean(0, keepdim=True)) ** 2).sum(1).mean())
