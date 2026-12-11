"""MG-DFL: Memory-augmented multi-step gossip for decentralized federated learning."""

from .gossip import consensus_error, gossip
from .runner import Config, run
from .topology import build_mixing, make_graph

__all__ = ["Config", "run", "gossip", "consensus_error", "build_mixing", "make_graph"]
