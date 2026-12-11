"""MG-DFL training loop (Algorithm 1).

Every round t:
  1. local training: each client runs E epochs of Adam/SGD on its private data
     starting from w_i^t, giving w_i^{t+1/2};
  2. communication: K memory-augmented gossip steps on the stacked models;
  3. w_i^{t+1} = w_i^{t,K}.
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from . import data as data_mod
from .gossip import consensus_error, gossip
from .models import build_model
from .topology import build_mixing, laplacian, make_graph
from . import spectral


@dataclass
class Config:
    name: str = "run"
    out_dir: str = "results"
    data_dir: str = "data"
    # system
    num_clients: int = 40
    graph: str = "two_cluster_bridge"
    intra_prob: float = 0.8
    topology_seed: int = 42
    partition_alpha: float = 0.5
    partition_seed: int = 42
    # algorithm
    mixing: str = "jaccard"           # metropolis_hastings | max_degree | jaccard | laplacian | matcha
    K: int = 1                        # gossip steps per round
    memory: bool = False              # memory augmentation (beta* unless beta given)
    beta: Optional[float] = None
    memory_init: str = "reset"        # reset: w^{t,-1}=w^{t,0}; carry: w^{t,-1}=w^{t-1,K-1}
    matcha_budget: float = 0.5
    # learning
    model: str = "resnet8"
    optimizer: str = "adam"
    lr: float = 1e-3
    epochs: int = 2                   # E local epochs per round
    batch_size: int = 128
    rounds: int = 500
    seed: int = 0                     # model init + SGD sampling
    # logging
    eval_every: int = 5               # average-model test accuracy
    client_eval_every: int = 50       # mean per-client test accuracy (more expensive)
    device: str = "cuda"


@dataclass
class _Layout:
    tensors: List[torch.Tensor] = field(default_factory=list)
    sizes: List[int] = field(default_factory=list)

    @classmethod
    def of(cls, model: torch.nn.Module) -> "_Layout":
        ts = [p.data for p in model.parameters()] + [b for b in model.buffers() if b.is_floating_point()]
        return cls(ts, [t.numel() for t in ts])

    @property
    def dim(self) -> int:
        return sum(self.sizes)

    def read(self) -> torch.Tensor:
        return torch.cat([t.reshape(-1) for t in self.tensors])

    def write(self, v: torch.Tensor) -> None:
        for t, chunk in zip(self.tensors, torch.split(v, self.sizes)):
            t.copy_(chunk.view_as(t))


def _make_opt(model, cfg: Config):
    if cfg.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg.lr, foreach=True)
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9, foreach=True)
    raise ValueError(cfg.optimizer)


@torch.no_grad()
def _evaluate(model, x, y, bs: int = 1000) -> tuple[float, float]:
    model.eval()
    correct, loss = 0, 0.0
    for i in range(0, len(x), bs):
        out = model(data_mod.normalize(x[i:i + bs]))
        loss += F.cross_entropy(out, y[i:i + bs], reduction="sum").item()
        correct += (out.argmax(1) == y[i:i + bs]).sum().item()
    return 100.0 * correct / len(x), loss / len(x)


def forward_flops(model, device) -> float:
    """FLOPs of one forward pass on a single 3x32x32 image."""
    from torch.utils.flop_counter import FlopCounterMode

    model.eval()
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(torch.zeros(1, 3, 32, 32, device=device))
    return float(fc.get_total_flops())


def run(cfg: Config) -> dict:
    run_dir = os.path.join(cfg.out_dir, cfg.name)
    os.makedirs(run_dir, exist_ok=True)
    done = os.path.join(run_dir, "summary.json")
    if os.path.exists(done):
        print(f"[skip] {cfg.name} already finished")
        with open(done) as f:
            return json.load(f)

    device = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")
    torch.backends.cudnn.benchmark = False   # benchmark workspaces OOM when runs share a GPU

    # ---------------------------------------------------------------- topology & mixing
    G = make_graph(cfg.graph, cfg.num_clients, cfg.topology_seed, intra_prob=cfg.intra_prob)
    mix = build_mixing(G, cfg.mixing, cfg.memory, cfg.beta, cfg.matcha_budget)
    l2, lN = spectral.laplacian_extremes(laplacian(G))
    rep = spectral.SpectralReport(cfg.mixing, mix.rho, mix.beta, mix.rho_memory, cfg.K).as_dict()
    rep.update(lambda2=l2, lambdaN=lN, edges=G.number_of_edges(),
               round_contraction=spectral.round_contraction(mix.M, mix.beta, cfg.K),
               bridge=list(G.graph.get("bridge", [])))
    print(f"[{cfg.name}] mixing={cfg.mixing} K={cfg.K} beta={mix.beta:.4f} rho={mix.rho:.4f} "
          f"rho_M={mix.rho_memory:.4f} rho_round={rep['rho_round']:.4f} lambda2={l2:.4f}")
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=2)
    with open(os.path.join(run_dir, "spectral.json"), "w") as f:
        json.dump(rep, f, indent=2)
    np.save(os.path.join(run_dir, "mixing.npy"), mix.M)

    rng_mix = np.random.default_rng(cfg.seed + 12345)
    M_dev = torch.tensor(mix.M, dtype=torch.float32, device=device)

    def sample_M():
        if mix.matcha is None:
            return M_dev
        return torch.tensor(mix.sample(rng_mix), dtype=torch.float32, device=device)

    # ---------------------------------------------------------------- data
    xtr, ytr, xte, yte = data_mod.load_cifar10(cfg.data_dir, device)
    parts = data_mod.dirichlet_partition(ytr.cpu().numpy(), cfg.num_clients, cfg.partition_alpha, cfg.partition_seed)
    parts_dev = [torch.as_tensor(p, device=device) for p in parts]
    sizes = np.array([len(p) for p in parts])

    # ---------------------------------------------------------------- model & state
    torch.manual_seed(cfg.seed)
    model = build_model(cfg.model).to(device)
    flops_fwd = forward_flops(model, device)
    lay = _Layout.of(model)
    X = lay.read().unsqueeze(0).repeat(cfg.num_clients, 1)   # w_i^0 = w_0 for all clients
    gen = torch.Generator(device=device).manual_seed(cfg.seed)

    # local training FLOPs per round (fwd + bwd ~ 3x fwd), summed over clients and averaged per client
    flops_round_total = 3.0 * flops_fwd * cfg.epochs * float(sizes.sum())
    flops_round_client = flops_round_total / cfg.num_clients

    fields = ["round", "comp_time_s", "comm_time_s", "wall_s", "consensus_pre", "consensus_post",
              "avg_acc", "avg_loss", "client_acc_mean", "client_acc_std", "train_loss",
              "cum_gflops_client"]
    fcsv = open(os.path.join(run_dir, "metrics.csv"), "w", newline="")
    writer = csv.DictWriter(fcsv, fieldnames=fields)
    writer.writeheader()

    if cfg.memory_init not in ("reset", "carry"):
        raise ValueError(cfg.memory_init)
    X_prev = None
    t_start = time.time()
    best_acc, last = 0.0, {}
    for t in range(1, cfg.rounds + 1):
        # ---------------- local training phase
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        losses = []
        model.train()
        for i in range(cfg.num_clients):
            lay.write(X[i])
            opt = _make_opt(model, cfg)              # fresh optimiser state each round
            idx = parts_dev[i]
            n = idx.numel()
            for _ in range(cfg.epochs):
                perm = idx[torch.randperm(n, device=device, generator=gen)]
                for b in range(0, n, cfg.batch_size):
                    bi = perm[b:b + cfg.batch_size]
                    if bi.numel() < 2:               # BatchNorm needs >1 sample
                        continue
                    loss = F.cross_entropy(model(data_mod.normalize(xtr[bi])), ytr[bi])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            losses.append(loss.detach())
            X[i].copy_(lay.read())
        train_loss = float(torch.stack(losses).mean())
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()

        # ---------------- memory-augmented multi-step gossip
        with torch.no_grad():
            ce_pre = consensus_error(X)
            X, last_prev = gossip(X, sample_M, cfg.K, mix.beta,
                                  prev=X_prev if cfg.memory_init == "carry" else None, return_prev=True)
            if cfg.memory_init == "carry" and mix.beta != 0.0:
                X_prev = last_prev
            ce_post = consensus_error(X)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.time()

        row = dict(round=t, comp_time_s=t1 - t0, comm_time_s=t2 - t1, wall_s=t2 - t_start,
                   consensus_pre=ce_pre, consensus_post=ce_post, train_loss=train_loss,
                   cum_gflops_client=t * flops_round_client / 1e9,
                   avg_acc="", avg_loss="", client_acc_mean="", client_acc_std="")
        if not math.isfinite(train_loss) or not math.isfinite(ce_post) or ce_post > 1e12:
            print(f"[{cfg.name}] diverged at round {t}")
            writer.writerow(row)
            last = row
            break

        if t % cfg.eval_every == 0 or t == 1 or t == cfg.rounds:
            lay.write(X.mean(0))
            acc, l = _evaluate(model, xte, yte)
            row.update(avg_acc=acc, avg_loss=l)
            best_acc = max(best_acc, acc)
        if t % cfg.client_eval_every == 0 or t == cfg.rounds:
            accs = []
            for i in range(cfg.num_clients):
                lay.write(X[i])
                accs.append(_evaluate(model, xte, yte)[0])
            row.update(client_acc_mean=float(np.mean(accs)), client_acc_std=float(np.std(accs)))
        writer.writerow(row)
        last = row
        if t % 10 == 0 or t == 1:
            fcsv.flush()
            print(f"[{cfg.name}] r{t:4d} loss={train_loss:.3f} acc={row['avg_acc']} "
                  f"CE {ce_pre:.3e}->{ce_post:.3e} comp={t1 - t0:.2f}s", flush=True)
    fcsv.close()

    summary = dict(name=cfg.name, rounds_run=last.get("round", 0), best_avg_acc=best_acc,
                   final_avg_acc=last.get("avg_acc"), final_client_acc=last.get("client_acc_mean"),
                   forward_mflops=flops_fwd / 1e6, gflops_per_round_client=flops_round_client / 1e9,
                   wall_s=time.time() - t_start, **{f"spectral_{k}": v for k, v in rep.items()})
    torch.save(X.mean(0).cpu(), os.path.join(run_dir, "avg_model_vector.pt"))
    with open(done, "w") as f:
        json.dump(summary, f, indent=2)
    return summary
