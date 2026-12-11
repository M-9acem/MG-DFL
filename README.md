# Leveraging Memory for Efficient Gossip-Based Decentralized Federated Learning

This is the official repository for our paper *Leveraging Memory for Efficient Gossip-Based Decentralized Federated Learning*, presented at FLTA 2026.

We study how combining earlier model versions with multiple gossip exchanges can accelerate decentralized federated learning under a constrained network topology.

[View the paper record on HAL](https://hal.science/view/index/docid/5856375)

## MG-DFL in one equation

Every round, each client runs `E` local epochs, then the network performs `K`
memory-augmented gossip exchanges (Algorithm 1):

```
w_i^{t,c+1} = sum_j M_ij w_j^{t,c} + beta (w_i^{t,c} - w_i^{t,c-1}),   c = 0..K-1
```

`beta = 0` gives plain multi-step gossip; `K = 1, beta = 0` is standard D-SGD.
The memory coefficient defaults to the optimum `beta*`:

* for `M = I - alpha L` (mixing `laplacian`) the closed form of Section III,
  `alpha* = 4 / (sqrt(lambda_N) + sqrt(lambda_2))^2`,
  `beta* = ((sqrt(lambda_N) - sqrt(lambda_2)) / (sqrt(lambda_N) + sqrt(lambda_2)))^2`;
* for any other mixing rule (Metropolis-Hastings, Max-Degree, Jaccard, MATCHA),
  the `beta` that minimises the asymptotic rate `rho_M` of the fixed matrix `M`.

## Layout

```
mgdfl/
  spectral.py   rho, rho_M, closed-form (alpha*, beta*), numerical beta*, exact K-step contraction
  topology.py   two-cluster bridge graph, MH / Max-Degree / Jaccard / I-alpha L / MATCHA mixing
  gossip.py     memory-augmented multi-step gossip on stacked client models
  data.py       CIFAR-10 on device, Dirichlet(alpha) partition
  models.py     ResNet-8
  runner.py     Algorithm 1 training loop, metrics logging
scripts/
  train.py          run one configuration (or entries of a grid file)
  make_grid.py      the experiment grid of Section IV
  spectral_table.py spectral quantities of every mixing rule on the paper topology
  analyze.py        best-lr selection, time-to-accuracy tables, figures
slurm/
  run_grid.sbatch   array job, several runs share one GPU
  submit_grid.sh    generate the grid and submit it
tests/              unit tests of the spectral analysis and gossip
```

## Quick start

```bash
pip install -r requirements.txt
pytest -q tests
# MG-DFL, K = 5, Jaccard mixing, optimal beta*
python scripts/train.py --name mgdfl_k5 --mixing jaccard --K 5 --memory --lr 0.01 --rounds 600
# single-step Metropolis-Hastings baseline
python scripts/train.py --name mh --mixing metropolis_hastings --K 1 --lr 0.001 --rounds 1500
```

Each run writes `results/<name>/{config,spectral,summary}.json` and a per-round
`metrics.csv` (local-training time, consensus error before/after gossip,
average-model and per-client test accuracy, cumulative GFLOPs).

## Reproducing the paper experiments (Slurm)

```bash
bash slurm/submit_grid.sh                 # 52 runs, 3 learning rates, seed 0
python scripts/analyze.py --results results/paper --out results/paper_report
```

Setup: CIFAR-10, ResNet-8, N = 40 clients on two dense clusters (edge probability
0.8) joined by a single bridge, Dirichlet alpha = 0.5, Adam (fresh state every
round), E = 2 local epochs, batch size 128, learning rate tuned over
{1e-3, 3e-3, 1e-2} per scheme.

The time model of Section IV is `T_round = T_comp (1 + gamma K)` with
`gamma = T_comm / T_comp` per gossip exchange (`gamma = 0.01`: computation
dominated, `gamma = 0.5`: balanced), using the measured per-client local
training time as `T_comp`.

## Notes

* The memory is reset at the start of every communication phase
  (`w^{t,-1} = w^{t,0}`, `--memory_init reset`), which keeps the network
  average unchanged by gossip. With this choice MG-DFL with `K = 1` equals the
  baseline; `--memory_init carry` keeps `w^{t-1,K-1}` as memory instead.
* `scripts/spectral_table.py` reports both the asymptotic factor `rho_M^K` and
  the exact contraction of one `K`-step phase. For the closed-form `(alpha*, beta*)`
  on `I - alpha* L`, `M` has eigenvalues below -1, so a short phase that starts
  from a reset memory can amplify disagreement (contraction > 1) on the bridge
  topology even though `rho_M < 1`.
