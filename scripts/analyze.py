#!/usr/bin/env python
"""Aggregate a results directory into the paper's tables and figures.

* picks the best learning rate per configuration (highest best average-model accuracy);
* time-to-accuracy tables for the two cost scenarios of Section IV:
      T_round = T_comp * (1 + gamma * K),   gamma = T_comm / T_comp (per gossip exchange),
  with T_comp the measured local-training time of one client per round (median over
  all runs, so every method is timed with the same reference);
* computation cost to target = rounds * local-training FLOPs per client and round;
* plots: accuracy vs. rounds, accuracy vs. modelled time, consensus error.

Usage: python scripts/analyze.py --results results/paper --out results/paper_report
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

TARGETS = [40, 50, 55, 63]
GAMMAS = {"computation_dominated": 0.01, "balanced": 0.5}


def load(results):
    rows = []
    for d in sorted(glob.glob(os.path.join(results, "*"))):
        if not os.path.exists(os.path.join(d, "summary.json")):
            continue
        cfg = json.load(open(os.path.join(d, "config.json")))
        summ = json.load(open(os.path.join(d, "summary.json")))
        m = pd.read_csv(os.path.join(d, "metrics.csv"))
        group = cfg["name"].split(f"_{cfg['mixing']}_")[0]
        rows.append(dict(dir=d, group=group, cfg=cfg, summ=summ, metrics=m,
                         key=f"{group}|{cfg['mixing']}|K{cfg['K']}|s{cfg['seed']}"))
    return rows


def label(r):
    c = r["cfg"]
    names = {"metropolis_hastings": "Metropolis-Hastings", "max_degree": "Max-Degree",
             "jaccard": "Jaccard", "matcha": "MATCHA", "laplacian": "Laplacian I-a*L"}
    g = r["group"]
    if g == "baseline":
        return names[c["mixing"]]
    if g == "mgdfl":
        return f"MG-DFL (K={c['K']})"
    if g == "nomem":
        return f"Multi-gossip, no memory (K={c['K']})"
    return f"{g} {names[c['mixing']]} (K={c['K']})"


def rounds_to(m, target):
    a = m.dropna(subset=["avg_acc"])
    hit = a[a["avg_acc"] >= target]
    return int(hit["round"].iloc[0]) if len(hit) else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/paper")
    p.add_argument("--out", default="results/paper_report")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = load(a.results)
    if not runs:
        raise SystemExit(f"no finished runs in {a.results}")

    # ---------------- all runs + best lr per config
    allrows = []
    for r in runs:
        s, c = r["summ"], r["cfg"]
        allrows.append(dict(key=r["key"], label=label(r), lr=c["lr"], K=c["K"], memory=c["memory"],
                            memory_init=c.get("memory_init", "reset"), beta=s["spectral_beta"],
                            rho_round=s["spectral_rho_round"],
                            round_contraction=s.get("spectral_round_contraction"),
                            rounds=s["rounds_run"], best_acc=s["best_avg_acc"], final_acc=s["final_avg_acc"],
                            final_client_acc=s["final_client_acc"]))
    df = pd.DataFrame(allrows).sort_values(["key", "lr"])
    df.to_csv(os.path.join(a.out, "all_runs.csv"), index=False)
    best_idx = df.groupby("key")["best_acc"].idxmax()
    best_keys = set(zip(df.loc[best_idx, "key"], df.loc[best_idx, "lr"]))
    best = [r for r in runs if (r["key"], r["cfg"]["lr"]) in best_keys]

    t_comp = float(np.median([r["metrics"]["comp_time_s"].iloc[1:].median() / r["cfg"]["num_clients"]
                              for r in runs]))
    gflops = best[0]["summ"]["gflops_per_round_client"]

    # ---------------- time-to-accuracy tables
    md = [f"# MG-DFL results\n\nReference local-training time per client and round: "
          f"T_comp = {t_comp:.3f} s (measured, median). Local training cost: {gflops:.1f} GFLOPs "
          f"per client and round (FLOP = multiply or add; fwd+bwd = 3x fwd).\n"]
    md.append("## Best learning rate per configuration\n\n" +
              df.loc[best_idx].drop(columns=["key"]).to_markdown(index=False, floatfmt=".4g") + "\n")
    for scen, gamma in GAMMAS.items():
        rows = []
        for r in sorted(best, key=lambda r: (r["group"] != "baseline", r["group"], r["cfg"]["K"])):
            K = r["cfg"]["K"]
            row = {"Method": label(r), "lr": r["cfg"]["lr"]}
            for tg in TARGETS:
                n = rounds_to(r["metrics"], tg)
                row[f"{tg}% GFLOPs"] = "---" if n is None else f"{n * gflops:.0f}"
                row[f"{tg}% time (s)"] = "---" if n is None else f"{n * t_comp * (1 + gamma * K):.1f}"
            row["Final acc."] = f"{r['summ']['final_avg_acc']:.2f}"
            row["Best acc."] = f"{r['summ']['best_avg_acc']:.2f}"
            rows.append(row)
        tab = pd.DataFrame(rows)
        tab.to_csv(os.path.join(a.out, f"tta_{scen}.csv"), index=False)
        md.append(f"## Time to accuracy, {scen} (gamma = T_comm/T_comp = {gamma})\n\n"
                  + tab.to_markdown(index=False) + "\n")
    with open(os.path.join(a.out, "report.md"), "w") as f:
        f.write("\n".join(md))

    # ---------------- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    main_sel = [r for r in best if r["group"] in ("baseline", "mgdfl")]
    abl_sel = [r for r in best if r["group"] in ("mgdfl", "nomem", "mgdfl_carry")]

    for scen, gamma in GAMMAS.items():
        fig, ax = plt.subplots(figsize=(6, 4))
        for r in main_sel:
            m = r["metrics"].dropna(subset=["avg_acc"])
            ax.plot(m["round"] * t_comp * (1 + gamma * r["cfg"]["K"]), m["avg_acc"], label=label(r),
                    ls="-" if r["group"] == "mgdfl" else "--")
        ax.set(xlabel="Modelled wall time (s)", ylabel="Test accuracy of average model (%)",
               title=f"{scen} (gamma={gamma})")
        ax.grid(alpha=.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"acc_vs_time_{scen}.pdf"))
        fig.savefig(os.path.join(a.out, f"acc_vs_time_{scen}.png"), dpi=150)
        plt.close(fig)

    for name, sel in [("main", main_sel), ("ablation", abl_sel)]:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        for r in sel:
            m = r["metrics"]
            ma = m.dropna(subset=["avg_acc"])
            axs[0].plot(ma["round"], ma["avg_acc"], label=label(r))
            axs[1].semilogy(m["round"], m["consensus_post"].rolling(10, min_periods=1).mean(), label=label(r))
        axs[0].set(xlabel="Round", ylabel="Test accuracy (%)")
        axs[1].set(xlabel="Round", ylabel="Consensus error after gossip")
        for ax in axs:
            ax.grid(alpha=.3)
        axs[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"rounds_{name}.pdf"))
        fig.savefig(os.path.join(a.out, f"rounds_{name}.png"), dpi=150)
        plt.close(fig)
    print(open(os.path.join(a.out, "report.md")).read())


if __name__ == "__main__":
    main()
