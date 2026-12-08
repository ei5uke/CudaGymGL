"""Figure: PPO time to solve and parallel efficiency vs number of parallel instances (results/rl.csv).

Only N where at least 2 of 3 seeds solved are shown; values are mean +- standard error
over the solved seeds. Parallel efficiency is the strong-scaling efficiency relative to
N_REF instances: E(N) = T(N_REF) / (T(N) * N / N_REF), where T is time to solve.
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = os.path.join(os.path.dirname(__file__), "..")
N_REF = 4  # Smallest N solved by every seed in both environments

df = pd.read_csv(os.path.join(ROOT, "results", "rl.csv"))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.4), sharex=True)
for c, env in enumerate(["CartPole", "Acrobot"]):
    d = df[(df.env == env) & (df.solved == 1)].copy()
    d = d[d.groupby("N").N.transform("size") >= 2]  # At least 2 of 3 seeds solved
    t_ref = d[d.N == N_REF].wall_s.mean()
    d["eff"] = t_ref / (d.wall_s * d.N / N_REF)
    for r, (col, label) in enumerate([("wall_s", "wall-clock time to solve (s)"),
                                      ("eff", f"parallel efficiency vs N={N_REF}")]):
        g = d.groupby("N")[col]
        mean, se = g.mean(), g.std() / np.sqrt(g.size())
        ax = axes[r, c]
        ax.errorbar(mean.index, mean.values, yerr=se.values, color="#2a78d6", lw=1.5,
                    marker="o", ms=4, capsize=3, elinewidth=1)
        if r == 1:
            ax.axhline(1, color="#888888", lw=1, ls="--")
            ax.text(mean.index[-1], 1.25, "ideal", ha="right", fontsize=7.5, color="#666666")
        ax.set(xscale="log", yscale="log")
        ax.grid(alpha=0.3, lw=0.5)
        if r == 0:
            ax.set_title(env)
            plain = FuncFormatter(lambda v, _: f"{v:g}")  # 20, 30, 40 instead of 2x10^1
            ax.yaxis.set_major_formatter(plain)
            ax.yaxis.set_minor_formatter(plain)
        else:
            ax.set_xlabel("parallel instances N")
        if c == 0:
            ax.set_ylabel(label)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "report", "fig_rl.pdf"))
