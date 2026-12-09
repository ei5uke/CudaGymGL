"""Figure + table from results/rl.csv: PPO time to solve, speedup, and where the
training time goes, vs number of parallel instances.

Only N where at least 2 of 3 seeds solved are shown; values are mean +- standard error
over the solved seeds. Speedup is S(N) = T(N_REF) / T(N), where T is time to solve;
ideal (linear) speedup is N / N_REF.
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = os.path.join(os.path.dirname(__file__), "..")
ENVS = ["CartPole", "Acrobot", "MountainCar"]

df = pd.read_csv(os.path.join(ROOT, "results", "rl.csv"))
ok = df[df.solved == 1]
ok = ok[ok.groupby(["env", "N"]).N.transform("size") >= 2]  # At least 2 of 3 seeds solved
# Reference: smallest N that every seed solved in every environment
full = df.groupby(["env", "N"]).solved.sum().unstack(0)
N_REF = int(full[(full == 3).all(axis=1)].index.min())
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True)
for c, env in enumerate(ENVS):
    d = ok[ok.env == env].copy()
    d["speedup"] = d[d.N == N_REF].wall_s.mean() / d.wall_s
    for r, (col, label) in enumerate([("wall_s", "wall-clock time to solve (s)"),
                                      ("speedup", f"speedup vs N={N_REF}")]):
        g = d.groupby("N")[col]
        mean, se = g.mean(), g.std() / np.sqrt(g.size())
        ax = axes[r, c]
        ax.errorbar(mean.index, mean.values, yerr=se.values, color="#2a78d6", lw=1.5,
                    marker="o", ms=4, capsize=3, elinewidth=1)
        if r == 1:
            xs = mean.index[mean.index >= N_REF]
            ax.plot(xs, xs / N_REF, color="#888888", lw=1, ls="--", label="ideal (linear)")
            ax.legend(frameon=False, fontsize=7.5, loc="upper left")
        ax.set(xscale="log", yscale="log")
        ax.grid(alpha=0.3, lw=0.5)
        if r == 0:
            ax.set_title(env)
            plain = FuncFormatter(lambda v, _: f"{v:g}")  # 20, 30, 40 instead of 2x10^1
            some = FuncFormatter(lambda v, _: f"{v:g}" if f"{v:g}"[0] in "235" else "")  # Fewer minor labels
            ax.yaxis.set_major_formatter(plain)
            ax.yaxis.set_minor_formatter(some)
        else:
            ax.set_xlabel("parallel instances N")
        if c == 0:
            ax.set_ylabel(label)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "report", "fig_rl.pdf"))

# Table: where training time goes (mean over solved seeds), steps/s and updates to solve
rows = []
for env in ENVS:
    for n in [16, 256, 4096]:
        d = ok[(ok.env == env) & (ok.N == n)]
        if not len(d):
            continue
        sim, pol, upd = (100 * (d[c] / d.wall_s).mean() for c in ["sim_s", "policy_s", "update_s"])
        sps = (d.env_steps / d.wall_s).mean()
        updates = (d.env_steps / (32 * n)).mean()
        ms = (1e3 * d.wall_s / (d.env_steps / (32 * n))).mean()  # Wall time per PPO iteration
        rows.append(f"{env} & {n:,} & {sim:.0f}\\% & {pol:.0f}\\% & {upd:.0f}\\% & "
                    f"{sps/1e6:.2f} & {updates:.0f} & {ms:.0f} \\\\")
with open(os.path.join(ROOT, "report", "table_rl.tex"), "w") as f:
    f.write("\n".join(rows).replace(",", "{,}") + "\n")
print("N_REF =", N_REF)
print("\n".join(rows))
print(df.groupby(["env", "N"]).solved.sum().unstack(0))
