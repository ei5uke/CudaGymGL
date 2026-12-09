"""Make report figures and the summary table from results/*.csv."""
import glob
import os

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..")
NAMES = ["CartPole", "Acrobot", "MountainCar"]
# Backend: (label, color, marker, linestyle). GPU solid, CPU dashed.
STYLE = {
    "cuda_kernel": ("CUDA, kernel only", "#2a78d6", "o", "-"),
    "cuda_python": ("CUDA via Gymnasium wrapper", "#1baf7a", "^", "-"),
    "cpu_omp": ("CPU OpenMP, 16 threads", "#eda100", "D", "--"),
    "cpu_serial": ("CPU serial C", "#e87ba4", "v", "--"),
    "gym_sync": ("Gymnasium sync vector", "#4a3aa7", "X", "--"),
}

df = pd.concat(pd.read_csv(f) for f in glob.glob(os.path.join(ROOT, "results", "*.csv")))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# Figure 1: throughput vs number of parallel instances
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
for env, ax in enumerate(axes):
    for b, (label, c, m, ls) in STYLE.items():
        d = df[(df.env == env) & (df.backend == b)].sort_values("N")
        if len(d):
            ax.plot(d.N, d.steps_per_sec, color=c, marker=m, ls=ls, lw=1.5, ms=4, label=label)
    ax.set(xscale="log", yscale="log", title=NAMES[env], xlabel="parallel instances N")
    ax.grid(alpha=0.3, lw=0.5)
axes[0].set_ylabel("environment steps / s")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7, columnspacing=1.0, handlelength=2.5)
fig.tight_layout(rect=(0, 0.17, 1, 1))
fig.savefig(os.path.join(ROOT, "report", "fig_throughput.pdf"))

# Figure 2: share of step time spent crossing to the host (wrapper vs kernel only, same kernel)
k = df[df.backend == "cuda_kernel"].set_index(["env", "N"]).steps_per_sec
w = df[df.backend == "cuda_python"].set_index(["env", "N"]).steps_per_sec
share = 100 * (1 - w / k)
fig, ax = plt.subplots(figsize=(3.6, 2.4))
for env, (col, m) in enumerate([("#2a78d6", "o"), ("#eb6834", "s"), ("#1baf7a", "^")]):
    ax.plot(share.loc[env].index, share.loc[env].values, color=col, marker=m, lw=1.5, ms=4, label=NAMES[env])
ax.set(xscale="log", ylim=(90, 100), xlabel="parallel instances N", ylabel="step time in transfers (%)")
ax.grid(alpha=0.3, lw=0.5)
ax.legend(frameon=False, fontsize=7.5, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "report", "fig_transfer.pdf"))

# Table: throughput at N = 10^5
big = df[df.N == 10**5].pivot(index="backend", columns="env", values="steps_per_sec")
rows = []
for b in ["cuda_kernel", "cuda_python", "cpu_omp", "cpu_serial", "gym_sync"]:
    cells = []
    for env in range(3):
        v = big.loc[b, env] if b in big.index and env in big.columns else float("nan")
        m, x = v/1e6, v/big.loc["cpu_serial", env]  # Million steps/s, speedup over serial C
        cells.append("--" if pd.isna(v) else f"{m:.0f} ({x:.1f}$\\times$)" if m >= 10 else f"{m:.2f} ({x:.1g}$\\times$)")
    rows.append(f"{STYLE[b][0]} & " + " & ".join(cells) + r" \\")
with open(os.path.join(ROOT, "report", "table.tex"), "w") as f:
    f.write("\n".join(rows) + "\n")
print(open(os.path.join(ROOT, "report", "table.tex")).read())
