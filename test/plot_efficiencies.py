"""Plot the estimator efficiencies written by test/estimator_refinement.jl.

Usage: python3 test/plot_efficiencies.py [results.csv] [figure.png]
"""
import sys

import matplotlib.pyplot as plt
import pandas as pd

csv_path = sys.argv[1] if len(sys.argv) > 1 else "estimator_refinement.csv"
figure_path = sys.argv[2] if len(sys.argv) > 2 else "estimator_efficiencies.png"

df = pd.read_csv(csv_path)

panels = (
    ("linear_efficiency", "Linear equilibrated flux"),
    ("pou_efficiency", "PoU-weighted equilibrated flux"),
)

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, (column, title) in zip(axes, panels):
    for degree, group in df.groupby("degree"):
        group = group.sort_values("dofs")
        ax.plot(group["dofs"], group[column], marker="o", label=f"p = {degree}")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("free DOFs")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
axes[0].set_ylabel("efficiency (estimator / reference error)")
axes[1].legend(title="degree")

fig.tight_layout()
fig.savefig(figure_path, dpi=150)
print(f"Figure written to {figure_path}")
