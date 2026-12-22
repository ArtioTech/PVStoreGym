"""fig_tasks - score per controller and task, test split: IQM with 95% CI.

Top panel: S (bound ORACLE). Bottom panel (when ORACLE-DELIVER exists for any task): S_D.
"""

import numpy as np

from common import COLORS, INK, LABELS, MARKERS, ORDER, RESULTS, TASKS, figure, plt, save, style, summary

available = [t for t in TASKS if (RESULTS / f"summary_{t}.json").exists()]
names = [c for c in ORDER if c != "da-only" and any(c in summary(t)["splits"]["test"]["controllers"] for t in available)]
has_sd = any("score_D" in e for t in available for e in summary(t)["splits"]["test"]["controllers"].values())
panels = [("score", "S (bound: ORACLE)")] + ([("score_D", "S$_D$ (bound: ORACLE-DELIVER)")] if has_sd else [])

fig, axes = figure("full", 5.2 * len(panels) + 2.8, nrows=len(panels), sharex=True, squeeze=False)
width = 0.84 / max(1, len(names))
for ax, (key, title) in zip(axes[:, 0], panels):
    for j, name in enumerate(names):
        off = (j - (len(names) - 1) / 2) * width
        for i, task in enumerate(TASKS):
            if task not in available:
                continue
            entry = summary(task)["splits"]["test"]["controllers"].get(name)
            if entry is None or key not in entry:
                continue
            q = entry[key]["iqm"]
            ax.errorbar(i + off, q["value"], yerr=[[q["value"] - q["ci95"][0]], [q["ci95"][1] - q["value"]]],
                        fmt=MARKERS[name], color=COLORS[name], markersize=3.5, elinewidth=0.8, capsize=1.2,
                        label=LABELS[name])
    ax.axhline(0.0, color=INK, linewidth=0.7)
    ax.set_xlim(-0.55, len(TASKS) - 0.45)
    ax.set_ylabel("IQM, 95% CI")
    ax.set_title(title + "   (0 = DA-ONLY, 1 = bound)", loc="left", color=INK)
    style(ax, "y")
axes[-1, 0].set_xticks(range(len(TASKS)), [t.replace("-", "\n") for t in TASKS])
handles, labels = axes[0, 0].get_legend_handles_labels()
seen = dict(zip(labels, handles))
fig.legend(seen.values(), seen.keys(), ncol=3, frameon=False, loc="outside lower center",
           handletextpad=0.3, columnspacing=1.0)
save(fig, "fig_tasks")
