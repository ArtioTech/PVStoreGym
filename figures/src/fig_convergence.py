"""fig_convergence - rev2 R2 (C1): validation S_D of every checkpoint over 3M steps, T1-Nominal.

Selected configuration of each algorithm (R0), 5 training seeds, checkpoints every 100k steps.
Mean over training seeds with 95% CI (normal approximation, 1.96 s / sqrt(n)); thin lines are
the single seeds. The dotted vertical line marks the 1M-step budget of the benchmark runs (R1).
Points of a mean curve below the lower axis limit are drawn on the limit as downward triangles.
"""

import numpy as np
import pandas as pd

from common import COLORS, INK, LABELS, MARKERS, MUTED, RESULTS, figure, note, save, style
from pv_bess_gym.benchmark.tasks import load_protocol

RL = load_protocol()["rl"]
curves = pd.read_csv(RESULTS / "rl_training" / "curves.csv")
curves = curves[(curves.tag == "r2") & (curves.task == RL["convergence"]["task"])]
fig, axes = figure("full", 6.5 * ((curves.controller.nunique() + 1) // 2), nrows=(curves.controller.nunique() + 1) // 2,
                   ncols=2, sharex=True, squeeze=False)
notes = []
names = [c for c in ["da-opt-ppo", "da-opt-sac", "da-opt-ppol", "da-opt-daid-resppo"] if c in set(curves.controller)]
for ax, name in zip(axes.flat, names):
    wide = curves[curves.controller == name].pivot(index="steps", columns="rl_seed", values="validation_score_D")
    x = wide.index / 1e6
    m, h = wide.mean(axis=1), 1.96 * wide.std(axis=1, ddof=1) / np.sqrt(wide.shape[1])
    q1, q3 = np.nanpercentile(wide.to_numpy(), [25, 75])
    floor = min(q1 - 3.0 * (q3 - q1), float(m.max()) - 0.05)
    top = max(0.02, float(wide.max().max()) + 0.05 * (float(wide.max().max()) - floor))
    for seed in wide.columns:
        ax.plot(x, wide[seed].clip(lower=floor), color=COLORS[name], linewidth=0.5, alpha=0.45)
    ax.plot(x, m.clip(lower=floor), color=COLORS[name], marker=MARKERS[name], markersize=2.5, linewidth=1.3)
    ax.fill_between(x, (m - h).clip(lower=floor), (m + h).clip(lower=floor), color=COLORS[name], alpha=0.18, linewidth=0)
    off = m < floor
    if off.any():
        ax.scatter(x[off], np.full(off.sum(), floor), marker="v", color=COLORS[name], s=12, zorder=3, clip_on=False)
        notes.append(f"{LABELS[name]}: {int(off.sum())} mean points below the axis (lowest {m.min():.2f})")
    ax.axhline(0.0, color=INK, linewidth=0.6)
    ax.axvline(RL["total_timesteps"] / 1e6, color=MUTED, linewidth=0.7, linestyle=":")
    ax.set_ylim(floor, top)
    ax.set_title(LABELS[name], loc="left")
    ax.set_ylabel("validation S$_D$")
    style(ax, "y")
for ax in axes.flat[len(names):]:
    ax.set_visible(False)
for k, ax in enumerate(axes.flat[:len(names)]):
    if k + axes.shape[1] >= len(names):                         # lowest visible panel of its column
        ax.set_xlabel("environment steps [million]")
        ax.xaxis.set_tick_params(labelbottom=True)
if notes:
    note(fig, "Triangles on the lower edge: " + "; ".join(notes) + ".")
save(fig, "fig_convergence")
