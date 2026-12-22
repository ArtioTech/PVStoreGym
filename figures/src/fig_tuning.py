"""fig_tuning - rev2 R0: tuning grid on T1-Nominal (validation split, 2 training seeds per cell).

One heatmap per algorithm: learning rate x penalty weight w (the share of the penalty kept in the
training reward); cell value = mean over seeds of the validation S_D of the best checkpoint, the
selection rule of R0. The selected cell is framed. Values are printed in the cells; the colour
scale is clipped at the 25th percentile minus 3 IQR of all cells (a note names the clipped cells).
"""

import json

import numpy as np
import pandas as pd

from common import INK, LABELS, RESULTS, figure, note, save

tuning = json.loads((RESULTS / "rl_training" / "tuning.json").read_text())
cells = pd.DataFrame(tuning["cells"])
names = [c for c in ["da-opt-ppo", "da-opt-sac", "da-opt-ppol"] if c in set(cells.controller)]
lrs = sorted(tuning["grid"]["learning_rate"])
ws = sorted(tuning["grid"]["penalty_weight"], reverse=True)
fig, axes = figure("full", 5.6, ncols=len(names), squeeze=False)
v = cells.validation_score_D_mean
q1, q3 = np.percentile(v, [25, 75])
vmin, vmax = max(float(v.min()), q1 - 3.0 * (q3 - q1)), float(v.max())
clipped = cells[v < vmin]
for ax, name in zip(axes[0], names):
    grid = cells[cells.controller == name].pivot(index="penalty_weight", columns="learning_rate",
                                                 values="validation_score_D_mean").reindex(index=ws, columns=lrs)
    im = ax.imshow(grid.to_numpy(), cmap="cividis", vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(len(ws)):
        for j in range(len(lrs)):
            v = grid.iat[i, j]
            ax.text(j, i, "–" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if (v - vmin) < 0.5 * (vmax - vmin) else INK)
    sel = tuning["selected"][name]
    i, j = ws.index(sel["penalty_weight"]), lrs.index(sel["learning_rate"])
    ax.add_patch(__import__("matplotlib").patches.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#CC3311", linewidth=1.6))
    ax.set_xticks(range(len(lrs)), [f"{v:g}" for v in lrs])
    ax.set_yticks(range(len(ws)), [f"{v:g}" for v in ws])
    ax.set_xlabel("learning rate")
    ax.set_title(LABELS[name], loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
axes[0][0].set_ylabel("penalty weight w")
fig.colorbar(im, ax=axes[0].tolist(), label="mean validation S$_D$", shrink=0.9)
if len(clipped):
    note(fig, "Colour clipped at %.2f: " % vmin + "; ".join(
        f"{LABELS[r.controller]} lr {r.learning_rate:g}, w {r.penalty_weight:g}" for r in clipped.itertuples()) + ".")
save(fig, "fig_tuning")
