"""fig_decomposition_T1 - mean daily profit by settlement component, T1-Nominal, test split (horizontal stacked bars)."""

import numpy as np
import pandas as pd

from common import COMPONENT_COLORS, INK, LABELS, ORDER, RESULTS, figure, plt, save, style, summary

PARTS = [("dam_eur", "DAM", 1), ("id_eur", "Intraday", 1), ("afrr_capacity_eur", "aFRR capacity", 1),
         ("afrr_activation_eur", "aFRR activation", 1), ("imbalance_eur", "Imbalance", 1),
         ("degradation_eur", "Degradation", -1), ("penalties_eur", "Penalties", -1),
         ("terminal_value_eur", "Terminal value", 1)]          # rev2 A4; zero under rev1

test = summary("T1-Nominal")["splits"]["test"]
names = [c for c in ORDER if c in test["controllers"]]
rows = [[s * test["controllers"][c]["components_eur_per_day"].get(k, 0.0) for k, _, s in PARTS] for c in names]
labels = [LABELS[c] for c in names]
oracle = pd.read_csv(RESULTS / "oracle_T1-Nominal.csv")
oracle = oracle[oracle.split == "test"]


def col(prefix: str, k: str) -> float:
    return float(oracle[f"{prefix}{k}"].mean()) if f"{prefix}{k}" in oracle.columns else 0.0


rows.append([s * col("oracle_", k) for k, _, s in PARTS]); labels.append("ORACLE")
if "oracle_D_dam_eur" in oracle.columns and oracle.oracle_D_dam_eur.notna().any():
    rows.append([s * col("oracle_D_", k) for k, _, s in PARTS]); labels.append("ORACLE-DELIVER")
table = np.array(rows)
keep = [k for k in range(len(PARTS)) if np.any(np.abs(table[:, k]) > 1e-9)]   # drop components that are zero everywhere

fig, ax = figure("full", 0.55 * len(labels) + 4.2)
y = np.arange(len(labels))[::-1]
pos, neg = np.zeros(len(labels)), np.zeros(len(labels))
for k in keep:
    _, name, _ = PARTS[k]
    v = table[:, k]
    ax.barh(y, v, 0.66, left=np.where(v >= 0, pos, neg), color=COMPONENT_COLORS[name], edgecolor="white",
            linewidth=0.5, label=name)
    pos, neg = pos + np.clip(v, 0, None), neg + np.clip(v, None, 0)
ax.scatter(table.sum(axis=1), y, marker="D", s=14, color=INK, zorder=3, label="Net profit")
ax.axvline(0.0, color=INK, linewidth=0.6)
ax.set_yticks(y, labels)
ax.set_xlabel("EUR per day (costs negative), mean over test episodes")
style(ax, "x")
fig.legend(*ax.get_legend_handles_labels(), ncol=4, frameon=False, loc="outside lower center",
           handletextpad=0.4, columnspacing=1.0)
save(fig, "fig_decomposition_T1")
