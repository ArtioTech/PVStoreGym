"""Brief 2, D1: T1 test, every non-RL baseline, rev2 (SOC target) vs D1 (terminal value) -> d1_compare.json.

Runs: flag_effects.py baselines --config rev2 / --config D1 (results/rev2/partA/flags/<config>/).
Same days and activation seeds; profit includes the A4 terminal value in both.
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
K = ["day", "activation_seed"]
load = lambda c: pd.concat([pd.read_csv(f) for f in sorted((HERE / "flags" / c).glob("T1-Nominal_*.csv"))], ignore_index=True)
a, b = load("rev2"), load("D1")
a, b = a[a.kind.isna()] if "kind" in a else a, b[b.kind.isna()] if "kind" in b else b
out = {}
for c in sorted(set(b.controller)):
    m = a[a.controller == c][K + ["profit_eur", "final_soc", "terminal_value_eur", "penalties_eur"]].merge(
        b[b.controller == c][K + ["profit_eur", "final_soc", "terminal_value_eur", "penalties_eur"]], on=K, suffixes=("_before", "_after"))
    d = m.profit_eur_after - m.profit_eur_before
    out[c] = {"episodes": int(len(m)), "profit_before": float(m.profit_eur_before.mean()), "profit_after": float(m.profit_eur_after.mean()),
              "change": float(d.mean()), "episodes_better": int((d > 0.01).sum()), "episodes_worse": int((d < -0.01).sum()),
              "final_soc_before": float(m.final_soc_before.mean()), "final_soc_after": float(m.final_soc_after.mean()),
              "terminal_value_before": float(m.terminal_value_eur_before.mean()), "terminal_value_after": float(m.terminal_value_eur_after.mean()),
              "penalties_before": float(m.penalties_eur_before.mean()), "penalties_after": float(m.penalties_eur_after.mean())}
(HERE / "d1_compare.json").write_text(json.dumps(out, indent=2))
print(pd.DataFrame(out).T.round(3).to_string())
