"""SAC divergence diagnostics from the saved R1 training logs (no new training).

    .venv/bin/python results/rev2/sac_diagnostics.py

Per run: critic loss, entropy coefficient and actor loss near fixed steps; the first logged step at
which each passes a threshold; and the first checkpoint with validation profit < -10,000 EUR/day.
Writes results/rev2/sac_diagnostics.{csv,json}.
"""
import json
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parent
rows = []
for run in sorted((R / "rl_training/runs/r1").glob("*/da-opt-sac/*/")):
    if not (run / "train.json").exists():
        continue
    meta = json.loads((run / "train.json").read_text())
    d = pd.read_csv(run / "sb3_log/progress.csv").sort_values("time/total_timesteps")
    step = d["time/total_timesteps"]
    val = pd.read_csv(run / "validation_curve.csv")
    first = lambda mask, s: int(s[mask].min()) if mask.any() else None
    row = {"task": meta["task"], "seed": meta["seed"],
           "first_critic_loss_gt_1": first(d["train/critic_loss"] > 1, step),
           "first_ent_coef_gt_1": first(d["train/ent_coef"] > 1, step),
           "first_validation_below_-10000": first(val.validation_profit_eur < -10000, val.steps),
           "selected_steps": json.loads((run / "selection.json").read_text())["selected_steps"]}
    for at in (50_000, 100_000, 200_000, 500_000, 1_000_000):
        i = (step - at).abs().idxmin()
        row[f"critic_loss_{at}"], row[f"ent_coef_{at}"] = d.loc[i, "train/critic_loss"], d.loc[i, "train/ent_coef"]
    rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(R / "sac_diagnostics.csv", index=False)
num = [c for c in df if c.startswith(("critic_loss", "ent_coef"))]
out = {"runs": len(df), "quantiles": {c: {"min": float(df[c].min()), "median": float(df[c].median()), "max": float(df[c].max())} for c in num},
       "first_steps": {c: {"n": int(df[c].notna().sum()), "min": float(df[c].min()), "median": float(df[c].median()), "max": float(df[c].max())}
                       for c in df if c.startswith("first_")}}
(R / "sac_diagnostics.json").write_text(json.dumps(out, indent=2))
print(df.iloc[:, :6].to_string(index=False)); print(json.dumps(out, indent=1))
