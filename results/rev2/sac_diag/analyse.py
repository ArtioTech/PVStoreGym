"""Summarise the SAC diagnostic (run.py) next to the R1 T1 runs. Writes summary.csv, curves.csv.

    .venv/bin/python results/rev2/sac_diag/analyse.py
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
runs = [("r1_baseline", p) for p in sorted((HERE.parent / "rl_training/runs/r1/T1-Nominal/da-opt-sac").glob("*seed?"))]
runs += [(v, p) for v in ("fixed_alpha", "no_rewnorm", "both") for p in sorted((HERE / "runs" / v).glob("seed*"))]
rows, curves = [], []
for v, p in runs:
    m = json.loads((p / "train.json").read_text())
    s = json.loads((p / "selection.json").read_text())
    d = pd.read_csv(p / "sb3_log/progress.csv")
    c = pd.read_csv(p / "validation_curve.csv").sort_values("steps")
    curves.append(c.assign(variant=v, seed=m["seed"]))
    bad = c[c.validation_profit_eur < -10000]
    best = c[c.steps == s["selected_steps"]].iloc[0]
    rows.append({"variant": v, "seed": m["seed"], "checkpoints": len(c),
                 "first_below_-10000": bad.steps.min() if len(bad) else None, "n_below_-10000": len(bad),
                 "worst_profit": c.validation_profit_eur.min(), "final_profit": c.validation_profit_eur.iloc[-1],
                 "selected_steps": s["selected_steps"], "selected_profit": best.validation_profit_eur,
                 "selected_penalties": best.validation_penalties_eur,
                 "max_critic_loss": d["train/critic_loss"].max(), "final_critic_loss": d["train/critic_loss"].iloc[-1],
                 "final_ent_coef": d["train/ent_coef"].iloc[-1], "train_h": m["train_seconds"] / 3600})
df = pd.DataFrame(rows)
df.to_csv(HERE / "summary.csv", index=False)
cv = pd.concat(curves)
cv.to_csv(HERE / "curves.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 30)
print(df.to_string(index=False, float_format=lambda x: f"{x:.4g}" if abs(x) >= 1e6 else f"{x:.2f}"))
print(cv.pivot_table(index="steps", columns="variant", values="validation_profit_eur", aggfunc="median").round(1).to_string())
