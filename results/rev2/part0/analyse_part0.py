"""rev2 Part 0.4 and 0.10 from the per-step logs (protocol rev1, test split).

    .venv/bin/python results/rev2/part0/analyse_part0.py
Inputs: results/rev1/part0/steplogs_rev1/ (T1, all controllers) and results/rev2/part0/steplogs/<task>/
(T3, T4: all non-RL baselines; T2, T5: DA-OPT-ID-MPC and DA-OPT-MPC), written by steplog.py.

0.4  A delivery step is "settled at an unpublished price" when the auction that sets its settlement
     price (IDA3 > IDA2 > IDA1) is not the newest auction published at the decision step
     (seen_label != settle_auction). Counted over blocks (decision events, 4 steps each) with a
     traded correction |y| > 1e-6 kW, and over traded energy |y| dt; intraday revenue = id_eur.
0.10 An episode has identical actions in two tasks when x, y and the realised battery power agree
     on every step to 1e-6 kW.
Writes part0_rev2_tables.json.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
DIRS = {"T1-Nominal": ROOT / "results/rev1/part0/steplogs_rev1",
        **{t: HERE / "steplogs" / t for t in ("T2-Forecast", "T3-Gate", "T4-Ageing", "T5-Combined")}}
DT = 0.25

def load(task, controller):
    files = sorted(DIRS[task].glob(f"{controller}_rl-1_*.csv.gz"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()

out = {"0.4": {}, "0.10": {}}
for task in DIRS:
    for c in ("da-opt-id-mpc", "da-opt-mpc"):
        df = load(task, c)
        if df.empty:
            continue
        traded = df[df.y_kw.abs() > 1e-6].copy()
        traded["unpub"] = traded.seen_label != traded.settle_auction
        blocks = traded.groupby(["day", "activation_seed", "decided_at"]).unpub.any()
        n_days = df.day.nunique()
        ep = df.groupby(["day", "activation_seed"]).ngroups
        u = traded[traded.unpub]
        out["0.4"][f"{task}/{c}"] = {
            "episodes": int(ep),
            "blocks_unpublished_per_day": float(blocks.sum() / ep),
            "traded_blocks_per_day": float(len(blocks) / ep),
            "traded_energy_unpublished_kwh_per_day": float((u.y_kw.abs() * DT).sum() / ep),
            "traded_energy_kwh_per_day": float((traded.y_kw.abs() * DT).sum() / ep),
            "share_traded_energy_unpublished": float((u.y_kw.abs()).sum() / max(traded.y_kw.abs().sum(), 1e-12)),
            "id_revenue_unpublished_eur_per_day": float(u.id_eur.sum() / ep),
            "id_revenue_eur_per_day": float(df.id_eur.sum() / ep),
            "unpublished_hours": sorted({int(str(ts)[11:13]) for ts in u.timestamp.unique()}),
            "labels_when_unpublished": {f"{a}->{b}": int(n) for (a, b), n in u.groupby(["seen_label", "settle_auction"]).size().items()},
        }
keys = ["x_kw", "y_kw", "p_batt_kw"]
for c in ("da-only", "da-opt-rbc", "da-opt-rt-mpc", "da-opt-id-mpc", "da-opt-mpc"):
    base = load("T1-Nominal", c)
    for other in ("T3-Gate", "T4-Ageing"):
        o = load(other, c)
        if base.empty or o.empty:
            continue
        m = base.merge(o, on=["day", "activation_seed", "t"], suffixes=("_1", "_2"))
        same = np.ones(len(m), bool)
        for k in keys:
            same &= np.isclose(m[f"{k}_1"], m[f"{k}_2"], atol=1e-6, rtol=0)
        ep_same = pd.Series(same).groupby([m.day.to_numpy(), m.activation_seed.to_numpy()]).all()
        out["0.10"][f"{c}: T1 vs {other}"] = {"episodes": int(len(ep_same)), "identical_share": float(ep_same.mean()),
                                              "steps_compared": int(len(m))}
(HERE / "part0_rev2_tables.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
