"""rev2 Part 0.5: does an observation at step <= k depend on realised weather after step k?

    .venv/bin/python results/rev2/part0/anticipation_check.py
For T1 (kappa = 1) and T2 (kappa = 2): two copies of the task environment. In the second, the
realised weather (GHI, air temperature, wind) of every row after step k of the delivery day is
multiplied by 1.2, and the derived series are recomputed (_precompute_signals). The DA-ONLY
actions of the unperturbed episode are replayed in both, so any difference in observations comes
from the data alone. Days: the first test day of every month Oct-Dec; k = 32, 48, 64.
Writes anticipation_check.json.
"""
import json, os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
os.environ.setdefault("PVBESS_PROTOCOL", "configs/journal.yaml")
from pv_bess_gym import build_registered_algorithm
from pv_bess_gym.benchmark.tasks import make_task_env, split_days

PHYS = ["soc", "e_kwh", "pv_act", "pv_fcst_now", "ghi_act", "temp_act", "wind_act", "dam_now", "id_now", "imb_now",
        "cap_price_up", "cap_price_dn", "act_up", "act_dn", "x", "Y", "x+Y", "id_steps_left", "block_steps_left",
        "tod_sin", "tod_cos", "progress", "r_up", "r_dn"]
FC = ["pv_fcst", "ghi_fcst", "temp_fcst", "dam", "id", "imb", "cap_up_price", "cap_dn_price", "position"]
CTX = ["pv_fcst", "dam", "id", "imb", "cap_up_price", "cap_dn_price", "tod_sin", "tod_cos"]
FACTOR = 1.2

def perturb(env, after_row):
    u = env.unwrapped; s = u.schema; df = u.df_all
    for col in (s.ghi_wm2, s.temp_air_c, s.wind_mps):
        if col and col in df.columns:
            v = df[col].to_numpy(dtype=float).copy(); v[after_row + 1:] *= FACTOR; df[col] = v
    u._precompute_signals()

def run(env, day, actions=None):
    agent = build_registered_algorithm("da-only", env) if actions is None else None
    if agent: agent.reset()
    obs, _ = env.reset(options={"day": day, "soc_init": 0.5, "activation_seed": 0})
    seen, acts, t = [obs], [], 0
    while True:
        a = agent.act(obs) if actions is None else actions[t]
        acts.append(a); obs, _, term, trunc, _ = env.step(a); t += 1
        if term or trunc: break
        seen.append(obs)
    return seen, acts

def diff_entries(o1, o2):
    out = set()
    for i in np.where(~np.isclose(o1["physical"], o2["physical"], atol=1e-6, rtol=0))[0]: out.add(f"physical.{PHYS[i]}")
    f1, f2 = o1["forecast"].reshape(-1, 9), o2["forecast"].reshape(-1, 9)
    for j in np.where((~np.isclose(f1, f2, atol=1e-6, rtol=0)).any(axis=0))[0]: out.add(f"forecast.{FC[j]}")
    c1, c2 = o1["day_ahead_context"].reshape(-1, 8), o2["day_ahead_context"].reshape(-1, 8)
    for j in np.where((~np.isclose(c1, c2, atol=1e-6, rtol=0)).any(axis=0))[0]: out.add(f"day_ahead_context.{CTX[j]}")
    return out

result = {"factor": FACTOR, "tasks": {}}
for task in ("T1-Nominal", "T2-Forecast"):
    base = make_task_env(task); days = split_days(base, "test")
    months = {}
    for d in days: months.setdefault(base.day_date(d)[:7], d)
    rows, entries = [], set()
    for d in months.values():
        seen0, acts = run(base, d)
        for k in (32, 48, 64):
            pert = make_task_env(task); pert.reset(options={"day": d, "soc_init": 0.5, "activation_seed": 0})
            perturb(pert, pert.unwrapped._i0 + k)
            seen1, _ = run(pert, d, acts)
            changed = [t for t in range(k + 1) if diff_entries(seen0[t], seen1[t])]
            e = set().union(*[diff_entries(seen0[t], seen1[t]) for t in range(k + 1)])
            entries |= e
            rows.append({"date": base.day_date(d), "k": k, "steps_le_k_with_changed_obs": len(changed),
                         "first_changed_step": changed[0] if changed else None, "entries": sorted(e)})
    result["tasks"][task] = {"kappa": float(base.unwrapped.information.pv_forecast_error_scale),
                             "cases": rows, "entries_changed_any_case": sorted(entries)}
(Path(__file__).parent / "anticipation_check.json").write_text(json.dumps(result, indent=2))
for t, r in result["tasks"].items():
    print(t, "kappa", r["kappa"], "changed entries:", r["entries_changed_any_case"])
    for c in r["cases"]: print("  ", c["date"], "k", c["k"], "steps<=k changed", c["steps_le_k_with_changed_obs"], "first", c["first_changed_step"])
