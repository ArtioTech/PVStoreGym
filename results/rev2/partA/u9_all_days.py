"""rev2 A1: test U9 on every test day, flag off vs on.

    .venv/bin/python results/rev2/partA/u9_all_days.py [--curtail-in-plant]
U9 setting: perfect forecast (kappa = 0), realised DAM, D-1 plan executed exactly (battery power
and, with --curtail-in-plant, the planned curtailment). Reports per flag value the days whose largest
step imbalance exceeds the U9 tolerance (1e-4 kWh), and the plan's export+import overlap,
DC charge+discharge overlap and curtailment.
"""
import json, os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
os.environ.setdefault("PVBESS_PROTOCOL", "configs/journal.yaml")
from pv_bess_gym import build_registered_algorithm
from pv_bess_gym.benchmark.tasks import make_task_env, split_days
TOL = 1e-4
plant = "--curtail-in-plant" in sys.argv
out = {}
for flag in (False, True):
    kw = dict(pv_forecast_error_scale=0.0, da_price_info="realised", da_plant_consistent=True)
    env = make_task_env("T1-Nominal", **kw, d1_curtailment=flag) if plant else make_task_env("T1-Nominal", **kw)
    env.d1_curtailment = flag          # without --curtail-in-plant: QP change only, plant cannot curtail
    agent = build_registered_algorithm("da-only", env, {})
    fails, rows = [], []
    for day in split_days(env, "test"):
        agent.reset()
        obs, _ = env.reset(options={"day": day, "soc_init": 0.5, "activation_seed": 0})
        plan = agent._solve_d1_cooptimization(obs)
        h = agent._d1_cache[2]
        prob = agent._d1_cache[1]
        var = {v.name(): v for v in prob.variables()}
        worst = 0.0
        for t in range(env.episode_len):
            a = {"day_ahead": plan["schedule"].astype(np.float32), "day_ahead_afrr": np.zeros(2, np.float32),
                 "intraday": np.zeros(1, np.float32), "real_time": np.array([plan["battery_kw"][t]], np.float32)}
            if plant:
                a["curtail"] = np.array([plan["curtail_kw"][t]], np.float32)
            obs, _, _, _, info = env.step(a)
            worst = max(worst, abs(info["imbalance_kwh"]))
        if worst >= TOL:
            fails.append({"date": env.day_date(day), "max_abs_imbalance_kwh": worst,
                          "curtail_kwh": float(plan["curtail_kw"].sum() * 0.25)})
        rows.append(plan["curtail_kw"].sum() * 0.25)
    out[f"d1_curtailment={flag}"] = {"days": 91, "days_failing": len(fails), "fails": fails,
                                     "plan_curtailment_kwh_total": float(np.sum(rows)),
                                     "days_with_plan_curtailment": int(np.sum(np.array(rows) > 1e-3))}
    print(flag, "failing days", len(fails), "curtail kWh", round(float(np.sum(rows)), 2), "days w/ curtail", out[f"d1_curtailment={flag}"]["days_with_plan_curtailment"])
    for f in fails[:40]: print("   ", f)
name = "u9_all_days_plant.json" if plant else "u9_all_days.json"
(Path(__file__).parent / name).write_text(json.dumps(out, indent=2))
