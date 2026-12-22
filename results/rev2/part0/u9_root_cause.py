"""rev2 Part 0.3: why the D-1 QP plans simultaneous import and export (test U9 = R4 in tests/test_realism_v3.py).

    .venv/bin/python results/rev2/part0/u9_root_cause.py
(1) 2025-11-16 in the U9 test setting (perfect forecast, realised DAM prices): per-step plan, steps 40-59.
(2) All 91 test days, in the U9 setting and in the T1 benchmark setting: steps with simultaneous
    export and import, and with simultaneous charge and discharge (AC and DC side), and the energy.
Variables are recorded in creation order by wrapping cvxpy.Variable while the QP is built.
Writes u9_root_cause.json.
"""
import json, os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
os.environ.setdefault("PVBESS_PROTOCOL", "configs/journal.yaml")
import pv_bess_gym.agents.day_ahead_baselines as dab
from pv_bess_gym import build_registered_algorithm
from pv_bess_gym.benchmark.tasks import make_task_env, split_days

NAMES = ["schedule", "cap_up", "cap_down", "p_dis", "p_ch", "imbalance_abs", "energy",
         "dc_dis", "dc_ch", "aux_unserved", "exp_kw", "imp_kw"]   # creation order in _d1_problem (consistent)

def recording_agent(env):
    created = []
    real = dab.cp.Variable
    def rec(*a, **k):
        v = real(*a, **k); created.append(v); return v
    agent = build_registered_algorithm("da-only", env, {})
    dab.cp.Variable = rec
    try:
        agent._d1_problem(env.episode_len)
    finally:
        dab.cp.Variable = real
    assert len(created) == len(NAMES), len(created)
    handles = agent._d1_cache[2]
    params = {k: handles[k] for k in ("pv", "dam")}
    return agent, dict(zip(NAMES, created)), params

def plan(env, agent, var, par, day):
    agent.reset()
    obs, _ = env.reset(options={"day": day, "soc_init": 0.5, "activation_seed": 0})
    p = agent._solve_d1_cooptimization(obs)
    assert p is not None
    get = lambda v: np.asarray(v.value, dtype=float)
    return {**{k: get(v) for k, v in var.items() if k not in ("cap_up", "cap_down")},
            "pv_fcst": np.asarray(par["pv"].value, float), "dam_price": np.asarray(par["dam"].value, float),
            "cap_up": float(var["cap_up"].value), "cap_down": float(var["cap_down"].value)}

TOL = 1e-3   # kW
out = {"tolerance_kw": TOL}
settings = {"u9_test": dict(pv_forecast_error_scale=0.0, da_price_info="realised", da_plant_consistent=True),
            "t1_benchmark": {}}
for name, kw in settings.items():
    env = make_task_env("T1-Nominal", **kw)
    agent, var, par = recording_agent(env)
    days = split_days(env, "test")
    if name == "u9_test":
        dates = [env.day_date(d) for d in range(env.num_days)]
        d = dates.index("2025-11-16")
        p = plan(env, agent, var, par, d)
        rows = []
        for t in range(40, 60):
            rows.append({"step": t, "time": f"{t // 4:02d}:{15 * (t % 4):02d}",
                         **{k: round(float(p[k][t]), 4) for k in ("pv_fcst", "dam_price", "schedule", "p_ch", "p_dis",
                                                                  "dc_ch", "dc_dis", "exp_kw", "imp_kw")},
                         "energy_kwh": round(float(p["energy"][t + 1]), 3)})
        out["2025-11-16"] = {"export_cap_kw": float(env.plant.grid.export_cap_kw), "import_cap_kw": float(env.plant.grid.import_cap_kw),
                             "e_max_kwh": float(env.plant.battery.e_max_kwh) * float(env.plant.battery.soc_max),
                             "cap_up_kw": p["cap_up"], "cap_down_kw": p["cap_down"], "steps": rows}
    stats = {"days": len(days), "exp_and_imp": [0, 0.0], "ch_and_dis_ac": [0, 0.0], "ch_and_dis_dc": [0, 0.0],
             "days_with_exp_and_imp": [], "price_at_exp_and_imp": []}
    for d in days:
        p = plan(env, agent, var, par, d)
        both = (p["exp_kw"] > TOL) & (p["imp_kw"] > TOL)
        stats["exp_and_imp"][0] += int(both.sum()); stats["exp_and_imp"][1] += float(np.minimum(p["exp_kw"], p["imp_kw"])[both].sum() * 0.25)
        if both.any():
            stats["days_with_exp_and_imp"].append(env.day_date(d)); stats["price_at_exp_and_imp"] += p["dam_price"][both].round(2).tolist()
        for key, a, b in (("ch_and_dis_ac", "p_ch", "p_dis"), ("ch_and_dis_dc", "dc_ch", "dc_dis")):
            m = (p[a] > TOL) & (p[b] > TOL)
            stats[key][0] += int(m.sum()); stats[key][1] += float(np.minimum(p[a], p[b])[m].sum() * 0.25)
    for key in ("exp_and_imp", "ch_and_dis_ac", "ch_and_dis_dc"):
        stats[key] = {"steps": stats[key][0], "overlap_energy_kwh": round(stats[key][1], 4)}
    out[name] = stats
(Path(__file__).parent / "u9_root_cause.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1)[:6000])

# (3) detail: steps with simultaneous DC charge/discharge, and the price split of export+import pairs (U9 setting)
env = make_task_env("T1-Nominal", **settings["u9_test"]); agent, var, par = recording_agent(env)
dc_rows, pair_price = [], {"price<0": [0, 0.0], "0<=price<1": [0, 0.0], "price>=1": [0, 0.0]}
for d in split_days(env, "test"):
    p = plan(env, agent, var, par, d)
    m = (p["dc_ch"] > TOL) & (p["dc_dis"] > TOL)
    for t in np.where(m)[0]:
        dc_rows.append({"date": env.day_date(d), "step": int(t), "dam_price": round(float(p["dam_price"][t]), 2),
                        "pv_fcst": round(float(p["pv_fcst"][t]), 1), "dc_ch": round(float(p["dc_ch"][t]), 1), "dc_dis": round(float(p["dc_dis"][t]), 1),
                        "p_ch": round(float(p["p_ch"][t]), 1), "exp_kw": round(float(p["exp_kw"][t]), 1), "energy_kwh": round(float(p["energy"][t + 1]), 1)})
    both = (p["exp_kw"] > TOL) & (p["imp_kw"] > TOL)
    for t in np.where(both)[0]:
        pr = p["dam_price"][t]; key = "price<0" if pr < 0 else ("0<=price<1" if pr < 1 else "price>=1")
        pair_price[key][0] += 1; pair_price[key][1] += float(min(p["exp_kw"][t], p["imp_kw"][t]) * 0.25)
out["u9_test_dc_overlap_steps"] = dc_rows
out["u9_test_exp_imp_pairs_by_price"] = {k: {"steps": v[0], "overlap_kwh": round(v[1], 3)} for k, v in pair_price.items()}
(Path(__file__).parent / "u9_root_cause.json").write_text(json.dumps(out, indent=2))
print(json.dumps({"dc": dc_rows, "pairs": out["u9_test_exp_imp_pairs_by_price"]}, indent=0))
