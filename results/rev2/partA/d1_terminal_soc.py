"""Brief 2, D1: terminal SOC of the D-1 plan on every T1 test day, before (rev2) and after (D1).

    .venv/bin/python -W ignore results/rev2/partA/d1_terminal_soc.py   ->  d1_terminal_soc.json

Only the D-1 QP of the DA-OPT baselines is solved (no episode is simulated); SOC at the end
of the plan = planned stored energy at the last step / battery capacity. Initial SOC 0.5.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
import flag_effects as fe  # noqa: E402  (sets the rev1 protocol; overrides apply the rev2/D1 flags)
from pv_bess_gym.agents.day_ahead_baselines import DayAheadOptimizedDARBCAgent  # noqa: E402

out = {}
for config in ("rev2", "D1"):
    env = fe.make_task_env("T1-Nominal", **fe.overrides(config, "T1-Nominal"))
    agent = DayAheadOptimizedDARBCAgent(env)
    days = fe.split_days(env, "test", fe.load_protocol())
    socs = []
    for day in days:
        obs, _ = env.reset(options={"day": int(day), "soc_init": 0.5, "activation_seed": 0})
        agent.reset()
        res = agent._build_d1_plan(obs)
        e = np.asarray(res["energy_kwh"], dtype=float)
        socs.append(float(e[-1] / env.plant.battery.e_max_kwh))
    socs = np.array(socs)
    out[config] = {"d1_terminal": getattr(env, "d1_terminal", "target"), "n_days": int(len(days)),
                   "mean": float(socs.mean()), "median": float(np.median(socs)), "min": float(socs.min()),
                   "max": float(socs.max()), "values": dict(zip(map(int, days), map(float, socs)))}
    print(config, {k: v for k, v in out[config].items() if k != "values"})
(HERE / "d1_terminal_soc.json").write_text(json.dumps(out, indent=2))
