"""One validation day with a diverged R1 SAC policy (T1, seed 0, 1M steps): where do the penalties come from?"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pv_bess_gym import evaluate_agent
from pv_bess_gym.benchmark.tasks import load_protocol, make_task_env, split_days
from pv_bess_gym.rl.checkpoints import load_predict
from pv_bess_gym.rl.wrappers import RLPolicyAgent

run = ROOT / "results/rev2/rl_training/runs/r1/T1-Nominal/da-opt-sac/lr0.001_w1_seed0"
env = make_task_env("T1-Nominal")
day = split_days(env, "validation", load_protocol())[0]
agent = RLPolicyAgent(env, load_predict(run, run / "checkpoints/rl_model_1000000_steps.zip", env))
log = evaluate_agent(env, agent, day_indices=[day], soc_init=0.5).combined_df
print([c for c in log.columns])
cols = [c for c in log if any(k in c for k in ("penal", "violation", "shortfall", "soc", "p_batt", "id_adj", "bid"))]
print(log[cols].describe().T.round(3).to_string())
print(log[cols].iloc[::8].round(2).to_string())
print("sum penalties", log["penalties_eur"].sum())
