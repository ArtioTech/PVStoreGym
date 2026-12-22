"""rev2 A4: T1 test profit of every rev1 controller with and without the terminal-value term.

    .venv/bin/python results/rev2/partA/a4_terminal_by_controller.py  -> a4_terminal_by_controller.json
Term per episode = 1e-3 * mean realised DAM of the day [EUR/MWh] * (final_soc - 0.5) * E_max [kWh].
A4 changes the reward only, so the rev1 trajectories (results/rev1/benchmark_T1-Nominal.csv) are the
A4 trajectories of the baselines (checked: flag_effects.json, A4 J_L change = terminal term). RL
policies were trained without the term.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from pv_bess_gym.benchmark.tasks import REPO_ROOT, load_protocol, make_task_env
env = make_task_env("T1-Nominal", protocol=load_protocol(REPO_ROOT / "configs/journal_rev1.yaml"))
L, emax = env.episode_len, env.plant.battery.e_max_kwh
df = pd.read_csv(ROOT / "results/rev1/benchmark_T1-Nominal.csv"); df = df[df.split == "test"]
lam = {d: float(np.mean(env._dam[env.day_start_index(d):env.day_start_index(d) + L])) for d in df.day.unique()}
df["terminal"] = [1e-3 * lam[d] * (s - 0.5) * emax for d, s in zip(df.day, df.final_soc)]
out = {}
for c, g in df.groupby("controller", sort=False):
    out[c] = {"episodes": int(len(g)), "profit_without_eur_day": float(g.profit_eur.mean()),
              "terminal_term_eur_day": float(g.terminal.mean()), "profit_with_eur_day": float((g.profit_eur + g.terminal).mean()),
              "final_soc_mean": float(g.final_soc.mean())}
    print(c, {k: round(v, 2) if isinstance(v, float) else v for k, v in out[c].items()})
(Path(__file__).parent / "a4_terminal_by_controller.json").write_text(json.dumps(out, indent=2))
