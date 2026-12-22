"""rev2 Part A: with configs/journal_rev1.yaml (every rev2 flag off) the code must reproduce results/rev1.

    PVBESS_PROTOCOL=configs/journal_rev1.yaml .venv/bin/python results/rev2/partA/rev1_regression.py --jobs 12
Re-runs every non-RL baseline on every test day of every task, activation seed 0, and compares the
episode profit with results/rev1/benchmark_<task>.csv. Writes rev1_regression.json.
"""
import argparse, json, os, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from joblib import Parallel, delayed
from pv_bess_gym.benchmark.tasks import TASK_NAMES, Task, load_protocol, make_task_env, split_days

def job(task, controller, days):
    warnings.filterwarnings("ignore")
    from pv_bess_gym import build_registered_algorithm
    from pv_bess_gym.benchmark.episodes import run_episode
    env = make_task_env(task)
    agent = build_registered_algorithm(controller, env, {})
    return [(task, controller, d, run_episode(env, agent, d, 0, 0.5)["profit_eur"]) for d in days]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=12); args = ap.parse_args()
    proto = load_protocol()
    assert proto["results_subdir"] == "rev1", "run with PVBESS_PROTOCOL=configs/journal_rev1.yaml"
    env = make_task_env("T1-Nominal"); days = split_days(env, "test")
    chunks = [days[i::4] for i in range(4)]
    res = Parallel(n_jobs=args.jobs, verbose=2)(delayed(job)(t, c, ch) for t in TASK_NAMES for c in proto["baselines"] for ch in chunks)
    df = pd.DataFrame([r for part in res for r in part], columns=["task", "controller", "day", "profit_new"])
    out = {}
    for t, g in df.groupby("task"):
        ref = pd.read_csv(ROOT / f"results/rev1/benchmark_{t}.csv")
        ref = ref[(ref.split == "test") & (ref.activation_seed == 0)][["controller", "day", "profit_eur"]]
        m = g.merge(ref, on=["controller", "day"])
        out[t] = {"episodes": int(len(m)), "max_abs_diff_eur": float((m.profit_new - m.profit_eur).abs().max())}
        print(t, out[t])
    (Path(__file__).parent / "rev1_regression.json").write_text(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
