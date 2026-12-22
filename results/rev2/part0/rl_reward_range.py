"""rev2 Part 0.9: reward the RL agents see in training, T1-Nominal, protocol rev1.

    .venv/bin/python results/rev2/part0/rl_reward_range.py --algos da-opt-ppo da-opt-sac --jobs 12
    .venv-omnisafe/bin/python results/rev2/part0/rl_reward_range.py --algos da-opt-ppol --jobs 12
(1) Episode returns logged by Monitor during training (all 5 seeds of T1; SB3 only, OmniSafe has no
    Monitor file): the wrapper reward, i.e. step profit / reward_scale summed over an episode.
(2) Per-step profit and penalties over the training split: every saved checkpoint (every 30,000
    steps) of every T1 seed, replayed on every 7th training day with training activation seed 1000.
    This is the reward range of the policies the run passed through, not a log of training itself.
Writes rl_reward_range_<algo>.json.
"""
import argparse, json, os, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
os.environ.setdefault("PVBESS_PROTOCOL", "configs/journal.yaml")
from joblib import Parallel, delayed
from pv_bess_gym.benchmark.tasks import make_task_env, results_root, split_days
HERE = Path(__file__).parent
TASK = "T1-Nominal"

def runs(algo):
    base = results_root() / "rl_training" / "runs" / "main" / TASK / algo
    return sorted(p for p in base.glob("lr*_seed*") if p.is_dir())

def job(run_dir, step, ckpt):
    warnings.filterwarnings("ignore")
    import torch; torch.set_num_threads(1)
    from pv_bess_gym.rl.checkpoints import load_predict
    from pv_bess_gym.rl.wrappers import RLPolicyAgent
    env = make_task_env(TASK)
    agent = RLPolicyAgent(env, load_predict(run_dir, ckpt, env))
    profit, pen = [], []
    for d in split_days(env, "train")[::7]:
        agent.reset(); obs, _ = env.reset(options={"day": d, "soc_init": 0.5, "activation_seed": 1000})
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(agent.act(obs)); done = term or trunc
            profit.append(r); pen.append(info["penalties_eur"])
    return np.array(profit), np.array(pen)

def stats(x):
    return {"n": int(len(x)), "min": float(x.min()), "p01": float(np.quantile(x, 0.01)), "median": float(np.median(x)),
            "p99": float(np.quantile(x, 0.99)), "max": float(x.max())}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--algos", nargs="+"); ap.add_argument("--jobs", type=int, default=12)
    args = ap.parse_args()
    from pv_bess_gym.rl.checkpoints import list_checkpoints
    for algo in args.algos:
        out = {"task": TASK, "algo": algo, "reward_scale": 10.0}
        mons = [r / "monitor.monitor.csv" for r in runs(algo) if (r / "monitor.monitor.csv").exists()]
        if mons:
            ep = pd.concat([pd.read_csv(m, skiprows=1) for m in mons])
            out["monitor_episode_return"] = {**stats(ep.r.to_numpy()), "unit": "EUR / reward_scale per episode"}
        units = [(r, s, c) for r in runs(algo) for s, c in list_checkpoints(r)]
        res = Parallel(n_jobs=args.jobs, verbose=2)(delayed(job)(r, s, c) for r, s, c in units)
        profit = np.concatenate([p for p, _ in res]); pen = np.concatenate([q for _, q in res])
        out["replay"] = {"checkpoints": len(units), "days_per_checkpoint": len(split_days(make_task_env(TASK), "train")[::7]),
                         "step_profit_eur": stats(profit), "step_reward_sb3_or_ppol": stats(profit / 10.0 if algo != "da-opt-ppol" else (profit + pen) / 10.0),
                         "penalty_steps": int((pen > 1e-9).sum()), "penalty_step_share": float((pen > 1e-9).mean()),
                         "step_penalty_eur_when_positive": stats(pen[pen > 1e-9]) if (pen > 1e-9).any() else None}
        (HERE / f"rl_reward_range_{algo}.json").write_text(json.dumps(out, indent=2))
        print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
