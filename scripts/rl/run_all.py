"""Driver for the RL experiments: tuning grid, main runs, checkpoint selection (rev1 and brief 2).

rev1 (protocol rev1):
    python scripts/rl/run_all.py tune     # learning-rate grid on T1-Nominal, one seed
    python scripts/rl/run_all.py main --tasks T1-Nominal T2-Forecast T3-Gate
brief 2 (protocol rev2, rl section):
    python scripts/rl/run_all.py r0        # T1 grid: learning rate x penalty weight, 2 seeds, 1M steps
    python scripts/rl/run_all.py r1        # selected configuration, 5 seeds x 5 tasks, 1M steps (benchmark)
    python scripts/rl/run_all.py r2        # T1, 5 seeds, 3M steps, checkpoints every 100k (convergence, C1)
    python scripts/rl/run_all.py r3        # T1, 5 seeds, penalty weight 1 (reward-scale ablation)
    python scripts/rl/run_all.py r4tune    # residual PPO on DA-OPT-DAID-MPC: learning-rate grid, 2 seeds, T1
    python scripts/rl/run_all.py r4        # residual PPO, 5 seeds x 5 tasks (benchmark)

Each training and evaluation is a separate process in the Python environment
of its library (``--python`` for Stable-Baselines3, ``--python-omnisafe`` for
OmniSafe). Finished runs are skipped. The PPO-Lagrangian cost budget of a task
is the mean episode cost of DA-OPT-MPC on its validation split.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pv_bess_gym.benchmark.runinfo import run_metadata  # noqa: E402
from pv_bess_gym.benchmark.tasks import load_protocol, results_root  # noqa: E402

ALGOS = ["ppo", "sac", "ppol"]
RUNS = results_root() / "rl_training" / "runs"
TRAINING = results_root() / "rl_training"


def controller_of(algo: str) -> str:
    return "da-opt-daid-resppo" if algo == "resppo" else f"da-opt-{algo}"


def cost_budget(task: str) -> float:
    """Mean episode cost of DA-OPT-MPC on the validation split (read from the per-job files,
    so RL can start before the oracle stages have been aggregated)."""
    files = sorted((results_root() / "parts" / task / "da-opt-mpc").glob("validation_*.csv"))
    if not files:
        raise SystemExit(f"{task}: run the baselines stage first (DA-OPT-MPC validation episodes are the PPOL cost budget).")
    rows = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return float(rows.cost_kw.mean())


def default_weight(algo: str) -> float:
    return 0.0 if algo == "ppol" else 1.0          # rev1 rewards


def run_dir(tag: str, task: str, algo: str, lr: float, seed: int, w: float | None = None) -> Path:
    w = default_weight(algo) if w is None else w
    return RUNS / tag / task / controller_of(algo) / f"lr{lr:g}_w{w:g}_seed{seed}"


def train_and_eval(args, tag: str, task: str, algo: str, lr: float, seed: int, w: float | None = None,
                   total: int | None = None, every: int | None = None) -> str:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    w = default_weight(algo) if w is None else float(w)
    target = run_dir(tag, task, algo, lr, seed, w)
    if (target / "selection.json").exists():
        return f"exists: {target.relative_to(ROOT)}"
    if algo == "ppol":
        python = args.python_omnisafe
        train = [python, "-W", "ignore", "scripts/rl/train_ppol.py", "--task", task, "--seed", str(seed), "--lr", str(lr),
                 "--cost-limit", repr(cost_budget(task)), "--tag", tag, "--penalty-weight", repr(w)]
    else:
        python = args.python
        train = [python, "-W", "ignore", "scripts/rl/train_sb3.py", "--task", task, "--algo", algo, "--seed", str(seed),
                 "--lr", str(lr), "--tag", tag, "--penalty-weight", repr(w)]
    if total:
        train += ["--total-timesteps", str(int(total))]
    if every:
        train += ["--checkpoint-every", str(int(every))]
    extra = ["--c-thr", str(args.c_thr)] if args.c_thr is not None else []
    train += extra
    log = target.parent / f"{target.name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as handle:
        for command in (train, [python, "-W", "ignore", "scripts/rl/eval_rl.py", "--run-dir", str(target), *extra]):
            code = subprocess.call(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
            if code:
                return f"FAILED ({code}): {' '.join(command[3:])}"
    return f"ok: {target.relative_to(ROOT)}"


def best_cells(rows: list[dict], keys: list[str]) -> dict:
    """Mean over seeds of the best-checkpoint validation score per cell; the highest mean wins per controller."""
    df = pd.DataFrame(rows)
    cells = (df.groupby(["controller", *keys], as_index=False)
               .agg(validation_score_D_mean=("validation_score_D", "mean"),
                    validation_score_mean=("validation_score", "mean"), n_seeds=("seed", "nunique")))
    best = cells.loc[cells.groupby("controller").validation_score_D_mean.idxmax()]
    return {"cells": cells.to_dict("records"),
            "selected": {r["controller"]: {k: float(r[k]) for k in keys} for r in best.to_dict("records")}}


def collect(tag: str, task: str, jobs: list[tuple]) -> list[dict]:
    rows = []
    for job in jobs:
        algo, lr, seed, w = job[2], job[3], job[4], job[5]
        sel = json.loads((run_dir(tag, task, algo, lr, seed, w) / "selection.json").read_text())
        rows.append({"controller": controller_of(algo), "learning_rate": float(lr), "penalty_weight": float(w),
                     "seed": int(seed), "validation_score_D": sel.get("validation_score_D"),
                     "validation_score": sel["validation_score"], "selected_steps": sel["selected_steps"],
                     "validation_cost_kw": sel["validation_cost_kw"]})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["tune", "main", "r0", "r1", "r2", "r3", "r4tune", "r4"])
    parser.add_argument("--tasks", nargs="+", default=["T1-Nominal", "T2-Forecast", "T3-Gate", "T4-Ageing", "T5-Combined"])
    parser.add_argument("--algos", nargs="+", default=ALGOS)
    parser.add_argument("--python", default=str(ROOT / ".venv/bin/python"))
    parser.add_argument("--python-omnisafe", default=str(ROOT / ".venv-omnisafe/bin/python"))
    parser.add_argument("--c-thr", type=float, default=None, help="EUR/MWh, for T4/T5 until it is in the task files")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()

    proto = load_protocol()
    rl = proto["rl"]
    started = time.time()
    tuning_path = TRAINING / "tuning.json"
    residual_path = TRAINING / "tuning_residual.json"
    tune = rl["tuning"]
    t_task = tune["task"]

    def selected() -> dict:
        return json.loads(tuning_path.read_text())["selected"]

    def sel_of(algo: str) -> tuple[float, float]:
        if algo == "resppo":
            return float(json.loads(residual_path.read_text())["selected"][controller_of(algo)]["learning_rate"]), \
                   float(selected()["da-opt-ppo"]["penalty_weight"])
        c = selected()[controller_of(algo)]
        return float(c["learning_rate"]), float(c["penalty_weight"])

    if args.stage == "tune":                                   # rev1
        grid, seed = tune["learning_rate"], int(tune["seed"])
        jobs = [("tune", t_task, algo, float(lr), seed) for algo in ALGOS for lr in grid]
    elif args.stage == "main":                                 # rev1
        sel = json.loads(tuning_path.read_text())["selected_learning_rate"]
        jobs = [("main", task, algo, float(sel[f"da-opt-{algo}"]), int(seed))
                for task in args.tasks for algo in ALGOS for seed in proto["rl_seeds"]]
    elif args.stage == "r0":
        jobs = [("r0", t_task, algo, float(lr), int(seed), float(w))
                for algo in args.algos for lr in tune["learning_rate"] for w in tune["penalty_weight"] for seed in tune["seeds"]]
    elif args.stage == "r1":
        jobs = [("r1", task, algo, *sel_of(algo)[:1], int(seed), sel_of(algo)[1])
                for task in args.tasks for algo in args.algos for seed in proto["rl_seeds"]]
    elif args.stage == "r2":
        conv = rl["convergence"]
        jobs = [("r2", conv["task"], algo, sel_of(algo)[0], int(seed), sel_of(algo)[1],
                 int(conv["total_timesteps"]), int(conv["checkpoint_every"]))
                for algo in args.algos for seed in proto["rl_seeds"]]
    elif args.stage == "r3":                                   # w = 1 where the selected w differs (else R1 is R3)
        jobs = [("r3", t_task, algo, sel_of(algo)[0], int(seed), 1.0)
                for algo in args.algos if sel_of(algo)[1] != 1.0 for seed in proto["rl_seeds"]]
    elif args.stage == "r4tune":
        w = float(selected()["da-opt-ppo"]["penalty_weight"])
        jobs = [("r4tune", t_task, "resppo", float(lr), int(seed), w)
                for lr in rl["residual_tuning"]["learning_rate"] for seed in tune["seeds"]]
    else:  # r4
        lr, w = sel_of("resppo")
        jobs = [("r4", task, "resppo", lr, int(seed), w) for task in args.tasks for seed in proto["rl_seeds"]]

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for message in pool.map(lambda job: train_and_eval(args, *job), jobs):
            print(message, flush=True)

    if args.stage == "tune":                                   # rev1 summary (unchanged)
        grid, seed = tune["learning_rate"], int(tune["seed"])
        table, sel = [], {}
        for algo in ALGOS:
            best = None
            for lr in grid:
                info = json.loads((run_dir("tune", t_task, algo, float(lr), seed) / "selection.json").read_text())
                row = {"controller": f"da-opt-{algo}", "learning_rate": float(lr), "validation_score": info["validation_score"],
                       "selected_steps": info["selected_steps"], "validation_cost_kw": info["validation_cost_kw"]}
                table.append(row)
                if best is None or row["validation_score"] > best["validation_score"]:
                    best = row
            sel[f"da-opt-{algo}"] = best["learning_rate"]
        tuning_path.write_text(json.dumps({
            "grid": {"learning_rate": grid}, "task": t_task, "seed": seed, "budget_steps": rl["total_timesteps"],
            "selection_rule": "highest validation score of the best checkpoint; all other hyper-parameters at library defaults",
            "results": table, "selected_learning_rate": sel, "cost_budget_kw_per_episode": cost_budget(t_task),
            "meta": run_metadata(started=started, seed=seed),
        }, indent=2), encoding="utf-8")
    elif args.stage in ("r0", "r4tune"):
        rows = collect(args.stage, t_task, jobs)
        keys = ["learning_rate", "penalty_weight"] if args.stage == "r0" else ["learning_rate"]
        out = best_cells(rows, keys)
        path = tuning_path if args.stage == "r0" else residual_path
        previous = json.loads(path.read_text())["selected"] if path.exists() else {}
        path.write_text(json.dumps({
            "stage": args.stage, "task": t_task, "seeds": tune["seeds"], "budget_steps": rl["total_timesteps"],
            "grid": {k: (tune[k] if args.stage == "r0" else rl["residual_tuning"][k]) for k in keys},
            "selection_rule": "highest mean (over seeds) validation S_D of the best checkpoint; library defaults otherwise",
            "runs": rows, "cells": out["cells"], "selected": {**previous, **out["selected"]},
            "cost_budget_kw_per_episode": cost_budget(t_task) if "ppol" in args.algos else None,
            "meta": run_metadata(started=started),
        }, indent=2), encoding="utf-8")
        print(json.dumps(out["selected"]))
    print(f"stage {args.stage} finished in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
