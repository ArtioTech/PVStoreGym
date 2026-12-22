"""Brief 1/2, C3 (multi-day operation): the test quarter as one continuous run per activation seed.

    PVBESS_PROTOCOL=configs/journal_rev2.yaml .venv/bin/python -W ignore scripts/part_c/c3_multiday.py \
        --controllers da-only da-opt-mpc ... [--rl-tag r1] [--jobs 10]

Each (controller, activation seed[, training seed]) runs the test days in calendar order; the
initial SOC of a day is the final SOC of the previous day (``carry_soc_between_days=True``), the
first day starts at the protocol's SOC. The days are the per-day episodes of the benchmark, so
the per-day rows are directly comparable with ``results/<subdir>/benchmark_<task>.csv``.
RL controllers use the checkpoint selected in ``rl_training/runs/<rl-tag>`` (run them with the
Python environment of their library: OmniSafe for da-opt-ppol).
Output: ``results/<subdir>/part_c/c3/<task>/<controller>/aseed<k>[_rlseed<j>].csv``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pv_bess_gym.agents.registry import build_registered_algorithm  # noqa: E402
from pv_bess_gym.benchmark.episodes import run_episode  # noqa: E402
from pv_bess_gym.benchmark.runinfo import run_metadata  # noqa: E402
from pv_bess_gym.benchmark.tasks import Task, load_protocol, make_task_env, results_root, split_days  # noqa: E402

RL = {"da-opt-ppo", "da-opt-sac", "da-opt-ppol", "da-opt-daid-resppo"}


def rl_agent(env, controller: str, task: str, tag: str, rl_seed: int):
    sys.path.insert(0, str(ROOT / "scripts" / "rl"))
    import eval_rl
    from pv_bess_gym.rl.checkpoints import list_checkpoints

    runs = sorted((results_root() / "rl_training" / "runs" / tag / task / controller).glob(f"*_seed{rl_seed}"))
    runs = [r for r in runs if (r / "selection.json").exists()]
    if len(runs) != 1:
        raise SystemExit(f"{controller} seed {rl_seed}: expected one selected run, found {len(runs)}")
    run = runs[0]
    meta = json.loads((run / "train.json").read_text())
    steps = json.loads((run / "selection.json").read_text())["selected_steps"]
    checkpoint = dict(list_checkpoints(run))[int(steps)]
    return eval_rl.make_agent(meta, env, run, checkpoint)


def job(task_name: str, controller: str, aseed: int, rl_seed: int, tag: str) -> str:
    warnings.filterwarnings("ignore")
    proto = load_protocol()
    out = results_root() / "part_c" / "c3" / task_name / controller / (
        f"aseed{aseed}" + (f"_rlseed{rl_seed}" if rl_seed >= 0 else "") + ".csv")
    if out.exists():
        return f"exists {out.name}"
    started = time.time()
    task = Task.load(task_name)
    env = make_task_env(task)
    agent = rl_agent(env, controller, task_name, tag, rl_seed) if controller in RL else build_registered_algorithm(controller, env)
    soc = float(proto["episode"]["soc_init"])
    rows = []
    for day in split_days(env, "test", proto):              # calendar order
        row = run_episode(env, agent, int(day), aseed, soc)
        rows.append({"task": task_name, "controller": controller, "rl_seed": rl_seed, "soc_init": soc, **row})
        soc = float(row["final_soc"])
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    out.with_suffix(".meta.json").write_text(json.dumps(run_metadata(
        started=started, stage="c3-multiday", task=task_name, controller=controller,
        seed={"activation_seed": aseed, "rl_seed": rl_seed})))
    return f"ok {controller} a{aseed} r{rl_seed}: {time.time() - started:.0f} s"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="T1-Nominal")
    ap.add_argument("--controllers", nargs="+", required=True)
    ap.add_argument("--rl-tag", default="r1")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    proto = load_protocol()
    jobs = []
    for c in args.controllers:
        for a in proto["episode"]["activation_seeds"]:
            for r in (proto["rl_seeds"] if c in RL else [-1]):
                jobs.append(delayed(job)(args.task, c, int(a), int(r), args.rl_tag))
    for msg in Parallel(n_jobs=args.jobs)(jobs):
        print(msg, flush=True)


if __name__ == "__main__":
    main()
