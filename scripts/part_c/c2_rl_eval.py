"""C2 for the RL controllers: the selected rev2 policies on hourly prices (T1, test split).

    PVBESS_PROTOCOL=configs/journal_rev2_c2.yaml .venv/bin/python -W ignore scripts/part_c/c2_rl_eval.py \
        --controllers da-opt-ppo da-opt-sac --jobs 5
    (da-opt-ppol with the OmniSafe environment; da-opt-daid-resppo with --rl-tag r4)

The policies are the ones trained and selected under the 15-minute protocol
(``results/rev2/rl_training/runs/<rl-tag>``); they are not retrained on hourly prices. Each
(controller, training seed) runs the test days with all activation seeds, exactly like the
baselines of the C2 protocol, and writes
``results/<C2 subdir>/parts/<task>/<controller>/rlseed<k>_test.csv`` next to them, so that
``run_journal.py aggregate`` and ``stats_rev2.py`` under the C2 protocol include the RL rows.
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pv_bess_gym.benchmark.episodes import run_episode  # noqa: E402
from pv_bess_gym.benchmark.runinfo import run_metadata  # noqa: E402
from pv_bess_gym.benchmark.tasks import Task, load_protocol, make_task_env, results_root, split_days  # noqa: E402

RUNS = ROOT / "results" / "rev2" / "rl_training" / "runs"


def job(task_name: str, controller: str, rl_seed: int, tag: str) -> str:
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(ROOT / "scripts" / "rl"))
    import eval_rl
    from pv_bess_gym.rl.checkpoints import list_checkpoints

    proto = load_protocol()
    out = results_root() / "parts" / task_name / controller / f"rlseed{rl_seed}_test.csv"
    if out.exists():
        return f"exists {out}"
    runs = [r for r in sorted((RUNS / tag / task_name / controller).glob(f"*_seed{rl_seed}"))
            if (r / "selection.json").exists()]
    if len(runs) != 1:
        raise SystemExit(f"{controller} seed {rl_seed}: expected one selected run, found {len(runs)}")
    run = runs[0]
    meta = json.loads((run / "train.json").read_text())
    steps = json.loads((run / "selection.json").read_text())["selected_steps"]
    started = time.time()
    task = Task.load(task_name)
    env = make_task_env(task)
    agent = eval_rl.make_agent(meta, env, run, dict(list_checkpoints(run))[int(steps)])
    soc = float(proto["episode"]["soc_init"])
    rows = [{"task": task_name, "controller": controller, "split": "test", "rl_seed": rl_seed,
             **run_episode(env, agent, int(d), int(s), soc)}
            for d in split_days(env, "test", proto) for s in proto["episode"]["activation_seeds"]]
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    out.with_suffix(".meta.json").write_text(json.dumps(run_metadata(
        started=started, stage="c2-rl-eval", task=task_name, controller=controller, split="test",
        seed={"rl_seed": rl_seed, "activation_seeds": proto["episode"]["activation_seeds"],
              "policy": str(run.relative_to(ROOT)), "selected_steps": int(steps)})))
    return f"ok {controller} r{rl_seed}: {len(rows)} episodes, {time.time() - started:.0f} s"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="T1-Nominal")
    ap.add_argument("--controllers", nargs="+", required=True)
    ap.add_argument("--rl-tag", default="r1")
    ap.add_argument("--jobs", type=int, default=5)
    args = ap.parse_args()
    proto = load_protocol()
    if int(proto.get("simulator", {}).get("price_resolution_minutes", 15)) == 15:
        print("warning: the active protocol has 15-minute prices; C2 expects configs/journal_rev2_c2.yaml")
    jobs = [delayed(job)(args.task, c, int(r), args.rl_tag) for c in args.controllers for r in proto["rl_seeds"]]
    for msg in Parallel(n_jobs=args.jobs)(jobs):
        print(msg, flush=True)


if __name__ == "__main__":
    main()
