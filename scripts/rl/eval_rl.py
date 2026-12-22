"""Score the checkpoints of an RL run on the validation split, select one, evaluate it.

Run with the Python environment of the library that trained the run
(Stable-Baselines3 runs: main environment; OmniSafe runs: OmniSafe environment).

    python scripts/rl/eval_rl.py --run-dir results/rl_training/runs/main/T1-Nominal/da-opt-ppo/lr0.0003_seed0

1. Every checkpoint is evaluated on the validation days with the selection
   activation seeds; its validation scores are the mean of ``(J - J_L) / (U - J_L)``
   (S) and, where ORACLE-DELIVER bounds exist for those episodes, of
   ``(J - J_L) / (U_D - J_L)`` (S_D).
2. The checkpoint with the highest validation score is selected; the score is
   ``rl.selection_score`` of the protocol (``S`` in rev1, ``S_D`` in rev2).
3. Final evaluation of the selected checkpoint on the test, validation and held-out
   days with all activation seeds, for the tags in ``rl.final_eval_tags``:
   ``rl.benchmark_tags`` go to ``results/<subdir>/parts/<task>/<controller>/rlseed<k>_<split>.csv``
   (the benchmark), the others to ``results/<subdir>/rl_training/eval/<tag>/...``.
   Residual policies (R4) run through :class:`ResidualPolicyAgent`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pv_bess_gym.benchmark.episodes import run_episode  # noqa: E402
from pv_bess_gym.benchmark.runinfo import run_metadata  # noqa: E402
from pv_bess_gym.benchmark.tasks import Task, load_protocol, make_task_env, results_root, split_days  # noqa: E402
from pv_bess_gym.rl.checkpoints import list_checkpoints, load_predict  # noqa: E402
from pv_bess_gym.rl.wrappers import ResidualPolicyAgent, RLPolicyAgent  # noqa: E402

PARTS = results_root() / "parts"
KEYS = ["day", "activation_seed"]


def anchors(task: Task, c_thr: float, split: str) -> pd.DataFrame:
    key = f"gate{int(task.gate_closure_minutes)}_cthr{c_thr:g}"
    oracle = pd.concat([pd.read_csv(p) for p in sorted((PARTS / "oracle" / key).glob(f"{split}_*.csv"))])
    ref = pd.concat([pd.read_csv(p) for p in sorted((PARTS / task.name / "da-only").glob(f"{split}_*.csv"))])
    out = oracle[KEYS + ["U"]].merge(ref[KEYS + ["profit_eur"]].rename(columns={"profit_eur": "J_L"}), on=KEYS)
    deliver = sorted((PARTS / "oracle_deliver" / key).glob(f"{split}_*.csv"))
    if deliver:
        od = pd.concat([pd.read_csv(p) for p in deliver])[KEYS + ["U_D"]].drop_duplicates(KEYS)
        out = out.merge(od, on=KEYS, how="left")
    else:
        out["U_D"] = np.nan
    return out


def make_agent(meta: dict, env, run_dir: Path, checkpoint: Path):
    predict = load_predict(run_dir, checkpoint, env)
    return ResidualPolicyAgent(env, predict) if meta.get("algo") == "resppo" else RLPolicyAgent(env, predict)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--c-thr", type=float, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    run_dir = args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir
    meta = json.loads((run_dir / "train.json").read_text(encoding="utf-8"))
    if (run_dir / "selection.json").exists() and not args.force:
        print(f"exists: {run_dir / 'selection.json'}")
        return
    proto = load_protocol()
    task = Task.load(meta["task"])
    c_thr = task.c_thr_eur_mwh if args.c_thr is None else args.c_thr
    env = make_task_env(task, c_thr_eur_mwh=c_thr)
    soc = float(proto["episode"]["soc_init"])
    min_range = float(proto["score"]["min_range_eur"])
    started = time.time()

    # 1. validation curve
    val = anchors(task, float(c_thr), "validation")
    val_days = split_days(env, "validation", proto)
    curve = []
    for steps, checkpoint in list_checkpoints(run_dir):
        agent = make_agent(meta, env, run_dir, checkpoint)
        rows = pd.DataFrame([run_episode(env, agent, d, s, soc) for d in val_days for s in proto["rl"]["selection_activation_seeds"]])
        rows = rows.merge(val, on=KEYS)
        valid = (rows.U - rows.J_L) >= min_range
        score = ((rows.profit_eur - rows.J_L) / (rows.U - rows.J_L))[valid]
        valid_d = rows.U_D.notna() & ((rows.U_D - rows.J_L) >= min_range)
        score_d = ((rows.profit_eur - rows.J_L) / (rows.U_D - rows.J_L))[valid_d]
        curve.append({"steps": steps, "checkpoint": checkpoint.name, "validation_score": float(score.mean()),
                      "validation_score_D": float(score_d.mean()) if len(score_d) else float("nan"),
                      "n_valid_D": int(valid_d.sum()),
                      "validation_profit_eur": float(rows.profit_eur.mean()),
                      "validation_cost_kw": float(rows.cost_kw.mean()),
                      "validation_penalties_eur": float(rows.penalties_eur.mean()) if "penalties_eur" in rows else float("nan"),
                      "validation_penalty_episodes": int((rows.penalties_eur > 0).sum()) if "penalties_eur" in rows else -1,
                      "n_episodes": int(len(rows))})
    curve = pd.DataFrame(curve)
    curve.to_csv(run_dir / "validation_curve.csv", index=False)

    # 2. selection
    rule = str(proto["rl"].get("selection_score", "S"))
    column = "validation_score_D" if rule == "S_D" else "validation_score"
    if curve[column].isna().all():
        raise SystemExit(f"{run_dir}: no {rule} on the validation split (ORACLE-DELIVER bounds missing?).")
    best = curve.loc[curve[column].idxmax()]
    selected = dict(zip(*[[c[0] for c in list_checkpoints(run_dir)], [c[1] for c in list_checkpoints(run_dir)]]))[int(best.steps)]

    # 3. final evaluation
    n_final = 0
    final_tags = list(proto["rl"].get("final_eval_tags", ["main"]))
    benchmark_tags = list(proto["rl"].get("benchmark_tags", ["main"]))
    if meta["tag"] in final_tags:
        agent = make_agent(meta, env, run_dir, selected)
        for split in ["test", "validation", "heldout"]:
            # Each split's meta records its own wall-clock time (rev1 recorded the time since
            # the start of the evaluation, so summing the three files counted it up to three times).
            started_split = time.time()
            rows = [{"task": task.name, "controller": meta["controller"], "split": split, "rl_seed": int(meta["seed"]),
                     **run_episode(env, agent, d, s, soc)}
                    for d in split_days(env, split, proto) for s in proto["episode"]["activation_seeds"]]
            base = PARTS if meta["tag"] in benchmark_tags else results_root() / "rl_training" / "eval" / meta["tag"]
            out = base / task.name / meta["controller"] / f"rlseed{meta['seed']}_{split}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(out, index=False)
            out.with_suffix(".meta.json").write_text(json.dumps(run_metadata(
                started=started_split, stage="rl-eval", task=task.name, controller=meta["controller"], split=split,
                seed={"rl_seed": meta["seed"], "activation_seeds": proto["episode"]["activation_seeds"]})), encoding="utf-8")
            n_final += len(rows)
    selection = {
        "controller": meta["controller"], "task": task.name, "seed": meta["seed"], "learning_rate": meta["learning_rate"],
        "penalty_weight": meta.get("penalty_weight"),
        "tag": meta["tag"], "selection_rule": f"highest mean validation {rule} (activation seeds "
                                              f"{proto['rl']['selection_activation_seeds']})",
        "selected_steps": int(best.steps), "selected_checkpoint": selected.name,
        "validation_score": float(best.validation_score), "validation_score_D": float(best.validation_score_D),
        "validation_cost_kw": float(best.validation_cost_kw),
        "final_episodes": n_final, "meta": run_metadata(started=started, seed=meta["seed"]),
    }
    (run_dir / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(f"{run_dir.relative_to(ROOT)}: selected {int(best.steps)} steps, validation {rule} {best[column]:.4f}")


if __name__ == "__main__":
    main()
