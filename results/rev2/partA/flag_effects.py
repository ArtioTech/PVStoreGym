"""rev2 Part A report: effect of each flag on J_L, U and U_D, one flag at a time (T1, T2 test split).

    .venv/bin/python results/rev2/partA/flag_effects.py baselines --config A1 --tasks T1-Nominal T2-Forecast
    .venv/bin/python results/rev2/partA/flag_effects.py oracle --config A4
    .venv/bin/python results/rev2/partA/flag_effects.py summary

Every configuration is protocol rev1 (configs/journal_rev1.yaml) with one rev2 flag switched on
(``rev2``: all of them). Baselines (DA-ONLY = J_L, and DA-OPT-MPC) run exactly like
scripts/run_journal.py: chunks of 8 consecutive test days, each day with all 10 activation seeds, one
agent per chunk (the QP warm starts make results depend on that order). Oracles: ORACLE (U) and
ORACLE-DELIVER (U_D), one solve per (day, activation seed), the protocol's time limit and gap.
Outputs: results/rev2/partA/flags/<config>/<task>_<what>_<chunk>.csv; ``summary`` writes flag_effects.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["PVBESS_PROTOCOL"] = "configs/journal_rev1.yaml"

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from pv_bess_gym.benchmark.tasks import load_protocol, make_task_env, split_days  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "flags"
REV2_FLAGS = {
    "A1": {"d1_curtailment": True},
    "A2": {"id_settlement": "decision_time"},
    "A3": {"forecast_degradation": "past_residual"},
    "A4": {"terminal_value": "day_mean_dam"},
    "A5": {"baselines_price_degradation": True},
}
REV2_FLAGS["rev2"] = {k: v for d in REV2_FLAGS.values() for k, v in d.items()}
REV2_FLAGS["D1"] = {**REV2_FLAGS["rev2"], "d1_terminal": "value"}   # brief 2, D1: rev2 + terminal value in the D-1 plan
CHUNK = 8


def overrides(config: str, task: str) -> dict:
    if config == "rev1":
        return {}
    flags = dict(REV2_FLAGS[config])
    if "forecast_degradation" in flags:
        from pv_bess_gym.benchmark.tasks import Task, _forecast_degradation_coef
        rev2 = load_protocol(ROOT / "configs" / "journal_rev2.yaml")
        flags["forecast_degradation_coef"] = _forecast_degradation_coef(
            rev2["simulator"], float(Task.load(task).forecast_residual_scaling))
    return flags


def job_baseline(config: str, task: str, controller: str, chunk: int, days: list[int]) -> None:
    warnings.filterwarnings("ignore")
    from pv_bess_gym import build_registered_algorithm
    from pv_bess_gym.benchmark.episodes import run_episode
    path = OUT / config / f"{task}_{controller}_{chunk:03d}.csv"
    if path.exists():
        return
    proto = load_protocol()
    env = make_task_env(task, **overrides(config, task))
    agent = build_registered_algorithm(controller, env)
    rows = []
    for day in days:
        for seed in proto["episode"]["activation_seeds"]:
            row = run_episode(env, agent, day, seed, float(proto["episode"]["soc_init"]))
            rows.append({"config": config, "task": task, "controller": controller, **row})
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def job_oracle(config: str, task: str, kind: str, chunk: int, days: list[int]) -> None:
    warnings.filterwarnings("ignore")
    from pv_bess_gym.oracle import solve_oracle
    path = OUT / config / f"{task}_{kind}_{chunk:03d}.csv"
    if path.exists():
        return
    proto = load_protocol()
    env = make_task_env(task, **overrides(config, task))
    kw = dict(soc_init=float(proto["episode"]["soc_init"]), time_limit_s=float(proto["oracle"]["time_limit_s"]),
              mip_rel_gap=float(proto["oracle"]["mip_rel_gap"]))
    if kind == "oracle_deliver":
        kw.update(allow_imbalance=False, deliver_epsilon_kwh=float(proto["oracle"]["deliver_epsilon_kwh"]))
    rows = []
    for day in days:
        for seed in proto["episode"]["activation_seeds"]:
            res = solve_oracle(env, day, activation_seed=seed, **kw)
            rows.append({"config": config, "task": task, "kind": kind, "day": day, "date": env.day_date(day),
                         "activation_seed": seed, "bound": res.upper_bound_eur, "incumbent": res.objective_eur,
                         "mip_gap": res.mip_gap, "solve_seconds": res.solve_seconds,
                         **{f"b_{k}": v for k, v in res.breakdown.items()}})
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def summary() -> None:
    ref = {t: pd.read_csv(ROOT / f"results/rev1/benchmark_{t}.csv") for t in ("T1-Nominal", "T2-Forecast", "T4-Ageing")}
    keys = ["day", "activation_seed"]
    out = {}
    for cdir in sorted(p for p in OUT.iterdir() if p.is_dir()):
        config = cdir.name
        for task, r in ref.items():
            r = r[r.split == "test"]
            files = sorted(cdir.glob(f"{task}_*.csv"))
            if not files:
                continue
            df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
            entry = {}
            for controller in ("da-only", "da-opt-mpc"):
                new = df[df.controller == controller] if "controller" in df else df.iloc[0:0]
                if new.empty:
                    continue
                old = r[r.controller == controller][keys + ["profit_eur", "final_soc"]]
                m = new.merge(old, on=keys, suffixes=("", "_rev1"))
                d = (m.profit_eur - m.profit_eur_rev1)
                name = "J_L" if controller == "da-only" else "DA-OPT-MPC"
                entry[name] = {"episodes": int(len(m)), "mean_rev1": float(m.profit_eur_rev1.mean()),
                               "mean_new": float(m.profit_eur.mean()), "mean_change": float(d.mean()),
                               "max_abs_change": float(d.abs().max()),
                               "episodes_changed_gt_1ct": int((d.abs() > 0.01).sum()),
                               "final_soc_mean_new": float(m.final_soc.mean())}
                if "terminal_value_eur" in m:
                    entry[name]["terminal_value_mean"] = float(m.terminal_value_eur.mean())
            for kind, col in (("oracle", "U"), ("oracle_deliver", "U_D")):
                new = df[df.kind == kind] if "kind" in df else df.iloc[0:0]
                if new.empty or col not in r:
                    continue
                old = r[r.controller == "da-only"][keys + [col]].dropna()
                m = new.merge(old, on=keys)
                d = m.bound - m[col]
                entry[col] = {"episodes": int(len(m)), "mean_rev1": float(m[col].mean()), "mean_new": float(m.bound.mean()),
                              "mean_change": float(d.mean()), "max_abs_change": float(d.abs().max()),
                              "max_mip_gap": float(m.mip_gap.max())}
                if "b_terminal_value_eur" in m:
                    entry[col]["terminal_value_mean"] = float(m.b_terminal_value_eur.mean())
            out.setdefault(config, {})[task] = entry
    (HERE / "flag_effects.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["baselines", "oracle", "summary"])
    ap.add_argument("--config", default="rev2")
    ap.add_argument("--tasks", nargs="+", default=["T1-Nominal", "T2-Forecast"])
    ap.add_argument("--controllers", nargs="+", default=["da-only", "da-opt-mpc"])
    ap.add_argument("--kinds", nargs="+", default=["oracle", "oracle_deliver"])
    ap.add_argument("--jobs", type=int, default=12)
    args = ap.parse_args()
    if args.what == "summary":
        return summary()
    probe = make_task_env("T1-Nominal")
    days = split_days(probe, "test")
    chunks = [days[i:i + CHUNK] for i in range(0, len(days), CHUNK)]
    if args.what == "baselines":
        jobs = [delayed(job_baseline)(args.config, t, c, i, ch) for t in args.tasks for c in args.controllers
                for i, ch in enumerate(chunks)]
    else:
        # one (day) per job: oracle solves dominate and are independent
        jobs = [delayed(job_oracle)(args.config, t, k, i, [d]) for t in args.tasks for k in args.kinds
                for i, d in enumerate(days)]
    Parallel(n_jobs=args.jobs, verbose=5)(jobs)


if __name__ == "__main__":
    main()
