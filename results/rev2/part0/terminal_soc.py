"""rev2 Part 0.7: terminal state, T1-Nominal test, protocol rev1.

    .venv/bin/python results/rev2/part0/terminal_soc.py --jobs 12
(a) final SOC per controller from results/rev1/benchmark_T1-Nominal.csv (910 episodes; RL 4,550);
(b) the terminal SOC planned by the D-1 QP on each test day, the value of its terminal term and
    its marginal value at the planned end point [EUR/MWh], against the DAM price the plan sees
    in the last 4 hours;
(c) final SOC of ORACLE and ORACLE-DELIVER (activation seed 0, 91 test days; re-solved with the
    protocol's time limit and gap; bounds checked against results/rev1/oracle_T1-Nominal.csv).
Writes terminal_soc.json and terminal_soc_oracles.csv.
"""
import argparse, json, os, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
os.environ.setdefault("PVBESS_PROTOCOL", "configs/journal.yaml")
from joblib import Parallel, delayed
from pv_bess_gym import build_registered_algorithm
from pv_bess_gym.benchmark.tasks import Task, load_protocol, make_task_env, split_days
HERE = Path(__file__).parent

def q(s):
    s = pd.Series(s, dtype=float)
    return {"n": int(len(s)), "mean": float(s.mean()), "p05": float(s.quantile(0.05)), "p25": float(s.quantile(0.25)),
            "median": float(s.median()), "p75": float(s.quantile(0.75)), "p95": float(s.quantile(0.95)),
            "share_le_0.06": float((s <= 0.06).mean())}

def oracle_job(kind, day):
    warnings.filterwarnings("ignore")
    from pv_bess_gym.oracle import solve_oracle
    proto = load_protocol(); task = Task.load("T1-Nominal")
    env = make_task_env(task, c_thr_eur_mwh=task.c_thr_eur_mwh)
    kw = dict(soc_init=float(proto["episode"]["soc_init"]), activation_seed=0,
              time_limit_s=float(proto["oracle"]["time_limit_s"]), mip_rel_gap=float(proto["oracle"]["mip_rel_gap"]))
    if kind == "ORACLE-DELIVER":
        kw.update(allow_imbalance=False, deliver_epsilon_kwh=float(proto["oracle"]["deliver_epsilon_kwh"]))
    r = solve_oracle(env, day, **kw)
    return {"kind": kind, "day": day, "date": env.day_date(day), "bound": r.upper_bound_eur, "mip_gap": r.mip_gap,
            "final_soc": float(np.asarray(r.plan["soc"]).reshape(-1)[-1]), "solve_seconds": r.solve_seconds}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=12); args = ap.parse_args()
    out = {}
    b = pd.read_csv(ROOT / "results/rev1/benchmark_T1-Nominal.csv"); b = b[b.split == "test"]
    out["final_soc_by_controller"] = {c: q(g.final_soc) for c, g in b.groupby("controller")}
    # (b) D-1 plan
    env = make_task_env("T1-Nominal"); agent = build_registered_algorithm("da-only", env)
    cfg, bat = agent.config, env.plant.battery
    rows = []
    for d in split_days(env, "test"):
        agent.reset(); obs, _ = env.reset(options={"day": d, "soc_init": 0.5, "activation_seed": 0})
        plan = agent._solve_d1_cooptimization(obs)
        prob, h = agent._d1_cache[1], agent._d1_cache[2]
        e = np.asarray([v for v in prob.variables() if v.shape == (env.episode_len + 1,)][0].value, float)
        e_n, target = e[-1], cfg.terminal_soc_target * bat.e_max_kwh
        dam = np.asarray(h["dam"].value, float)
        rows.append({"date": env.day_date(d), "planned_final_soc": e_n / bat.e_max_kwh,
                     "terminal_term_eur": cfg.terminal_soc_weight * ((e_n - target) / bat.e_max_kwh) ** 2,
                     "marginal_terminal_value_eur_mwh": 1000.0 * 2 * cfg.terminal_soc_weight * (target - e_n) / bat.e_max_kwh ** 2,
                     "mean_dam_fcst_last4h": float(dam[-16:].mean()), "max_dam_fcst_last4h": float(dam[-16:].max())})
    p = pd.DataFrame(rows)
    out["d1_plan"] = {"terminal_soc_target": cfg.terminal_soc_target, "terminal_soc_weight_eur": cfg.terminal_soc_weight,
                      "planned_final_soc": q(p.planned_final_soc), "terminal_term_eur_mean": float(p.terminal_term_eur.mean()),
                      "marginal_terminal_value_eur_mwh": q(p.marginal_terminal_value_eur_mwh),
                      "mean_dam_fcst_last4h": q(p.mean_dam_fcst_last4h),
                      "share_days_marginal_value_below_mean_dam_last4h": float((p.marginal_terminal_value_eur_mwh < p.mean_dam_fcst_last4h).mean())}
    # (c) oracles
    days = split_days(env, "test")
    res = Parallel(n_jobs=args.jobs, verbose=5)(delayed(oracle_job)(k, d) for k in ("ORACLE", "ORACLE-DELIVER") for d in days)
    o = pd.DataFrame(res); o.to_csv(HERE / "terminal_soc_oracles.csv", index=False)
    ref = pd.read_csv(ROOT / "results/rev1/oracle_T1-Nominal.csv"); ref = ref[(ref.split == "test") & (ref.activation_seed == 0)]
    for k, col in (("ORACLE", "U"), ("ORACLE-DELIVER", "U_D")):
        g = o[o.kind == k].merge(ref[["day", col]], on="day")
        out[k] = {"final_soc": q(g.final_soc), "max_abs_bound_vs_rev1_eur": float((g.bound - g[col]).abs().max()),
                  "max_mip_gap": float(g.mip_gap.max())}
    (HERE / "terminal_soc.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "final_soc_by_controller"}, indent=1))
    print(pd.DataFrame(out["final_soc_by_controller"]).T[["n", "mean", "median", "p05", "p95", "share_le_0.06"]].round(3))

if __name__ == "__main__":
    main()
