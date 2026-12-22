"""rev2 A3: MAE and RMSE of every forecast series under T1 and T2 (rev1 kappa scaling vs rev2 past residual).

    .venv/bin/python results/rev2/partA/a3_forecast_errors.py  -> a3_forecast_errors.json / .md
Series: PV [kW], GHI [W/m2], air temperature [degC] per lead (short_lead, d1 = _previous_day1,
d2 = _previous_day2) as the environment builds them, against the realised values; all rows of the
split's days (night included). Calibration constants c: configs/forecast_degradation_rev2.yaml.
"""
import json, sys
from pathlib import Path
import numpy as np, yaml
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from pv_bess_gym.benchmark.tasks import REPO_ROOT, load_protocol, make_task_env, split_days
P = {n: load_protocol(REPO_ROOT / "configs" / f"journal_{n}.yaml") for n in ("rev1", "rev2")}
out, md = {"c": yaml.safe_load((REPO_ROOT / "configs/forecast_degradation_rev2.yaml").read_text())}, []
md += ["| Task | Protocol | Split | Lead | PV MAE [kW] | PV RMSE [kW] | GHI MAE [W/m²] | GHI RMSE [W/m²] | Temp MAE [°C] | Temp RMSE [°C] |",
       "|---|---|---|---|---|---|---|---|---|---|"]
for task in ("T1-Nominal", "T2-Forecast"):
    for pname, proto in P.items():
        env = make_task_env(task, protocol=proto)
        L = env.episode_len
        actual = (env._pv_act, env._ghi, env._temp)
        for split in ("train", "test"):
            rows = np.concatenate([np.arange(env.day_start_index(d), env.day_start_index(d) + L) for d in split_days(env, split, proto)])
            for lead in ("short_lead", "d1", "d2"):
                ent = {}
                for name, f, a in zip(("pv", "ghi", "temp"), env._wx[lead], actual):
                    e = (np.asarray(f) - np.asarray(a))[rows]; e = e[np.isfinite(e)]
                    ent[name] = {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2)))}
                out.setdefault(task, {}).setdefault(pname, {}).setdefault(split, {})[lead] = ent
                md.append(f"| {task} | {pname} | {split} | {lead} | {ent['pv']['mae']:.2f} | {ent['pv']['rmse']:.2f} | "
                          f"{ent['ghi']['mae']:.2f} | {ent['ghi']['rmse']:.2f} | {ent['temp']['mae']:.3f} | {ent['temp']['rmse']:.3f} |")
(Path(__file__).parent / "a3_forecast_errors.json").write_text(json.dumps(out, indent=2))
(Path(__file__).parent / "a3_forecast_errors.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
