"""rev2 A1: largest simultaneous opposite flows in the D-1 plan, all 91 test days, U9 setting and T1 setting.

    .venv/bin/python results/rev2/partA/a1_overlap.py   -> a1_overlap.json
"""
import json, os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from pv_bess_gym import build_registered_algorithm
from pv_bess_gym.benchmark.tasks import REPO_ROOT, load_protocol, make_task_env, split_days
out = {}
for name, proto_file, kw in (("rev1_U9", "journal_rev1.yaml", dict(pv_forecast_error_scale=0.0, da_price_info="realised")),
                             ("rev2_U9", "journal_rev2.yaml", dict(pv_forecast_error_scale=0.0, da_price_info="realised")),
                             ("rev1_T1", "journal_rev1.yaml", {}), ("rev2_T1", "journal_rev2.yaml", {})):
    proto = load_protocol(REPO_ROOT / "configs" / proto_file)
    env = make_task_env("T1-Nominal", protocol=proto, **kw)
    agent = build_registered_algorithm("da-only", env, {})
    res = {"exp_imp": [], "dc": [], "ac": []}
    for d in split_days(env, "test", proto):
        agent.reset(); obs, _ = env.reset(options={"day": d, "soc_init": 0.5, "activation_seed": 0})
        agent._solve_d1_cooptimization(obs)
        h = agent._d1_cache[2]
        vals = {v.name(): v for v in agent._d1_cache[1].variables()}
        if "exp" in h:
            res["exp_imp"].append(np.minimum(h["exp"].value, h["imp"].value))
            res["dc"].append(np.minimum(h["dc_dis"].value, h["dc_ch"].value))
        res["ac"].append(np.minimum(h["p_dis"].value, h["p_ch"].value))
    out[name] = {}
    for k, v in res.items():
        if not v:
            continue
        a = np.concatenate(v)
        out[name][k] = {"max_kw": float(a.max()), "steps_gt_1e-3_kw": int((a > 1e-3).sum()),
                        "steps_gt_1e-2_kw": int((a > 1e-2).sum()), "energy_kwh": float(a.sum() * 0.25)}
    print(name, out[name])
(Path(__file__).parent / "a1_overlap.json").write_text(json.dumps(out, indent=2))
