"""rev2 Part 0.2: residual of Battery.energy_limits_kw and activity of the final SOC clip in Battery.step.

    .venv/bin/python results/rev2/part0/battery_check.py
One year of 15-min steps (35,040) with random admissible actions, plant of the benchmark
(example_data/station_athens.json via make_task_env). 30 % of steps request exactly a power
limit (discharge or charge), the rest are uniform in the admissible range. For every step the
fixed-point residual is measured in both directions on a copy of the battery: e1 before the
clip minus e_min (full discharge) or e_max (full charge). Writes battery_check.json.
"""
import copy, json, os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
os.environ.setdefault("PVBESS_PROTOCOL", "configs/journal.yaml")
from pv_bess_gym.benchmark.tasks import make_task_env
from pv_bess_gym.models.battery import Battery

def pre_clip_e1(b: Battery, p_req: float, dt: float) -> float:
    """Battery.step up to (not including) the final np.clip; returns e1."""
    dis_lim, ch_lim = b.directional_limits_kw()
    if b.energy_limited_power:
        de, ce = b.energy_limits_kw(dt); dis_lim, ch_lim = min(dis_lim, de), min(ch_lim, ce)
    p_real = float(np.clip(p_req, -ch_lim, dis_lim))
    p_net = p_real + b.cfg.aux_kw if b.aux_drains else p_real - b.cfg.aux_kw
    e0 = b.e_kwh
    if b.energy_limited_power and p_net > 0.0:
        sd = 1.0 - b.cfg.self_discharge_per_day * (dt / 24.0)
        room = max(0.0, e0 - (b.cfg.soc_min * b.cfg.e_max_kwh) / sd)
        p_net = min(p_net, room * b.eta(p_net) / dt)
    eta = b.eta(p_net)
    e1 = e0 - p_net * dt / eta if p_net >= 0 else e0 + (-p_net) * dt * eta
    return e1 * (1.0 - b.cfg.self_discharge_per_day * (dt / 24.0))

env = make_task_env("T1-Nominal"); env.reset(seed=0); u = env.unwrapped
cfg = u.battery.cfg if hasattr(u, "battery") else None
b = Battery(copy.deepcopy(cfg), 0.5)
dt, rng = 0.25, np.random.default_rng(0)
emin, emax = cfg.soc_min * cfg.e_max_kwh, cfg.soc_max * cfg.e_max_kwh
res_dis, res_ch, clip_kwh = [], [], []
n = 365 * 96
for k in range(n):
    # fixed-point residual at both limits (on copies)
    for sign, store, bound in ((1, res_dis, emin), (-1, res_ch, emax)):
        c = copy.deepcopy(b); de, ce = c.energy_limits_kw(dt); dl, cl = c.directional_limits_kw()
        lim = de if sign > 0 else ce
        if lim < (dl if sign > 0 else cl) and lim > 0:      # energy limit is the binding one
            store.append(pre_clip_e1(c, sign * lim, dt) - bound)
    dl, cl = b.directional_limits_kw(); de, ce = b.energy_limits_kw(dt)
    dmax, cmax = min(dl, de), min(cl, ce)
    r = rng.random()
    p = dmax if r < 0.15 else (-cmax if r < 0.30 else rng.uniform(-cmax, dmax))
    e1 = pre_clip_e1(b, p, dt)
    out = b.step(p, dt)
    clip_kwh.append(out["e1_kwh"] - e1)
res_dis, res_ch, clip = np.array(res_dis), np.array(res_ch), np.array(clip_kwh)
active = np.abs(clip) > 1e-9
out = {
    "steps": n, "seed": 0, "battery": {k: getattr(cfg, k) for k in vars(cfg)},
    "fixed_point_residual_kwh": {
        "discharge_to_e_min": {"n": int(len(res_dis)), "max_abs": float(np.abs(res_dis).max()) if len(res_dis) else None},
        "charge_to_e_max": {"n": int(len(res_ch)), "max_abs": float(np.abs(res_ch).max()) if len(res_ch) else None}},
    "final_clip": {"active_steps": int(active.sum()), "share": float(active.mean()),
                   "max_abs_kwh": float(np.abs(clip).max()), "sum_abs_kwh": float(np.abs(clip).sum()),
                   "max_added_kwh": float(clip.max()), "max_removed_kwh": float(max(0.0, -clip.min()))},
}
(Path(__file__).parent / "battery_check.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
