"""Controlled SAC diagnostic on T1-Nominal (requested 18 Dec 2026). NOT a benchmark result.

Question: what drives the numerical divergence of SAC in the R1 runs? Same environment, wrapper, seeds,
learning rate (1e-3), penalty weight (1) and steps (1M) as R1; only the factors below change. The
settings were fixed before any run and are not tuned.

    baseline     R1 as is (used only to check that this script reproduces the R1 runs)
    fixed_alpha  entropy coefficient fixed at 0.01 (R1: automatic tuning, SB3 default)
    no_rewnorm   VecNormalize(norm_reward=False): reward in units of 10 EUR, no +-10 clipping
    both         both changes

    .venv/bin/python results/rev2/sac_diag/run.py all            # 3 variants x 5 seeds, resumable
    .venv/bin/python results/rev2/sac_diag/run.py one --variant baseline --seed 0 --steps 20000
"""
import argparse
import json
import os
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
VARIANTS = {"baseline": ("auto", True), "fixed_alpha": (0.01, True), "no_rewnorm": ("auto", False), "both": (0.01, False)}
LR, W, TASK = 1e-3, 1.0, "T1-Nominal"


def one(variant, seed, steps):
    warnings.filterwarnings("ignore")
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from pv_bess_gym.benchmark.runinfo import run_metadata
    from pv_bess_gym.benchmark.tasks import load_protocol, make_task_env, split_days
    from pv_bess_gym.rl.wrappers import DispatchRLWrapper

    torch.set_num_threads(1)
    proto = load_protocol()
    rl = proto["rl"]
    total = steps or int(rl["total_timesteps"])
    ent, norm = VARIANTS[variant]
    run = HERE / ("runs" if steps is None else "smoke") / variant / f"seed{seed}"
    if (run / "train.json").exists():
        return run
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)

    def factory():                                   # identical to scripts/rl/train_sb3.py
        env = make_task_env(TASK, c_thr_eur_mwh=None)
        env.set_episode_days(split_days(env, "train", proto))
        wrapped = DispatchRLWrapper(env, random_soc=False, activation_seeds=rl["train_activation_seeds"], penalty_weight=W)
        wrapped.reset(seed=seed)
        return Monitor(wrapped, filename=str(run / "monitor"), info_keywords=("episode_penalties_eur",))

    venv = VecNormalize(DummyVecEnv([factory]), norm_obs=True, norm_reward=norm)
    model = SAC("MlpPolicy", venv, seed=seed, device="cpu", verbose=0, learning_rate=LR, ent_coef=ent)
    model.set_logger(configure(str(run / "sb3_log"), ["csv"]))
    started = time.time()
    model.learn(total_timesteps=total, callback=CheckpointCallback(
        save_freq=int(rl["checkpoint_every"]), save_path=str(run / "checkpoints"), name_prefix="rl_model", save_vecnormalize=True))
    (run / "train.json").write_text(json.dumps({
        "library": "stable-baselines3", "algo": "sac", "controller": "da-opt-sac", "task": TASK, "seed": seed, "learning_rate": LR, "penalty_weight": W,
        "tag": "sacdiag", "variant": variant, "ent_coef": ent, "norm_reward": norm, "total_timesteps": total,
        "train_seconds": time.time() - started, "meta": run_metadata(seed=seed, started=started)}, indent=2))
    return run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["one", "all"])
    p.add_argument("--variant", choices=list(VARIANTS))
    p.add_argument("--seed", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--workers", type=int, default=15)
    a = p.parse_args()
    if a.mode == "one":
        run = one(a.variant, a.seed, a.steps)
        if a.steps is None:                          # validation curve only: tag "sacdiag" gets no test evaluation
            subprocess.run([sys.executable, str(ROOT / "scripts/rl/eval_rl.py"), "--run-dir", str(run)], check=True)
        return 0
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

    def job(vs):
        v, s = vs
        r = subprocess.run([sys.executable, __file__, "one", "--variant", v, "--seed", str(s)], env=env, capture_output=True, text=True)
        print(f"{time.strftime('%H:%M')} {v} seed{s} rc={r.returncode} {r.stderr[-800:] if r.returncode else ''}", flush=True)
        return r.returncode
    with ThreadPoolExecutor(a.workers) as ex:
        return max(ex.map(job, [(v, s) for s in range(5) for v in ("fixed_alpha", "no_rewnorm", "both")]))


if __name__ == "__main__":
    raise SystemExit(main())
