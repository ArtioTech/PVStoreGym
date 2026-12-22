# Quick start (needs data/processed: `make data`). One T1 test day: profit and S_D.
import gymnasium as gym
import pv_bess_gym                                    # registers PVBESS-<task>-v2
from pv_bess_gym import build_registered_algorithm
from pv_bess_gym.benchmark import split_days
from pv_bess_gym.benchmark.episodes import run_episode
from pv_bess_gym.oracle import solve_oracle

env = gym.make("PVBESS-T1-Nominal-v2").unwrapped
day, seed, soc = split_days(env, "test")[0], 0, 0.5
J_L = run_episode(env, build_registered_algorithm("da-only", env), day, seed, soc)["profit_eur"]
U_D = solve_oracle(env, day, soc_init=soc, activation_seed=seed, allow_imbalance=False).upper_bound_eur
for name in ["da-only", "da-opt-daid-mpc"]:
    J = run_episode(env, build_registered_algorithm(name, env), day, seed, soc)["profit_eur"]
    print(f"{name}: profit {J:.2f} EUR, S_D = {(J - J_L) / (U_D - J_L):.3f}")   # DA-ONLY is J_L: S_D = 0
