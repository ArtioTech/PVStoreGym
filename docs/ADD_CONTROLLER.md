# Add your controller

A controller is any object with two methods:

```python
class MyController:
    def __init__(self, env):            # env: the unwrapped environment (make_task_env / gym.make(...).unwrapped)
        self.env = env

    def reset(self) -> None:            # called before every episode (one delivery day)
        ...

    def act(self, obs: dict) -> dict:   # called every 15-min step
        return {
            "day_ahead": schedule_kw,                    # (96,) DAM schedule [kW]; read only at the D-1 step
            "day_ahead_afrr": [cap_up_kw, cap_down_kw],  # aFRR capacity offer [kW]; read only at the D-1 step
            "intraday": [adjustment_kw],                 # read only when obs["action_mask"][1] == 1
            "real_time": [p_batt_kw],                    # battery setpoint, + = discharge
            # "curtail": [kW],                           # optional PV curtailment (rev2, d1_curtailment)
        }
```

The observation and action keys are listed in [API.md](API.md). The environment
enforces publication times: `obs` holds only what was public at the decision time.
The environment does not prevent anticipation, so a controller must not read the
environment's internal arrays (attributes that start with `_`). Test U13 checks this
for the shipped controllers.

## 1. Score it on one day

```python
from pv_bess_gym.benchmark import make_task_env, split_days
from pv_bess_gym.benchmark.episodes import run_episode

env = make_task_env("T1-Nominal")
row = run_episode(env, MyController(env), split_days(env, "test")[0], activation_seed=0, soc_init=0.5)
print(row["profit_eur"], row["penalties_eur"])
```

The score of an episode is `S = (J − J_L) / (U − J_L)` with `U` from ORACLE, and
`S_D` uses `U_D` from ORACLE-DELIVER. `J_L` is the DA-ONLY profit of the same day and
activation seed. See `examples/quickstart.py`.

## 2. Register it

In `pv_bess_gym/agents/registry.py`, add a builder and an `AlgorithmSpec` to
`ALGORITHM_REGISTRY` (`name`, `market_mode="unified"`, `description`, `builder`,
`benchmark=True`), as for `da-opt-daid-mpc`. Then add its name to `baselines:` in
the protocol (`configs/journal.yaml`).

## 3. Run the benchmark protocol

```bash
make benchmark-baselines PROTOCOL=configs/journal.yaml   # ORACLE bounds are reused if present
make paper PROTOCOL=configs/journal.yaml                  # statistics, leaderboard, figures
```

Your controller then appears in `results/<subdir>/benchmark_<task>.csv`,
`stats_rev2_test.md` and `LEADERBOARD.md`. It is scored on the same days and
activation seeds, with the same bounds and the same clustered-bootstrap CIs as the
shipped controllers.

For an RL controller, use the wrappers in `pv_bess_gym.rl`:
- `DispatchRLWrapper` for the intraday and real-time layers, with the D-1 plan fixed;
- `ResidualDAIDWrapper` for a correction on top of DA-OPT-DAID-MPC.

Train and select with `scripts/rl/train_sb3.py` and `scripts/rl/eval_rl.py`
(selection on validation S_D).
