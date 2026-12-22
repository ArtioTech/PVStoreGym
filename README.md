# PV-BESS-Gym

**A Gymnasium benchmark for market-sequenced control of solar-plus-storage in the Greek electricity market.**

PV-BESS-Gym models the three-layer decision sequence of a grid-connected PV+BESS plant in Greece: a D-1 day-ahead and aFRR commitment, gate-closure-delayed intraday corrections, and 15-minute real-time battery dispatch. All three layers live in one Gymnasium environment with a dictionary action interface and transparent settlement accounting.

Version 2.2.0 ships benchmark protocol **rev2** (`configs/journal.yaml`): five tasks on 2025 Greek market data, a perfect-foresight upper bound (ORACLE), a delivery-constrained bound (ORACLE-DELIVER), optimisation and RL baselines, and one command per result.

<p align="center">
  <img src="image.png" alt="PV-BESS-Gym overview: PV-BESS plant and Greek markets, day-ahead, intraday and real-time decision layers, the Gymnasium environment, and the benchmark controllers and metrics" width="800">
</p>

> **Upgrading?** Every behaviour change has its own flag. Earlier protocols stay reproducible: `configs/journal_v3.yaml`, `configs/journal_v4.yaml`, and `configs/conf_v1.yaml` (v0.4 conference behaviour). See [CHANGELOG.md](CHANGELOG.md).

---

## Results (protocol rev2, test split, 91 days × 10 activation seeds)

Protocol rev2 (`configs/journal.yaml` = `configs/journal_rev2.yaml`) is the protocol of the journal paper. Each episode is one delivery day starting at SOC 0.5. J is the controller's profit, J_L the DA-ONLY profit and U_D the ORACLE-DELIVER bound of the same episode. RL: 5 training seeds.

<!-- results:start (scripts/release/leaderboard.py --readme) -->

IQM of S_D = (J − J_L)/(U_D − J_L), test split, 95% CI from a two-level bootstrap (training seeds, then days; 5000 replicates). 0 = DA-ONLY, 1 = ORACLE-DELIVER.

| Controller | T1-Nominal | T2-Forecast | T3-Gate | T4-Ageing | T5-Combined |
|---|---|---|---|---|---|
| DA-ONLY | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| DA-OPT-RBC | +0.0002 [-0.0067, +0.0063] | -0.0088 [-0.0256, +0.0086] | +0.0005 [-0.0067, +0.0068] | +0.0001 [-0.0070, +0.0063] | -0.0088 [-0.0252, +0.0084] |
| DA-OPT-RT-MPC | -0.0088 [-0.0275, +0.0082] | -0.0163 [-0.0414, +0.0092] | -0.0085 [-0.0272, +0.0086] | -0.0152 [-0.0346, +0.0019] | -0.0203 [-0.0462, +0.0048] |
| DA-OPT-ID-MPC | +0.0046 [-0.0258, +0.0276] | -0.0107 [-0.0511, +0.0238] | +0.0056 [-0.0255, +0.0290] | +0.0036 [-0.0253, +0.0264] | -0.0085 [-0.0483, +0.0256] |
| DA-OPT-MPC | +0.0070 [-0.0260, +0.0394] | +0.0028 [-0.0399, +0.0433] | +0.0073 [-0.0257, +0.0392] | -0.0006 [-0.0330, +0.0327] | -0.0063 [-0.0461, +0.0347] |
| DA-OPT-DAID-MPC | -0.0696 [-0.1111, -0.0279] | -0.0532 [-0.0959, -0.0112] | -0.0601 [-0.1007, -0.0193] | -0.0702 [-0.1104, -0.0320] | -0.0504 [-0.0901, -0.0117] |
| DA-OPT-DAID-MPC/RT-MPC | -0.0540 [-0.0890, -0.0181] | -0.0366 [-0.0731, -0.0018] | -0.0512 [-0.0876, -0.0134] | -0.0653 [-0.1030, -0.0305] | -0.0535 [-0.0899, -0.0196] |
| DA-OPT-PPO | -0.3247 [-0.4573, -0.1707] | -0.3143 [-0.4258, -0.1911] | -0.3110 [-0.4376, -0.1952] | -0.2855 [-0.4048, -0.1667] | -0.2503 [-0.3546, -0.1439] |
| DA-OPT-SAC | -0.4599 [-0.7156, -0.2939] | -0.4967 [-0.7265, -0.3382] | -0.5649 [-0.9083, -0.3264] | -0.3427 [-0.5242, -0.1830] | -0.4300 [-0.5896, -0.2616] |
| DA-OPT-PPOL | -0.2691 [-0.5119, -0.0352] | -0.2921 [-0.4180, -0.1573] | -0.2988 [-0.4342, -0.1701] | -0.3412 [-0.5043, -0.1838] | -0.2264 [-0.3997, -0.0426] |
| DA-OPT-DAID-RESPPO | -0.0768 [-0.1300, -0.0232] | -0.0808 [-0.1295, -0.0339] | -0.0809 [-0.1340, -0.0278] | -0.0977 [-0.1565, -0.0387] | -0.0894 [-0.1425, -0.0439] |

Mean daily profit [EUR/day], same CIs:

| Controller | T1-Nominal | T2-Forecast | T3-Gate | T4-Ageing | T5-Combined |
|---|---|---|---|---|---|
| DA-ONLY | +326.97 [+306.49, +347.41] | +324.40 [+303.44, +345.05] | +326.97 [+306.49, +347.41] | +317.72 [+297.57, +337.84] | +315.18 [+294.46, +335.75] |
| DA-OPT-RBC | +327.01 [+306.63, +347.78] | +323.78 [+302.88, +344.24] | +327.03 [+306.61, +347.81] | +317.62 [+297.31, +338.26] | +314.50 [+293.97, +334.68] |
| DA-OPT-RT-MPC | +327.56 [+306.22, +349.15] | +323.95 [+302.77, +345.04] | +327.66 [+306.23, +349.28] | +317.48 [+296.60, +338.84] | +313.16 [+292.51, +333.82] |
| DA-OPT-ID-MPC | +320.29 [+298.83, +341.62] | +317.30 [+294.94, +339.15] | +320.44 [+299.01, +341.80] | +310.98 [+289.78, +332.05] | +308.42 [+286.48, +330.01] |
| DA-OPT-MPC | +325.56 [+304.18, +347.48] | +322.72 [+300.78, +344.96] | +325.60 [+304.18, +347.45] | +315.82 [+295.12, +337.19] | +312.59 [+291.30, +334.09] |
| DA-OPT-DAID-MPC | +315.00 [+295.08, +335.65] | +314.44 [+293.75, +336.10] | +317.97 [+297.46, +339.27] | +303.90 [+284.58, +323.91] | +305.02 [+284.69, +325.85] |
| DA-OPT-DAID-MPC/RT-MPC | +317.59 [+297.28, +338.17] | +317.45 [+296.71, +338.69] | +318.75 [+298.39, +339.62] | +305.08 [+285.33, +324.91] | +304.06 [+284.01, +324.45] |
| DA-OPT-PPO | +262.55 [+236.27, +290.10] | +263.42 [+237.76, +288.63] | +265.85 [+238.25, +292.19] | +265.29 [+237.38, +291.69] | +262.17 [+235.15, +288.51] |
| DA-OPT-SAC | -464.80 [-1733.75, +180.83] | -1175.16 [-3632.22, +212.32] | -296.88 [-1045.93, +221.72] | +122.83 [-60.62, +241.12] | +163.16 [+26.85, +243.85] |
| DA-OPT-PPOL | +272.90 [+224.41, +317.59] | +271.25 [+243.69, +299.92] | +272.74 [+247.04, +299.84] | +251.59 [+220.96, +279.54] | +266.51 [+226.66, +300.84] |
| DA-OPT-DAID-RESPPO | +312.97 [+291.68, +334.75] | +305.91 [+285.76, +326.21] | +313.65 [+291.44, +335.98] | +298.98 [+277.92, +321.02] | +294.16 [+273.72, +315.24] |
| Mean ORACLE bound U | 1210.1 | 1210.1 | 1209.2 | 1188.0 | 1187.1 |
| Mean ORACLE-DELIVER bound U_D | 527.1 | 527.1 | 524.0 | 521.1 | 518.1 |

<!-- results:end -->

Reading the numbers:

- No controller scores significantly above DA-ONLY on any task, by IQM of S, IQM of S_D or mean profit.
- The delivery-aware DA-OPT-DAID-MPC earns significantly less than DA-ONLY per day (T1: −11.98 EUR/day, Holm-adjusted p = 0.0147). Run as one continuous quarter with the battery's state of charge carried from day to day, it comes first: +79.69 EUR/day [+60.98, +98.55] over DA-ONLY on T1. The per-day reset favours controllers that empty the battery at the end of the day (`results/rev2/part_c/`).
- Most of the ORACLE bound U is imbalance revenue the plant does not deliver; S_D uses the ORACLE-DELIVER bound U_D instead.
- The RL baselines (PPO, SAC, PPO-Lagrangian, residual PPO) score below DA-ONLY. SAC (library defaults apart from a tuned learning rate and penalty weight) diverged numerically in all 25 runs (`results/rev2/sac_diag/`).

<p align="center">
  <img src="figures/rev2/fig_tasks.png" alt="IQM of S and S_D with 95% CI per controller and task, protocol rev2" width="700">
</p>

Ranked leaderboard with CVaR and penalty episodes: [results/rev2/LEADERBOARD.md](results/rev2/LEADERBOARD.md). Full tables: [results/rev2/tables_rev2.md](results/rev2/tables_rev2.md), statistics: [results/rev2/stats_rev2_test.md](results/rev2/stats_rev2_test.md). Figures: [figures/rev2/](figures/rev2/). Protocol: [docs/BENCHMARK.md](docs/BENCHMARK.md). The rev1 results stay in [results/rev1/](results/rev1/) (`configs/journal_rev1.yaml`).

---

## Installation

Python 3.10 or newer (the PPO-Lagrangian baseline and the rliable statistics need a separate Python 3.9/3.10 environment). Details and lock files: [docs/INSTALL.md](docs/INSTALL.md).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[rl,dev]"      # drop [rl] if you do not need the RL baselines
make test
```

## Dataset

Greek market data is **not redistributed** with this repository. Build the benchmark dataset from the publishers' public files, then verify it:

```bash
make data
```

| Provenance | Columns |
|---|---|
| **Real** | weather actuals and archived forecasts (Open-Meteo), DAM and intraday-auction prices (HEnEx), imbalance price and aFRR capacity prices (IPTO) |
| **Synthetic** | `afrr_act_up`, `afrr_act_down` (seeded for reproducibility) |

Sources, assumptions, gap-filling and licence status: [docs/DATA.md](docs/DATA.md).

> **`example_data/` is a legacy sample.** It is the dataset behind the SyNERGY MED 2026 conference results, but its DAM, intraday and aFRR capacity prices are proxies derived from the imbalance price. Do not use it for new results. Its monthly files `greek_2025_*.csv` contain IPTO imbalance prices and are **not** in the public release (`DATA_ATTRIBUTION.md`); the public `example_data/` holds only the plant configuration `station_athens.json`.

## Quick start

```bash
pip install -e .          # Python 3.10+; exact versions: requirements.lock
make data                 # build data/processed from the HEnEx, IPTO and Open-Meteo publications (see DATA_ATTRIBUTION.md)
python examples/quickstart.py
```

```python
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
```

The tasks are registered as `PVBESS-<task>-v2` (`T1-Nominal` … `T5-Combined`); the bare environment as `PVBESSGreece-v1`. API reference: [docs/API.md](docs/API.md).

## Running the benchmark

```bash
make benchmark-baselines  # ORACLE, ORACLE-DELIVER, the non-RL baselines -> results/rev2/benchmark_<task>.csv
make rl-rev2              # RL programme: R0 grid, R1 main, R4 residual PPO, R2 convergence, R3 ablation
make partc                # C2 hourly prices, C3 continuous quarter, C4 oracle relaxation
make paper                # every table and figure from the saved results (no training, no solving)
make test                 # U1-U13 -> results/rev2/tests.json
```

Protocol rev2 is `configs/journal.yaml` (copy: `configs/journal_rev2.yaml`). `make ... PROTOCOL=configs/journal_rev1.yaml` reproduces rev1 (`results/rev1/`). Per-job files are skipped when present, so an interrupted run resumes. Each result file and its command: [results/COMMANDS.md](results/COMMANDS.md). Leaderboard: `results/rev2/LEADERBOARD.md` (`make leaderboard`).

## Market structure and action interface

| Layer | Action key | When | Description |
|---|---|---|---|
| D-1 energy | `day_ahead` | Once, t = 0 | 96-slot DAM schedule [kW] |
| D-1 aFRR capacity | `day_ahead_afrr` | Once, t = 0 | `[cap_up_kw, cap_down_kw]`, fixed for the delivery day |
| Intraday | `intraday` | Every 60 min | `[id_adjustment_kw]`, delivered after the gate closure |
| Real-time | `real_time` | Every 15 min | `[p_batt_kw]`, physical battery setpoint |

`obs["action_mask"]` signals which keys are due at each step:

```python
action = {
    "day_ahead":      np.zeros(96),  # when action_mask[0] == 1
    "day_ahead_afrr": np.zeros(2),   # when action_mask[0] == 1
    "intraday":       np.zeros(1),   # when action_mask[1] == 1
    "real_time":      np.zeros(1),   # every step
}
```

---

## Observation space

`obs` is a dict with four keys:

**`physical`** — shape `(24,)`, current state:

| Index | Signal |
|---|---|
| 0 | Battery SOC |
| 1 | Battery energy kWh |
| 2 | PV actual power kW |
| 3 | PV forecast power kW |
| 4–6 | GHI, temperature, wind |
| 7 | DAM price EUR/MWh |
| 8 | SIDC price EUR/MWh |
| 9 | Imbalance price EUR/MWh (a forecast when `price_noise_sigma > 0`) |
| 10–11 | aFRR up/down capacity prices EUR/MW/h |
| 12–13 | aFRR up/down activation signals [0, 1] |
| 14 | DAM commitment at current step kW |
| 15 | SIDC adjustment at current step kW |
| 16 | Scheduled position (DAM + SIDC) kW |
| 17 | Steps until next intraday block |
| 18 | aFRR block steps remaining |
| 19–20 | Time-of-day sin/cos |
| 21 | Episode progress [0, 1] |
| 22 | D-1 committed aFRR up capacity kW |
| 23 | D-1 committed aFRR down capacity kW |

**`forecast`** — shape `(horizon × 9,)`: rolling forward window of PV, weather, prices, and commercial targets.

**`day_ahead_context`** — shape `(96 × 8,)`: full delivery-day view used by the D-1 optimizer.

**`action_mask`** — shape `(3,)`: which action keys are due this step.

---

## Controllers

| Controller | D-1 | Intraday | Real-time | Kind |
|---|---|---|---|---|
| `da-only` | convex co-optimisation | none | rule-based | lower anchor (J_L) |
| `da-opt-rbc` | convex co-optimisation | rule-based | rule-based | optimisation baseline |
| `da-opt-rt-mpc` | convex co-optimisation | rule-based | MPC | ablation |
| `da-opt-id-mpc` | convex co-optimisation | MPC | rule-based | ablation |
| `da-opt-mpc` | convex co-optimisation | MPC | MPC | optimisation baseline |
| `da-opt-ppo`, `da-opt-sac` | convex co-optimisation | learned | learned | RL baseline (Stable-Baselines3) |
| `da-opt-ppol` | convex co-optimisation | learned | learned | constrained RL baseline (OmniSafe PPO-Lagrangian) |
| ORACLE / ORACLE-DELIVER | perfect-foresight MILP over all layers | | | upper bounds U / U_D |

All controllers share the same D-1 optimisation, a convex quadratic program that co-optimises the DAM schedule and the aFRR capacities, so the benchmark isolates intraday and real-time control.

## Repository layout

```
pv_bess_gym/
  envs/           UnifiedPVBESSGreeceEnv, the Gymnasium environment
  models/         battery, grid, PV (pvlib) and settlement
  agents/         DA-OPT controllers and registry (legacy/ = rolling-horizon agents)
  oracle.py       perfect-foresight MILP bounds (ORACLE, ORACLE-DELIVER)
  benchmark/      tasks, protocol, split, episode runner
  rl/             RL wrappers, OmniSafe adapter, checkpoints
  data/           signal schema, loader, time alignment, dataset builders
  evaluation/     evaluate_agent() and output writer
configs/          journal.yaml (rev2), journal_rev1.yaml, journal_rev2_c2.yaml, journal_v3/v4.yaml, tasks/
scripts/
  run_journal.py              oracle, baselines, aggregate stages
  summarise_journal.py        scores, CIs, summaries
  rl/                         RL tuning, training, evaluation (run_all.py r0 ... r4)
  stats_rev2.py               clustered-bootstrap statistics
  part_c/, release/           sensitivity studies; leaderboard, data release
  validation/, data/, auxiliary/, diagnostics/
figures/src/      paper figures (make figures)
tests/            unit tests (make test)
docs/             INSTALL, API, BENCHMARK, DATA
results/rev2/     results of protocol rev2 (results/rev1/: rev1)
examples/         quickstart.py
DATA_ATTRIBUTION.md  data sources, terms, what is redistributed
example_data/     example plant configuration (the v0.4 legacy sample files are not released)
```

## Adding a controller

Implement `reset()` and `act(obs) -> action`, register it, and run the protocol: [docs/ADD_CONTROLLER.md](docs/ADD_CONTROLLER.md).

---

## Citation

```bibtex
@inproceedings{korkas2026pvbessgym,
  author    = {Korkas, Christos D.},
  title     = {{PV-BESS-Gym}: A Market-Sequenced {Gymnasium} Benchmark
               for Real-Time Control of Solar-plus-Storage
               in the {Greek} Electricity Market},
  booktitle = {Proceedings of the Synergy MED Conference},
  year      = {2026},
}
```

Machine-readable metadata: [CITATION.cff](CITATION.cff).

---

## License

The MIT License (MIT) Copyright (c) 2026, Power & Energy Systems Laboratory, UoWM, Greece
Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
