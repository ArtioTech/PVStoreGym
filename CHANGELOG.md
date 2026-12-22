# Changelog

All notable changes are listed here. The project follows semantic versioning.

Every behavioural change has its own configuration flag (`SimOptions`,
`InformationConfig`, or a `make_unified_env` argument). `SimOptions.legacy()` /
`legacy_v04=True` sets all of them to the v0.4 conference behaviour;
`configs/conf_v1.yaml` is that configuration.

## 2.2.0 — 2026-12-22 (protocol rev2, major revision)

### Major revision (rev2 brief, Part A), protocol `configs/journal_rev2.yaml`

Protocol rev1 is frozen as `configs/journal_rev1.yaml` (an exact copy of
`configs/journal.yaml` at 2.1.0; `PVBESS_PROTOCOL=configs/journal_rev1.yaml`) and
reproduces `results/rev1/`: every rev2 flag defaults to the rev1 behaviour.
`configs/journal.yaml` is still rev1 until Part B. rev2 results go to
`results/rev2/`, figures to `figures/rev2/`. Evidence: `results/status_rev2.md`.

| Flag (library default = rev1; rev2 value) | New behaviour | rev1 behaviour |
|---|---|---|
| `d1_curtailment` (`false`; `true`) | A1: the baselines' D-1 QP gets a PV curtailment variable `0 ≤ c_k ≤ p̂PV_k` and a cost of 0.01 EUR/MWh on `exp + imp` and on DC `charge + discharge`, so opposite flows on the same step are never optimal. The plant gets `SimOptions.pv_curtailment`: the optional action key `curtail` [kW] curtails PV ahead of the grid connection (clipped to `[0, PV]`); the baselines pass the D-1 planned curtailment of each step, the oracle replay its planned curtailment. RL actions are unchanged | No curtailment below the export limit; at prices ≤ 0.78 EUR/MWh the QP paired export with import (and, with perfect information, DC charge with discharge) to dispose of PV, which the plant cannot do |
| `id_settlement` (`"delivery"`; `"decision_time"`) | A2: an intraday correction settles at the price of the newest auction covering its delivery step that was published at its decision step (`id_decision_prices_at`); the step log records the source (`id_price_source`). The oracles price intraday corrections the same way. With G = 60 min nothing changes | Settled at the newest auction of the delivery step: with G = 120 min the 13:00 block traded on IDA2 and settled at IDA3, published after the decision |
| `forecast_degradation` (`"residual_scale"`; `"past_residual"`) + `forecast_degradation_coef_file` | A3: `f'_k = f_k + c · e_k`, with `e_k` the residual of the same series and lead at the same local time 7 days earlier; `c` per series (GHI, temperature, wind × short-lead, D-1, D-2) from `configs/forecast_degradation_rev2.yaml`, calibrated on the training split so that `RMSE(f') = κ RMSE(f)` (`scripts/data/calibrate_forecast_degradation.py`). κ = 1 is unchanged | `f' = a + κ(f − a)` used the realised value at the valid time: anticipative for κ ≠ 1 (T2, T5) |
| `terminal_value` (`"none"`; `"day_mean_dam"`) | A4: the last step adds `10⁻³ · λ̄_d · (e_N − e_0)` EUR (mean realised DAM price of the day × stored-energy change in kWh); recorded as `terminal_value_eur` (included in `profit_eur`). Both oracle objectives carry the same term | Stored energy had no value at the end of the day |
| `baselines_price_degradation` (`false`; `true`) | A5: the D-1 QP and the real-time MPC use `max(ρ_thr, c_thr)` as throughput penalty when the task has `c_thr > 0` (T4, T5). The intraday MPC has no battery term and is unchanged | Baselines planned with 2.5 EUR/MWh whatever the task's `c_thr`: identical actions on T1 and T4 |

A6: `scripts/stats_rev2.py` computes every confidence interval of the paper:
IQM of S with a clustered bootstrap (days with all their activation seeds; for RL
also training seeds), and paired day-level comparisons with DA-ONLY (bootstrap
CI, Wilcoxon signed-rank, Holm across controllers).

New tests: `tests/test_rev2.py` (U9 on every test day under rev2, U7 audit on all
five tasks, U12 decision-time intraday price, U13 non-anticipation on all five
tasks, and checks of A1–A5).

### Part B (rev2 protocol only)

- **B1 DA-OPT-DAID-MPC** (`da-opt-daid-mpc`) and **DA-OPT-DAID-MPC/RT-MPC** (`da-opt-daid-mpc-rt-mpc`),
  `pv_bess_gym/agents/day_ahead_baselines.py`: delivery-aware intraday QP over the steps from the
  decision to the end of the target block, with the D-1 QP's plant accounting, committed aFRR power
  headroom (hard) and energy band (soft), the position bound, planned metered injection = x + y on every
  target step, and the A4 terminal value at the end of the window. A block is not traded if the
  battery cannot deliver it on the PV forecast. Real time: the plan's battery power plus the tracking
  gain times the PV forecast error (no price bias), or the real-time MPC in the variant. Listed in
  `configs/journal_rev2.yaml` `baselines`; rev1 is unchanged.
- **B2** `configs/journal_rev2.yaml` `oracle.deliver_tasks`: all five tasks (ORACLE-DELIVER on the test split).

### Brief 2 (Part B2 and RL programme; rev2 protocol only, rev1 unchanged)

- **D1** flag `d1_terminal` (`"target"`; rev2 `"value"`), `pv_bess_gym/envs/factory.py`, D-1 QP of the
  DA-OPT baselines: the terminal SOC target (0.55, weight 12) is replaced by the value
  `+10⁻³ · λ̂_mean · e_N` EUR, with λ̂_mean the mean D-1 forecast DAM price of the day (the constant
  `−e_0` term is left out of the QP; it does not change the optimum). The oracles are not affected.
- **A3 recalibration** `scripts/data/calibrate_forecast_degradation.py`: calibrates on every training row
  with the residual set to 0 where the 7-day lag is missing (as the environment does) and GHI/wind clipped
  at 0, by bisection on the environment's own construction. `configs/forecast_degradation_rev2.yaml`
  regenerated; U10 (`tests/test_units_U10_U11.py`) checks the ratio within 1%.
- **D5** `tests/test_units_U10_U11.py`: U10 (degraded RMSE = κ × RMSE on the training split, T2/T5) and
  U11 (U_D ≤ U, and DA-ONLY ≤ U_D on episodes without imbalance revenue, T1/T3).
- **RL, training reward** `pv_bess_gym/rl/wrappers.py` `FlatDispatchWrapper(penalty_weight=w)`: training
  reward = profit + (1 − w) × penalties (w = 1: official reward, the rev1 PPO/SAC reward; w = 0: the rev1
  PPO-Lagrangian reward). Evaluation always uses Eq. (9). OmniSafe: `omnisafe_env.CONFIG["penalty_weight"]`,
  the cost and budget are unchanged. `--penalty-weight` on `scripts/rl/train_sb3.py` and `train_ppol.py`.
- **RL, A1** the RL wrappers pass the shared D-1 plan's PV curtailment to the plant when `d1_curtailment`
  is on (it was dropped for RL in Part A; rev1 is unchanged).
- **R4 residual PPO** `da-opt-daid-resppo`: `ResidualDAIDWrapper` / `ResidualPolicyAgent`. DA-OPT-DAID-MPC
  acts; the policy adds δ ∈ [−0.2, 0.2]·P_pcs to its real-time setpoint and the sum is projected onto the
  penalty-free set of Eq. (7); the observation adds the base setpoint. Logs mean |δ| and steps with
  |δ| > 0.01·P_pcs.
- **RL protocol** `configs/journal_rev2.yaml` `rl`: 1M steps, checkpoints every 50k, selection on
  validation S_D (`rl.selection_score`), R0 grid learning rate × penalty weight with 2 seeds, R2 3M steps
  with checkpoints every 100k. `scripts/rl/run_all.py` stages `r0 r1 r2 r3 r4tune r4`;
  `scripts/rl/eval_rl.py` scores S and S_D per checkpoint, records penalty episodes, and writes
  non-benchmark evaluations (R2, R3) to `results/rev2/rl_training/eval/<tag>/`.
  `scripts/run_journal.py oracle_deliver_selection`: U_D on the validation split, activation seeds 0–2,
  for the S_D selection.
- **Diagnostics** each SB3 run writes `sb3_log/progress.csv` (losses; for SAC critic loss and entropy
  coefficient) and per-episode penalties in `monitor.monitor.csv`.
- **A6 statistics** `scripts/stats_rev2.py`: mean profit and the paired differences with DA-ONLY now use the
  two-level bootstrap (training seeds, then days; vectorised with multiplicity weights); new: CVaR 5 % of the
  episode profit, mean final SOC, penalty episodes (count and share), each with a CI.
- **C2** flag `price_resolution_minutes` (`15`; C2: `60`): DAM and intraday prices (delivery-step series and
  IDA1-3) replaced by hourly means; the naive D-1 DAM forecast is rebuilt from them. Protocol
  `configs/journal_rev2_c2.yaml` (results in `results/rev2_c2/`). RL under C2:
  `scripts/part_c/c2_rl_eval.py` evaluates the rev2 policies (trained and selected on 15-minute
  prices, not retrained) on hourly prices.
- **C3/C4** `scripts/part_c/c3_multiday.py` (test quarter as one continuous run per activation seed, SOC carried)
  and `scripts/part_c/c4_relaxation.py` ((U - U_rep)/U, IQM S with U, U_rep and the incumbent, MIP gaps).
- **Records and figures (B4)** `scripts/rl/collect_rl.py` collects every rev2 RL tag (R0, R4 tuning, R1, R4, R2)
  with S_D and the penalty weight (rev1 output unchanged). New figures `fig_convergence` (R2) and `fig_tuning` (R0);
  `fig_learning` shows validation S_D of the benchmark tags under rev2; the residual PPO has its own colour and
  marker. `make figures` runs `collect_rl.py` first. `results/rev2/make_tables.py` writes the hand-back tables.
- **Compute** `scripts/measure_compute.py` under rev2 adds the DAID-MPC QP time, per-tag RL training and
  selection/evaluation hours (selection.json counted once, per-split `rl-eval` files not added again), Part C and C2.
- **Summary fix** `scripts/summarise_journal.py` includes the terminal value (A4) in `components_eur_per_day`; it was missing, so Table B2 and `fig_decomposition_T1` showed 0 for it. No other number changes.
- **Diagnostics** `results/rev2/sac_diagnostics.py` (SAC critic loss and entropy coefficient from saved logs) and
  `results/rev2/part_c/c3_components.py` (C3 profit components).
- **Release** public export without market data: `example_data/greek_2025_*.csv` (v0.4 legacy, IPTO imbalance prices) and the unsourced two-day sample `example_data/example_weather_market_signals.csv` are no longer released (`.gitignore`); `tests/test_data.py::test_legacy_example_data_is_flagged_as_proxy` skips when they are absent. `tests/test_rev2.py` and `tests/test_units_U10_U11.py` skip without the built dataset, like the other real-data tests. CI no longer runs the two steps that read `example_data/greek_2025_*.csv`; the API check runs in pytest on synthetic signals. rev2 intermediates, run logs and manuscript working notes are ignored too. `scripts/release/clean_export.py` builds the upload folder and checks it.
- **README** shows the rev2 results (it still showed rev1): the tables are generated from `results/rev2/stats_rev2_test.json` and the oracle files by `scripts/release/leaderboard.py --readme` (`make leaderboard`). `.zenodo.json` description and `CITATION.cff` release date updated.
- **Diagnostics** `results/rev2/sac_diag/`: controlled SAC test on T1 (fixed entropy coefficient, no reward normalisation, both). Not part of the benchmark.
- **Tests** the v3 test R5 (`f' = a + kappa (f - a)`) is skipped when `forecast_degradation` is not
  `residual_scale`; rev2 A3 replaces that method and U10 tests it. It still runs under rev1.
- **Release** `configs/journal.yaml` is now protocol rev2 (rev1: `configs/journal_rev1.yaml`). Version 2.2.0;
  `examples/quickstart.py`; `docs/ADD_CONTROLLER.md`; `scripts/release/leaderboard.py` (`LEADERBOARD.md`);
  Makefile targets `benchmark-baselines`, `rl-rev2`, `partc`, `stats`, `leaderboard`, `paper` (every table and
  figure from saved results), `data-release`.
- **D4 data** `scripts/release/data_release.py`, `DATA_ATTRIBUTION.md`, `data/RELEASE.md`,
  `data/processed/SHA256SUMS`: the Open-Meteo Previous Runs file (CC BY 4.0) and the column metadata are
  released; files with HEnEx prices are not (HEnEx terms of use require prior written consent for
  redistribution); checksums cover every processed file. CITATION.cff and .zenodo.json carry the ORCID.

## 2.1.0 — unreleased (protocol rev1; tag `v2.1` prepared, not published)

Release notes: [RELEASE_NOTES_v2.1.md](RELEASE_NOTES_v2.1.md).

### Final technical revision (rev1 brief, Part A), protocol `configs/journal.yaml` rev1

`configs/journal.yaml` is now protocol **rev1** (results in `results/rev1/`,
figures in `figures/rev1/`). Protocol v3 is frozen as `configs/journal_v3.yaml`
(`PVBESS_PROTOCOL=configs/journal_v3.yaml`, or `make ... PROTOCOL=configs/journal_v3.yaml`)
and reproduces `results/v3/`. Evidence for every item: `results/status_rev1.md`.

| Flag (library default = v3; rev1 value) | New behaviour | v3 behaviour |
|---|---|---|
| `market_clock` (`"as_published"`; `"cet"`) | A3: the HEnEx results files and the IPTO files are in CET/CEST wall clock (on 2025-03-30 they skip 02:00, on 2025-10-26 they repeat 02:00). All market columns (DAM, intraday, imbalance, aFRR capacity and activation) and the per-auction sidecar prices are moved one hour later at load time (`pv_bess_gym/data/time_alignment.py`). IDA3 then covers 13:00–01:00 local. 2025-01-01 lacks its first market hour and is skipped (362 days; train 168). Publication times are not moved | The CET/CEST stamps were read as Athens time: every market value sat one hour before its delivery period |
| `radiation_stamp` (`"as_published"`; `"interval_centre"`) | A3: Open-Meteo hourly irradiance is the mean of the preceding hour (Open-Meteo documentation); GHI (actual, short-lead forecast, `_previous_day1`, `_previous_day2`) is moved 30 min earlier, to the centre of its interval. Temperature and wind (instantaneous) are not moved | Hourly means used as values at the end of their hour |
| `id_reference` (`"pv_only"`; `"d1_plan"`) | A1: the intraday rule and the intraday MPC expect to deliver the D-1 planned metered injection updated by the PV forecast change since D-1, `v = x + (1 − loss)(p̂PV_now − p̂PV_D-1)`. Rule: `y = mean v − mean (x + Y)` over the block, clipped to the position limits; MPC: `v` replaces `p̂PV` in the imbalance term | PV forecast only: the baselines sold when the D-1 plan charged the battery |
| `id_position_limit` (`"off"`; `"clip"`) | A2: the environment clips each intraday correction so that `−P_imp ≤ x_k + Y_k ≤ P_exp` on every step of its block; the intraday MPC carries the same bound | `x` and `Y` clipped separately to ±373 kW, so `x + Y` could reach 746 kW |

With `id_position_limit: "clip"` the oracles (ORACLE and ORACLE-DELIVER) get
the same bound `−P_imp ≤ x_t + Y_t ≤ P_exp` (read from the environment's
`SimOptions`), so `U` and `U_D` stay bounds of exactly the environment's
feasible set. Without it the oracle plan used positions up to 746 kW that the
environment then clips: on T1 test the replayed oracle profit fell from
`U_rep` = 1706.8 (v3) to 1174.7 EUR/day while `U` stayed at 1715.8, a valid
but much looser bound. Tests: `tests/test_rev1.py`.

Also: `oracle.deliver_tasks` (rev1: ORACLE-DELIVER and S_D for T1/T2 only, author decision, compute);
the oracle retries once with a 4x time limit when HiGHS returns no incumbent (column `retries`);
new paper figures in `figures/src/` (`make figures`) replace `scripts/plot_*.py`.

Validation script `scripts/validation/validate_settlement.py`: reads the raw
HEnEx/IPTO files in the wall clock given by the protocol's `market_clock`
(CET/CEST under rev1), and expands each HEnEx row over its own delivery
period. Before, a forward fill of up to 45 min could carry the last price of
the previous delivery day across midnight once the products became 15-minute
(from October 2025). Conformance: 0.0000 EUR largest daily deviation under both rev1 and v3.
`validate_settlement.py`, `da_forecaster_error.py`, `make test` and `make compute` now write to the
protocol's results folder (`results/rev1/`).

## 2.0.0 — journal version v3/v4 (not published)

### Realism fixes (agent brief v3), protocol `configs/journal_v3.yaml` (was `configs/journal.yaml`)

The version-4 results (`paper_inputs.md` v4) stay reproducible with
`PVBESS_PROTOCOL=configs/journal_v4.yaml` (all flags below at their version-4
value, realised DAM prices in T1/T3/T4). Version-3 results are written to
`results/v3/` and `figures/v3/` (`results_subdir` of the protocol).

| Flag (library default = version 4; v3 protocol value) | New behaviour | Version-4 behaviour |
|---|---|---|
| `da_weather` (`"short_lead"`; `"day_ahead"`) | R1: the D-1 layer (D-1 context observation, D-1 QP) sees Open-Meteo Previous Runs `_previous_day2`, issued >= 48 h before the valid time (`data/processed/weather_previous_runs_2025.csv`, `scripts/data/fetch_open_meteo_previous_runs.py`) | Short-lead Open-Meteo historical forecast for every layer |
| `id_weather` (`"same_as_da"`; `"latest"`) | R2: after the D-1 commitment, intraday/real-time observations show the short-lead forecast for delivery steps up to `short_lead_visible_h` (3 h, assumed publication delay) ahead and `_previous_day1` beyond; audited in test U7 (`observation_provenance()["pv_forecast_pub"]`) | Same series as D-1 |
| `pv_forecast_error_scale` | R5: kappa scales the residual of each series a layer receives | One series |
| task `da_price_info` (v3: `forecast` in all tasks) | R3: T1, T3, T4 use the naive `prev_day` DAM forecast before the D-1 commitment; `realised` remains an explicit optimistic variant | `realised` in T1, T3, T4 |
| `da_plant_consistent` (`False`; `True`) | R4: the D-1 QP of the baselines includes the 2 kW auxiliary load (supplied by the battery), self-discharge after the step, the 1 % metering loss, and a **balanced schedule** (DAM schedule = planned metered injection), so a plan delivered exactly gives zero imbalance | No auxiliary load, unmetered injection, deviations priced at the 160 EUR/MWh tracking penalty: whenever the DAM price exceeded it, the plan sold the full export capacity regardless of deliverability |
| oracle `deliver_epsilon_kwh` (v3: 0) | R6: ORACLE-DELIVER (`solve_oracle(allow_imbalance=False, deliver_epsilon_kwh=...)`, stage `run_journal.py oracle_deliver`), bound `U_D`, second score `S_D = (J - J_L)/(U_D - J_L)` next to `S` | One oracle |
| oracle `deliver_splits` (v3: `[test]`) | R6: ORACLE-DELIVER, `U_D` and `S_D` on the listed splits only; `aggregate` requires `U_D` there and leaves it empty elsewhere (compute; author decision D7) | — |

Also added: per-episode `scheduled_kwh`, `metered_kwh`,
`short_imbalance_steps`, `long_imbalance_steps` (`run_episode`) and the
`delivery` block in the summaries; `PVBESS_PROTOCOL` selects the protocol for
every script; tests `tests/test_realism_v3.py`.

### Behaviour changes and their flags

| Flag (default) | New behaviour | Previous behaviour |
|---|---|---|
| `settlement` (`"v2"`) | Scheduled energy includes requested aFRR activation, `E_sch = (q + a+ r+ - a- r-) dt`; activation settled once (received for up, paid back for down) | `"v1"`: activation in the imbalance volume and paid again as activation |
| `metering_losses` (`True`) | Grid loss factor applied to settled energy | Computed, not settled |
| `battery_aux_drains` (`True`) | Auxiliary load drains the battery | It charged the battery |
| `directional_taper` (`True`) | SOC power taper limits only the direction approaching the bound | Limited both directions |
| `energy_limited_power` (`True`) | **New in 2.0.** Realised power is limited by the energy between the SOC bounds; an empty battery does not serve the auxiliary load | The SOC clip could create energy: a discharge just inside the taper margin drew up to about 64 kWh that the battery did not hold |
| `degradation_on_ac_power` (`True`) | **New in 2.0.** Degradation cost `c_thr * abs(p_bat) * dt` | On DC-side power including the auxiliary load |
| `calendar_days` (`True`) | Episodes are calendar delivery days | Raw 96-row slices |
| `truncate_at_day_end` (`True`) | Last step returns `truncated=True` | `terminated=True` and a zero observation |
| `random_start` (`True`) | Seeded `reset()` samples the day | Always row 0 |
| `info_filter` (`False`; `True` in the benchmark tasks) | **New in 2.0.** Observations contain only values published at decision time: intraday entries show the newest auction already published (IDA1, IDA2, IDA3), imbalance entries show the observable DAM price | Realised intraday and imbalance prices of the whole day were observable |
| `da_price_info` (`"realised"`) | **New in 2.0.** `"forecast"`: the D-1 layer sees a naive DAM forecast (`da_forecaster`: `prev_day` or `prev_week`) until it commits | Realised DAM prices |
| `pv_forecast_error_scale` (1.0) | **Changed in 2.0.** Scales the weather-forecast residual *before* the PV model | Scaled the PV-power residual after the model |
| `c_thr_eur_mwh` (0) | **New in 2.0.** Degradation cost per MWh of throughput | `degradation_eur_per_kwh` (still accepted) |
| reset option `activation_seed` (none) | **New in 2.0.** A seeded aFRR activation draw per episode, identical for every controller and the oracle | Activation columns of the dataset |

### Added

- Benchmark tasks `T1-Nominal` ... `T5-Combined` (`configs/tasks/`, registered
  as `PVBESS-<task>-v2`) and the journal protocol `configs/journal.yaml`
  (split Jan-Jul / Aug-Sep / Oct-Dec, one day per episode, SOC 0.5, 10
  activation seeds). T4 and T5 need the author's `c_thr` and refuse to build
  without it.
- Baselines `da-only` and `da-opt-id-mpc` (recombinations of existing layers).
- `FixedD1Wrapper` and `FlatDispatchWrapper` (the former `DispatchRLWrapper`
  is their composition); constrained mode with a cost signal.
- PPO-Lagrangian through OmniSafe, unmodified (`pv_bess_gym/rl/omnisafe_env.py`).
- Auction prices and publication times read from the raw files
  (`scripts/data/build_publication_sidecars.py`).
- Tests U1-U8 of the journal brief, step-log determinism, oracle dominance,
  full-year observation audit; `make test` writes `results/tests.json`.
- `make conformance` with a prescribed schedule -> `results/conformance.json`.
- Run metadata (git commit, package and solver versions, seed, wall-clock) for
  results files.

### Changed

- Oracle reformulated to be an upper bound by construction: maximum
  efficiency, untapered limits, free energy disposal, free PV curtailment,
  shortfall and reserve-violation penalties priced exactly; solved per day
  and activation seed; replay profit available (`replay_oracle`).
- Dataset builder: the zonal clearing price is read from LOAD/SUPPLY rows
  only. Cross-border rows sometimes carry the neighbouring price; averaging
  them in shifted 912 DAM and 560 intraday steps by at most 0.005 EUR/MWh.
- Safety projection layer uses the battery's own power and energy limits.

## 1.0.0 — 2026-11-12

First benchmark release. **This is a breaking release**: the default
simulator and the dataset both change, so results are not comparable with
v0.4. The v0.4 behaviour is kept behind a flag (see *Reproducing v0.4*).

### Breaking changes

- **Settlement.** Activated aFRR energy is settled once, as balancing energy,
  and removed from the imbalance volume. In v0.4 upward activations were paid
  twice (as imbalance and as activation energy). Downward activation energy is
  now paid back by the plant instead of being credited.
- **Metering losses.** The grid loss factor is applied to the settled energy;
  v0.4 computed it but settled the unmetered value.
- **Battery.** The auxiliary load now drains the battery (it charged it in
  v0.4), and the power taper near an SOC bound only limits the direction that
  approaches the bound (in v0.4 an empty battery could not be recharged).
- **Episodes.** An episode is a calendar delivery day. The two DST-change days
  are excluded, so day indices after 30 March differ from v0.4. Episodes end
  with `truncated=True` and a regular final observation instead of
  `terminated=True` and zeros.
- **Seeding.** `reset(seed=...)` samples the delivery day; v0.4 always
  started at the first row. Pass `options={"day": k}` for a fixed day.
- **Defaults.** `MarketConfig` penalty defaults now match the factory and CLI
  (100 EUR/kW, 20 EUR/MWh); they were ten times larger.
- **Dataset.** The benchmark dataset is built from HEnEx and IPTO
  publications and is no longer shipped. The bundled `example_data/` is the
  v0.4 sample, whose DAM, intraday and aFRR capacity prices are proxies.

### Added

- Perfect-foresight MILP oracle with a proven revenue upper bound
  (`pv_bess_gym.oracle`).
- Benchmark protocol: chronological train/validation/test split, weekly
  evaluation blocks, three difficulty tiers in YAML, benchmark score
  (`pv_bess_gym.benchmark`, `configs/`).
- Difficulty knobs in the environment: PV forecast error scale, seeded price
  forecast noise, intraday gate closure, degradation cost
  (`InformationConfig`, `make_unified_env`).
- RL baselines on Stable-Baselines3 (PPO, SAC, PPO with a safety projection
  layer) with observation/action normalisation wrappers (`pv_bess_gym.rl`).
- Config-driven experiment runner with resumable, parallel stages and CSV/JSON
  results (`scripts/run_experiment.py`), and one script per paper table and
  figure (`scripts/paper/`).
- Settlement validation against the publishers' raw files
  (`scripts/validation/validate_settlement.py`).
- Dataset provenance checks (`scripts/data/verify_dataset.py`).
- Unit tests for every settlement leg, SOC limits, gate closure, seeding, the
  oracle and the RL wrappers; GitHub Actions CI.
- Gymnasium registration as `PVBESSGreece-v1`.

### Changed

- All exogenous signals, including PV power, are pre-computed: the
  environment runs at about 16,000 steps per second instead of about 7.
- The D-1 optimisation is compiled once per agent and re-solved with new data
  (about 50 times faster, same solution).
- Dataset builder: prices are held constant over their market time unit
  instead of being interpolated; real aFRR capacity prices from IPTO ISP1
  results; latest published version of imbalance prices; `.xls` downloads.

### Reproducing v0.4

```python
env = make_unified_env(signals_path="example_data",
                       plant_config_path="example_data/station_athens.json",
                       legacy_v04=True)
```

reproduces the v0.4 simulator on the v0.4 data to the cent (regression-tested
on the three DA-OPT controllers).
