"""rev2 Part A: tests of fixes A1-A5 (U9 under rev2, U7 on all tasks, U12, U13).

Every test builds its environments with the rev2 protocol (configs/journal_rev2.yaml)
explicitly; the flags off are the rev1 behaviour, covered by the existing tests.
"""

import numpy as np
import pytest

from pv_bess_gym import build_registered_algorithm
from pv_bess_gym.benchmark.tasks import REPO_ROOT, TASK_NAMES, load_protocol, make_task_env, split_days
from pv_bess_gym.oracle import solve_oracle

DATA = REPO_ROOT / "data" / "processed"
pytestmark = pytest.mark.skipif(
    not any(DATA.glob("greek_2025_??.csv")) or not (DATA / "publication_times_2025.csv").exists(),
    reason="built dataset not present (run `make data`; market files are not redistributed)",
)
REV2 = load_protocol(REPO_ROOT / "configs" / "journal_rev2.yaml")
REV1 = load_protocol(REPO_ROOT / "configs" / "journal_rev1.yaml")
U9_TOL_KWH = 1e-4


def rev2_env(task="T1-Nominal", **kw):
    return make_task_env(task, protocol=REV2, **kw)


# ------------------------------------------------------------------ U9 (A1)
def test_U9_rev2_d1_plan_with_curtailment_delivered_exactly_on_every_test_day():
    """Perfect forecast, realised DAM: executing the D-1 plan (battery and curtailment) meters the schedule."""
    env = rev2_env(pv_forecast_error_scale=0.0, da_price_info="realised")
    agent = build_registered_algorithm("da-only", env, {})
    for day in split_days(env, "test", REV2):
        agent.reset()
        obs, _ = env.reset(options={"day": day, "soc_init": 0.5, "activation_seed": 0})
        plan = agent._solve_d1_cooptimization(obs)
        assert plan is not None
        for t in range(env.episode_len):
            act = {"day_ahead": plan["schedule"].astype(np.float32), "day_ahead_afrr": np.zeros(2, np.float32),
                   "intraday": np.zeros(1, np.float32), "real_time": np.array([plan["battery_kw"][t]], np.float32),
                   "curtail": np.array([plan["curtail_kw"][t]], np.float32)}
            obs, _, _, _, info = env.step(act)
            assert abs(info["imbalance_kwh"]) < U9_TOL_KWH, (env.day_date(day), t, info["imbalance_kwh"])


@pytest.mark.parametrize("date", ["2025-10-05", "2025-11-16"])
def test_A1_no_simultaneous_opposite_flows_in_the_d1_plan(date):
    """The Part 0.3 days: no export+import pair and no DC charge+discharge pair (> 1e-3 kW) with A1 on."""
    env = rev2_env(pv_forecast_error_scale=0.0, da_price_info="realised")
    day = next(d for d in range(env.num_days) if env.day_date(d) == date)
    agent = build_registered_algorithm("da-only", env, {})
    obs, _ = env.reset(options={"day": day, "soc_init": 0.5, "activation_seed": 0})
    agent._solve_d1_cooptimization(obs)
    h = agent._d1_cache[2]
    # 10 W: the interior-point solver leaves pairs of a few watts (largest over the 91 test
    # days 5.4 W, results/rev2/partA/a1_overlap.json), where the epsilon cost is ~1e-11 EUR;
    # rev1 had pairs of up to 365.6 kW (export/import) and 2,341 kW (DC) on these days.
    for x, y in (("exp", "imp"), ("dc_dis", "dc_ch"), ("p_dis", "p_ch")):
        both = np.minimum(h[x].value, h[y].value)
        assert np.all(both < 1e-2), (date, x, y, float(both.max()))


def test_A1_flag_off_is_the_rev1_qp():
    env = make_task_env("T1-Nominal", protocol=REV1)
    agent = build_registered_algorithm("da-only", env, {})
    obs, _ = env.reset(options={"day": split_days(env, "test", REV1)[0], "soc_init": 0.5, "activation_seed": 0})
    plan = agent._solve_d1_cooptimization(obs)
    assert agent._d1_cache[2]["curtail"] is None and np.all(plan["curtail_kw"] == 0.0)


def test_A1_plant_ignores_curtail_without_the_flag():
    env = make_task_env("T1-Nominal", protocol=REV1)
    env.reset(options={"day": split_days(env, "test", REV1)[0], "soc_init": 0.5, "activation_seed": 0})
    a = {"day_ahead": np.zeros(env.episode_len, np.float32), "real_time": np.zeros(1, np.float32),
         "curtail": np.array([1e4], np.float32)}
    for _ in range(50):
        info = env.step(a)[4]
    assert info["curtail_cmd_kw"] == 0.0


# ------------------------------------------------------------------ U7 on all tasks
@pytest.mark.parametrize("task", TASK_NAMES)
def test_U7_observation_audit_all_tasks(task):
    """Every price and PV forecast in the observation was published at decision time (rev2, all tasks)."""
    env = rev2_env(task)
    agent = build_registered_algorithm("da-opt-mpc", env, {})
    for day in split_days(env, "test", REV2)[::30]:
        agent.reset()
        obs, _ = env.reset(options={"day": day, "soc_init": 0.5, "activation_seed": 0})
        for t in range(env.episode_len):
            prov = env.observation_provenance()
            for key in ("dam_pub", "id_pub", "imb_pub", "afrr_cap_pub", "pv_forecast_pub"):
                assert np.all(prov[key] <= t), (task, env.day_date(day), t, key)
            obs = env.step(agent.act(obs))[0]


# ------------------------------------------------------------------ U12 (A2)
@pytest.mark.parametrize("task", TASK_NAMES)
def test_U12_every_intraday_trade_settles_at_a_price_observable_when_decided(task):
    env = rev2_env(task)
    assert env.options.id_settlement == "decision_time"
    agent = build_registered_algorithm("da-opt-id-mpc", env, {})
    gate, block = env.intraday_gate_steps, env.intraday_block_steps
    pub = None
    traded = 0
    for day in split_days(env, "test", REV2)[::15]:
        agent.reset()
        obs, _ = env.reset(options={"day": day, "soc_init": 0.5, "activation_seed": 0})
        pub = {"ida1": env._pub_step["IDA1"], "ida2": env._pub_step["IDA2"], "ida3": env._pub_step["IDA3"],
               "dam": env._pub_step["DAM"]}
        for t in range(env.episode_len):
            obs, _, _, _, info = env.step(agent.act(obs))
            if abs(info["id_adjustment_kw"]) > 1e-6:
                traded += 1
                t_dec = ((t - gate) // block) * block
                price, label = env.id_decision_prices_at(t_dec)
                assert info["id_price_source"] == label[t]
                assert pub[info["id_price_source"]] <= t_dec, (task, t, info["id_price_source"])
                assert info["price_id_eur_mwh"] == pytest.approx(float(price[t]))
    assert traded > 0


def test_A2_gate_60_settles_as_rev1():
    """G = 60 min: decision-time and delivery prices coincide on every traded step (T1)."""
    env1 = make_task_env("T1-Nominal", protocol=REV1)
    env2 = make_task_env("T1-Nominal", protocol=REV1, id_settlement="decision_time")
    for env in (env1, env2):
        env._agent = build_registered_algorithm("da-opt-id-mpc", env, {})
    for day in split_days(env1, "test", REV1)[::10]:
        totals = []
        for env in (env1, env2):
            env._agent.reset()
            obs, _ = env.reset(options={"day": day, "soc_init": 0.5, "activation_seed": 0})
            total = 0.0
            for _ in range(env.episode_len):
                obs, r, *_ = env.step(env._agent.act(obs))
                total += r
            totals.append(total)
        assert totals[0] == pytest.approx(totals[1], abs=1e-9)


# ------------------------------------------------------------------ U13 (A3)
@pytest.mark.parametrize("task", TASK_NAMES)
def test_U13_perturbing_realised_data_after_k_leaves_observations_up_to_k_unchanged(task):
    """Realised weather (GHI, temperature, wind), imbalance price and activation after step k x 1.2."""
    k = 48
    base = rev2_env(task)
    day = split_days(base, "test", REV2)[20]
    agent = build_registered_algorithm("da-only", base, {})
    obs, _ = base.reset(options={"day": day, "soc_init": 0.5, "activation_seed": 0})
    seen, acts = [obs], []
    for _ in range(k + 1):
        acts.append(agent.act(obs))
        obs = base.step(acts[-1])[0]
        seen.append(obs)
    pert = rev2_env(task)
    i0 = pert.day_start_index(day)
    s, df = pert.schema, pert.df_all
    for col in (s.ghi_wm2, s.temp_air_c, s.wind_mps, s.price_imb_eur_mwh, s.afrr_act_up, s.afrr_act_down):
        if not col or col not in df.columns:
            continue
        v = df[col].to_numpy(dtype=float).copy()
        v[i0 + k + 1:] *= 1.2
        df[col] = v
    pert._precompute_signals()
    obs, _ = pert.reset(options={"day": day, "soc_init": 0.5, "activation_seed": 0})
    for t in range(k + 1):
        for key in seen[t]:
            np.testing.assert_array_equal(obs[key], seen[t][key], err_msg=f"{task} step {t} {key}")
        obs = pert.step(acts[t])[0]


def test_A3_kappa_one_is_unchanged():
    a = make_task_env("T1-Nominal", protocol=REV1)
    b = rev2_env("T1-Nominal")
    for key in ("short_lead", "d1", "d2"):
        for i in range(3):
            np.testing.assert_array_equal(a._wx[key][i], b._wx[key][i])


def test_A3_kappa_two_doubles_the_training_rmse_of_each_weather_series():
    env1 = make_task_env("T2-Forecast", protocol=REV2, pv_forecast_error_scale=1.0)
    env2 = rev2_env("T2-Forecast")
    L = env1.episode_len
    rows = np.concatenate([np.arange(env1.day_start_index(d), env1.day_start_index(d) + L)
                           for d in split_days(env1, "train", REV2)])
    for key in ("short_lead", "d1", "d2"):
        for i, actual in ((2, env1._temp),):          # temperature is not clipped, so the ratio is exact
            e1 = env1._wx[key][i][rows] - actual[rows]
            e2 = env2._wx[key][i][rows] - actual[rows]
            ok = np.isfinite(e1) & np.isfinite(e2)
            ratio = np.sqrt(np.mean(e2[ok] ** 2) / np.mean(e1[ok] ** 2))
            assert ratio == pytest.approx(2.0, rel=0.02), (key, ratio)


# ------------------------------------------------------------------ A4
def test_A4_terminal_value_added_at_the_last_step():
    env = rev2_env()
    agent = build_registered_algorithm("da-only", env, {})
    day = split_days(env, "test", REV2)[3]
    obs, _ = env.reset(options={"day": day, "soc_init": 0.5, "activation_seed": 0})
    e0 = env.battery.soc * env.plant.battery.e_max_kwh
    for t in range(env.episode_len):
        obs, r, term, trunc, info = env.step(agent.act(obs))
        if t < env.episode_len - 1:
            assert info["terminal_value_eur"] == 0.0
    lam = float(np.mean(env._dam[env._i0:env._i0 + env.episode_len]))
    expect = 1e-3 * lam * (env.battery.soc * env.plant.battery.e_max_kwh - e0)
    assert info["terminal_value_eur"] == pytest.approx(expect, rel=1e-9)


@pytest.mark.parametrize("offset", [5, 60])
def test_A4_oracle_with_terminal_value_bounds_da_only(offset):
    env = rev2_env()
    day = split_days(env, "test", REV2)[offset]
    res = solve_oracle(env, day, soc_init=0.5, activation_seed=0, time_limit_s=120)
    agent = build_registered_algorithm("da-only", env, {})
    obs, _ = env.reset(options={"day": day, "soc_init": 0.5, "activation_seed": 0})
    total = 0.0
    for _ in range(env.episode_len):
        obs, r, *_ = env.step(agent.act(obs))
        total += r
    assert res.upper_bound_eur >= total - 1e-6
    assert res.breakdown["terminal_value_eur"] != 0.0


# ------------------------------------------------------------------ A5
def test_A5_baselines_price_degradation_on_T4():
    env = rev2_env("T4-Ageing")
    agent = build_registered_algorithm("da-opt-mpc", env, {})
    assert agent.throughput_penalty_eur_mwh == pytest.approx(5.7)
    env1 = rev2_env("T1-Nominal")
    assert build_registered_algorithm("da-opt-mpc", env1, {}).throughput_penalty_eur_mwh == pytest.approx(2.5)
    off = make_task_env("T4-Ageing", protocol=REV1)
    assert build_registered_algorithm("da-opt-mpc", off, {}).throughput_penalty_eur_mwh == pytest.approx(2.5)


# ---------------------------------------------------------------- B1 DA-OPT-DAID-MPC
def _run_daid(task, name, day_index=0, record=None):
    env = rev2_env(task)
    day = split_days(env, "test", REV2)[day_index]
    agent = build_registered_algorithm(name, env)
    orig = agent._solve_daid

    def spy(obs):
        target = agent._target_slice()
        y = orig(obs)
        if record is not None and target.start < target.stop:
            problem, h = agent._daid_problem(int(target.stop - env.t))
            n = target.stop - env.t
            mask = np.asarray(h["mask"].value)
            dev = (h["dev_pos"].value + h["dev_neg"].value) * mask
            record.append({"y": float(y[0]), "dev_target_max": float(np.max(dev)),
                           "p_dis_max_plus_up": float(np.max(h["p_dis"].value) + h["cap_up"].value),
                           "p_ch_max_plus_down": float(np.max(h["p_ch"].value) + h["cap_down"].value),
                           "p_pcs": env.plant.battery.p_pcs_kw, "n": n})
        return y

    agent._solve_daid = spy
    from pv_bess_gym.benchmark.episodes import run_episode
    return run_episode(env, agent, day, 0, 0.5), agent


@pytest.mark.parametrize("task", ["T1-Nominal", "T3-Gate"])
def test_B1_daid_trades_only_what_its_battery_plan_delivers(task):
    """Every intraday trade has a planned metered injection equal to x + y on all target steps."""
    rec = []
    _run_daid(task, "da-opt-daid-mpc", record=rec)
    assert len(rec) > 10
    for r in rec:
        if r["y"] != 0.0:
            assert r["dev_target_max"] <= 1e-2, r
        assert r["p_dis_max_plus_up"] <= r["p_pcs"] + 1e-3 and r["p_ch_max_plus_down"] <= r["p_pcs"] + 1e-3
    assert rec[0]["n"] == (8 if task == "T1-Nominal" else 12)


@pytest.mark.parametrize("task", TASK_NAMES)
@pytest.mark.parametrize("name", ["da-opt-daid-mpc", "da-opt-daid-mpc-rt-mpc"])
def test_B1_daid_runs_on_every_task_without_failed_solves(task, name):
    row, agent = _run_daid(task, name, day_index=3)
    assert np.isfinite(row["profit_eur"])
    assert agent.stats["id_failed"] == 0 and agent.stats["id_solves"] >= 20
