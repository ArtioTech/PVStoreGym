"""Unit tests U10 and U11 (Table 8 of the manuscript; brief 2, D5), protocol rev2, code 2.2.0."""

import numpy as np
import pytest

from pv_bess_gym import build_registered_algorithm
from pv_bess_gym.benchmark.episodes import run_episode
from pv_bess_gym.benchmark.tasks import REPO_ROOT, load_protocol, make_task_env, split_days
from pv_bess_gym.oracle import solve_oracle

DATA = REPO_ROOT / "data" / "processed"
pytestmark = pytest.mark.skipif(
    not any(DATA.glob("greek_2025_??.csv")) or not (DATA / "publication_times_2025.csv").exists(),
    reason="built dataset not present (run `make data`; market files are not redistributed)",
)
REV2 = load_protocol(REPO_ROOT / "configs" / "journal_rev2.yaml")


# ---------------------------------------------------------------------- U10
@pytest.mark.parametrize("task", ["T2-Forecast", "T5-Combined"])
def test_U10_forecast_degradation_rmse_is_kappa_times_on_the_training_split(task):
    """RMSE(f') = kappa * RMSE(f) on the training split within 1%, for every degraded weather series.

    f is the archived forecast (kappa = 1), f' the series the kappa = 2 environment observes. The
    degraded series are GHI, air temperature and wind per lead; PV is computed from them by the PV
    model and is not itself a degraded series.
    """
    e1 = make_task_env(task, protocol=REV2, pv_forecast_error_scale=1.0)
    e2 = make_task_env(task, protocol=REV2)
    kappa = float(e2.information.pv_forecast_error_scale)
    assert kappa == 2.0
    L = e1.episode_len
    rows = np.concatenate([np.arange(e1.day_start_index(d), e1.day_start_index(d) + L)
                           for d in split_days(e1, "train", REV2)])
    cases = [(key, name, e1._wx[key][i], e2._wx[key][i], actual)
             for key in ("short_lead", "d1", "d2")
             for i, name, actual in ((1, "ghi", e1._ghi), (2, "temp", e1._temp))]
    cases.append(("short_lead", "wind", e1._wind_f, e2._wind_f, e1._wind))
    for key, name, f, fp, a in cases:
        ok = rows[np.isfinite(f[rows]) & np.isfinite(fp[rows]) & np.isfinite(a[rows])]
        ratio = np.sqrt(np.mean((fp[ok] - a[ok]) ** 2) / np.mean((f[ok] - a[ok]) ** 2))
        assert ratio == pytest.approx(kappa, rel=0.01), (key, name, ratio)


# ---------------------------------------------------------------------- U11
@pytest.mark.parametrize("task", ["T1-Nominal", "T3-Gate"])
def test_U11_oracle_ordering_on_two_days_and_two_seeds(task):
    """U_D <= U and J_DA-ONLY <= U_D on 2 test days x 2 activation seeds.

    U_D bounds policies that deliver their schedule exactly, so it bounds DA-ONLY only where
    DA-ONLY earns no imbalance revenue (Table 8, note b). The sample is therefore the first two
    test days on which DA-ONLY has imbalance revenue <= 0 under both activation seeds.
    """
    env = make_task_env(task, protocol=REV2)
    soc = float(REV2["episode"]["soc_init"])
    limit, gap = float(REV2["oracle"]["time_limit_s"]), float(REV2["oracle"]["mip_rel_gap"])
    agent = build_registered_algorithm("da-only", env)
    sample = []
    for day in split_days(env, "test", REV2):
        rows = {seed: run_episode(env, agent, day, seed, soc) for seed in (0, 1)}
        if all(r["imbalance_eur"] <= 0.0 for r in rows.values()):
            sample.append((day, rows))
        if len(sample) == 2:
            break
    assert len(sample) == 2, "fewer than two test days without DA-ONLY imbalance revenue"
    for day, rows in sample:
        for seed, row in rows.items():
            u = solve_oracle(env, day, soc_init=soc, activation_seed=seed, time_limit_s=limit, mip_rel_gap=gap)
            ud = solve_oracle(env, day, soc_init=soc, activation_seed=seed, allow_imbalance=False,
                              deliver_epsilon_kwh=float(REV2["oracle"]["deliver_epsilon_kwh"]),
                              time_limit_s=limit, mip_rel_gap=gap)
            assert ud.upper_bound_eur <= u.upper_bound_eur + 1e-6, (day, seed)
            assert row["profit_eur"] <= ud.upper_bound_eur + 1e-6, (day, seed, row["profit_eur"], ud.upper_bound_eur)
