"""rev2 A6: the statistics behind every confidence interval of the paper.

    .venv/bin/python scripts/stats_rev2.py [--protocol configs/journal_rev1.yaml] [--split test]

Reads ``results/<results_subdir>/benchmark_<task>.csv`` of the protocol and writes
``stats_rev2_<split>.json`` and ``stats_rev2_<split>.md`` next to it.

IQM of S (and of S_D where present)
    Interquartile mean (25 % trimmed mean) of the valid episode scores. 95 % CI
    from a clustered bootstrap: each replicate resamples delivery days with
    replacement and keeps all activation seeds of a drawn day. For RL
    controllers it also resamples the training seeds with replacement (two
    levels: days x training seeds), keeping every activation seed of each drawn
    (day, training seed) pair.

Paired comparison with DA-ONLY
    Per delivery day, the difference ``controller - DA-ONLY`` of the mean profit
    and of the mean score S over the day's episodes (RL: averaged over training
    seeds and activation seeds). Reported: the mean difference over days, a 95 %
    day-bootstrap CI, the Wilcoxon signed-rank p-value of the day differences
    (two-sided, zero differences dropped: ``zero_method="wilcox"``), and the
    Holm-adjusted p-value across the controllers of a task.

Mean daily profit
    Mean over days of the day means, 95 % CI from the same two-level bootstrap
    (brief 2: training seeds, then days; for single-seed controllers days only).
    The paired differences with DA-ONLY use it too.

Risk and plant state (brief 2)
    CVaR 5 % of the episode profit (mean of the worst 5 % of episodes, the
    boundary episode counted fractionally), mean final
    SOC, and the number and share of episodes with penalties > 0, each with the
    two-level bootstrap CI.

Bootstrap: 5,000 replicates, ``numpy.random.default_rng(0)``, percentile intervals.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REPS = int(os.environ.get("STATS_REPS", 5000))
SEED = 0
REFERENCE = "da-only"
ORDER = ["da-only", "da-opt-rbc", "da-opt-rt-mpc", "da-opt-id-mpc", "da-opt-mpc", "da-opt-daid-mpc",
         "da-opt-daid-mpc-rt-mpc", "da-opt-ppo", "da-opt-sac", "da-opt-ppol", "da-opt-daid-resppo"]


def iqm(x: np.ndarray) -> float:
    return float(stats.trim_mean(np.asarray(x, dtype=float), 0.25)) if len(x) else float("nan")


def clustered_iqm(frame: pd.DataFrame, column: str, rng: np.random.Generator) -> dict:
    """IQM of ``column`` with the day (x training seed) clustered bootstrap."""
    frame = frame[np.isfinite(frame[column].to_numpy(dtype=float))]
    if frame.empty:
        return {"value": None, "ci95": None, "n_episodes": 0}
    days = np.sort(frame.day.unique())
    seeds = np.sort(frame.rl_seed.unique())
    groups = {key: g[column].to_numpy(dtype=float) for key, g in frame.groupby(["day", "rl_seed"])}
    draws = np.empty(REPS)
    for r in range(REPS):
        dd = days[rng.integers(len(days), size=len(days))]
        ss = seeds[rng.integers(len(seeds), size=len(seeds))] if len(seeds) > 1 else seeds
        parts = [groups[(d, s)] for d in dd for s in ss if (d, s) in groups]
        draws[r] = iqm(np.concatenate(parts))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"value": iqm(frame[column].to_numpy(dtype=float)), "ci95": [float(lo), float(hi)],
            "n_episodes": int(len(frame)), "n_days": int(len(days)), "n_training_seeds": int(len(seeds))}


def two_level(frame: pd.DataFrame, column: str, kind: str, rng: np.random.Generator) -> dict:
    """Two-level clustered bootstrap: draw training seeds, then days, with replacement; a drawn
    (seed, day) keeps all its activation seeds. Implemented with multiplicity weights.

    kind: ``day_mean`` (mean over days of the day means), ``episode_mean`` (mean over
    episodes) or ``cvar5`` (mean of the worst 5 % episodes).
    """
    frame = frame[np.isfinite(frame[column].to_numpy(dtype=float))]
    if frame.empty:
        return {"value": None, "ci95": None}
    seeds, days = np.sort(frame.rl_seed.unique()), np.sort(frame.day.unique())
    si = np.searchsorted(seeds, frame.rl_seed.to_numpy())
    di = np.searchsorted(days, frame.day.to_numpy())
    x = frame[column].to_numpy(dtype=float)
    total = np.zeros((len(seeds), len(days)))
    count = np.zeros((len(seeds), len(days)))
    np.add.at(total, (si, di), x)
    np.add.at(count, (si, di), 1.0)
    order = np.argsort(x)
    xs, s_sorted, d_sorted = x[order], si[order], di[order]

    def stat(ws: np.ndarray, wd: np.ndarray) -> float:
        if kind == "day_mean":
            num, den = ws @ total, ws @ count
            ok = (den > 0) & (wd > 0)
            return float(np.sum(wd[ok] * num[ok] / den[ok]) / np.sum(wd[ok]))
        if kind == "episode_mean":
            return float((ws @ total @ wd) / (ws @ count @ wd))
        w = ws[s_sorted] * wd[d_sorted]                       # cvar5 on weighted episodes
        cum = np.cumsum(w)
        cut = 0.05 * cum[-1]
        k = int(np.searchsorted(cum, cut))
        take = w[:k + 1].copy()
        take[-1] = cut - (cum[k - 1] if k > 0 else 0.0)       # fractional last episode (Rockafellar-Uryasev)
        return float(np.sum(take * xs[:k + 1]) / cut)

    ones_s, ones_d = np.ones(len(seeds)), np.ones(len(days))
    draws = np.empty(REPS)
    for r in range(REPS):
        ws = np.bincount(rng.integers(len(seeds), size=len(seeds)), minlength=len(seeds)).astype(float) \
            if len(seeds) > 1 else ones_s
        wd = np.bincount(rng.integers(len(days), size=len(days)), minlength=len(days)).astype(float)
        draws[r] = stat(ws, wd)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"value": stat(ones_s, ones_d), "ci95": [float(lo), float(hi)],
            "n_days": int(len(days)), "n_training_seeds": int(len(seeds))}


def paired_two_level(rows: pd.DataFrame, ref_by_day: pd.Series, column: str, rng: np.random.Generator) -> dict:
    """Controller - DA-ONLY per day (DA-ONLY: day mean); two-level bootstrap over the controller's
    training seeds and the days."""
    f = rows[rows.day.isin(ref_by_day.index)].copy()
    f["_diff"] = f[column].to_numpy(dtype=float) - ref_by_day.reindex(f.day).to_numpy(dtype=float)
    return two_level(f, "_diff", "day_mean", rng)


def day_bootstrap(values: np.ndarray, rng: np.random.Generator) -> dict:
    values = np.asarray(values, dtype=float)
    draws = values[rng.integers(len(values), size=(REPS, len(values)))].mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"value": float(values.mean()), "ci95": [float(lo), float(hi)], "n_days": int(len(values))}


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    keys = [k for k in pvalues if np.isfinite(pvalues[k])]
    order = sorted(keys, key=lambda k: pvalues[k])
    m, running, out = len(order), 0.0, {}
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[k]))
        out[k] = running
    return out


def summarise_task(df: pd.DataFrame) -> dict:
    out: dict = {"controllers": {}}
    controllers = [c for c in ORDER if c in set(df.controller)] + sorted(set(df.controller) - set(ORDER))
    valid = df[df.score_valid.astype(bool)] if "score_valid" in df else df
    ref_profit = df[df.controller == REFERENCE].groupby("day").profit_eur.mean()
    ref_score = valid[valid.controller == REFERENCE].groupby("day").score.mean()
    pvals_profit, pvals_score = {}, {}
    for c in controllers:
        rng = np.random.default_rng(SEED)
        rows, vrows = df[df.controller == c], valid[valid.controller == c]
        entry = {"n_episodes": int(len(rows)), "n_valid": int(len(vrows)),
                 "iqm_score": clustered_iqm(vrows, "score", rng),
                 "mean_daily_profit_eur": two_level(rows, "profit_eur", "day_mean", rng),
                 "cvar5_profit_eur": two_level(rows, "profit_eur", "cvar5", rng),
                 "mean_final_soc": two_level(rows, "final_soc", "episode_mean", rng),
                 "penalty_episodes": int((rows.penalties_eur > 0).sum()),
                 "penalty_episode_share": two_level(rows.assign(_pen=(rows.penalties_eur > 0).astype(float)),
                                                    "_pen", "episode_mean", rng)}
        if "score_D" in vrows and vrows.score_D.notna().any():
            vd = rows[rows.get("score_D_valid", pd.Series(False, index=rows.index)).astype(bool)]
            entry["iqm_score_D"] = clustered_iqm(vd, "score_D", rng)
        if c != REFERENCE:
            for name, src, ref, store in (("profit_eur", rows, ref_profit, pvals_profit),
                                          ("score", vrows, ref_score, pvals_score)):
                column = "profit_eur" if name == "profit_eur" else "score"
                diff = (src.groupby("day")[column].mean() - ref).dropna()
                nz = diff[np.abs(diff) > 0]
                p = float(stats.wilcoxon(nz.to_numpy(), zero_method="wilcox").pvalue) if len(nz) >= 2 else float("nan")
                store[c] = p
                entry[f"paired_{name}_vs_da_only"] = {**paired_two_level(src, ref, column, rng), "wilcoxon_p": p,
                                                      "n_nonzero_days": int(len(nz))}
        out["controllers"][c] = entry
    for name, pv in (("profit_eur", pvals_profit), ("score", pvals_score)):
        for c, p in holm(pv).items():
            out["controllers"][c][f"paired_{name}_vs_da_only"]["holm_p"] = p
    return out


def fmt_ci(e: dict | None, digits: int = 4) -> str:
    if not e or e.get("value") is None:
        return "–"
    v, (lo, hi) = e["value"], e["ci95"]
    return f"{v:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=None, help="protocol file (default: $PVBESS_PROTOCOL or configs/journal.yaml)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--tasks", nargs="*", default=None)
    args = ap.parse_args()
    if args.protocol:
        os.environ["PVBESS_PROTOCOL"] = args.protocol
    from pv_bess_gym.benchmark.tasks import TASK_NAMES, results_root

    root = results_root()
    result, lines = {"reps": REPS, "seed": SEED, "split": args.split, "results_root": str(root.relative_to(ROOT)), "tasks": {}}, []
    for task in args.tasks or TASK_NAMES:
        path = root / f"benchmark_{task}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df = df[df.split == args.split]
        res = summarise_task(df)
        result["tasks"][task] = res
        lines += [f"\n## {task} ({args.split})\n",
                  "| Controller | IQM S [95% CI, day x seed cluster] | Mean daily profit [EUR] | Δ profit vs DA-ONLY [EUR/day] | p (Wilcoxon) | p (Holm) | Δ S vs DA-ONLY | p (Wilcoxon) | p (Holm) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for c, e in res["controllers"].items():
            pp, ps = e.get("paired_profit_eur_vs_da_only"), e.get("paired_score_vs_da_only")
            lines.append(f"| {c} | {fmt_ci(e['iqm_score'])} | {fmt_ci(e['mean_daily_profit_eur'], 2)} | "
                         f"{fmt_ci(pp, 2) if pp else '–'} | {pp['wilcoxon_p']:.3g} | {pp['holm_p']:.3g} | " if pp else
                         f"| {c} | {fmt_ci(e['iqm_score'])} | {fmt_ci(e['mean_daily_profit_eur'], 2)} | – | – | – | ")
            lines[-1] += (f"{fmt_ci(ps)} | {ps['wilcoxon_p']:.3g} | {ps['holm_p']:.3g} |" if ps else "– | – | – |")
        lines += ["", "| Controller | IQM S_D [95% CI] | CVaR 5% profit [EUR] | Mean final SOC | Penalty episodes (share) |",
                  "|---|---|---|---|---|"]
        for c, e in res["controllers"].items():
            lines.append(f"| {c} | {fmt_ci(e.get('iqm_score_D'))} | {fmt_ci(e['cvar5_profit_eur'], 2)} | "
                         f"{fmt_ci(e['mean_final_soc'], 3)} | {e['penalty_episodes']} ({fmt_ci(e['penalty_episode_share'], 3)}) |")
    (root / f"stats_rev2_{args.split}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (root / f"stats_rev2_{args.split}.md").write_text(
        f"# A6 statistics, {result['results_root']}, split {args.split}\n\nGenerated by scripts/stats_rev2.py "
        f"({REPS} replicates, seed {SEED}).\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
