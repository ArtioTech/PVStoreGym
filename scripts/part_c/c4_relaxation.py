"""Brief 1/2, C4 (oracle relaxation), per task on the test split, from ``benchmark_<task>.csv``:

- ``(U - U_rep) / U`` (mean, median, 90th percentile, max over the oracle episodes);
- IQM of S computed with U, with U_rep and with the incumbent U_incumbent as the upper anchor
  (S = (J - J_L) / (anchor - J_L); valid where anchor - J_L >= the protocol's min range),
  95 % CI from the day (x training seed) clustered bootstrap of ``scripts/stats_rev2.py``;
- the MIP gap distribution (median, 90th percentile, max).

    PVBESS_PROTOCOL=configs/journal_rev2.yaml .venv/bin/python scripts/part_c/c4_relaxation.py
Writes ``results/<subdir>/part_c/c4_relaxation.json`` and ``.md``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import stats_rev2  # noqa: E402
from pv_bess_gym.benchmark.tasks import TASK_NAMES, load_protocol, results_root  # noqa: E402


def main() -> None:
    proto, root = load_protocol(), results_root()
    min_range = float(proto["score"]["min_range_eur"])
    out, lines = {}, []
    for task in TASK_NAMES:
        path = root / f"benchmark_{task}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df = df[df.split == "test"]
        ep = df.drop_duplicates(["day", "activation_seed"])
        rel = ((ep.U - ep.U_rep) / ep.U).to_numpy(dtype=float)
        gap = ep.mip_gap.to_numpy(dtype=float)
        entry = {"n_oracle_episodes": int(len(ep)),
                 "relaxation_gap": {"mean": float(np.nanmean(rel)), "median": float(np.nanmedian(rel)),
                                    "p90": float(np.nanpercentile(rel, 90)), "max": float(np.nanmax(rel))},
                 "mip_gap": {"median": float(np.nanmedian(gap)), "p90": float(np.nanpercentile(gap, 90)),
                             "max": float(np.nanmax(gap)), "n_zero": int((gap == 0).sum())},
                 "iqm_S": {}}
        for c in [c for c in stats_rev2.ORDER if c in set(df.controller)]:
            rows = df[df.controller == c]
            entry["iqm_S"][c] = {}
            for name, anchor in (("U", "U"), ("U_rep", "U_rep"), ("incumbent", "U_incumbent")):
                rng = np.random.default_rng(stats_rev2.SEED)
                rng_ = (rows[anchor] - rows.J_L)
                f = rows[rng_ >= min_range].assign(_s=lambda r: (r.profit_eur - r.J_L) / (r[anchor] - r.J_L))
                entry["iqm_S"][c][name] = stats_rev2.clustered_iqm(f, "_s", rng)
        out[task] = entry
        r, g = entry["relaxation_gap"], entry["mip_gap"]
        lines += [f"\n## {task} (test)\n",
                  f"(U − U_rep)/U: mean {r['mean']:.4g}, median {r['median']:.4g}, p90 {r['p90']:.4g}, max {r['max']:.4g} "
                  f"({entry['n_oracle_episodes']} episodes). MIP gap: median {g['median']:.3g}, p90 {g['p90']:.3g}, "
                  f"max {g['max']:.3g}.\n",
                  "| Controller | IQM S (U) | IQM S (U_rep) | IQM S (incumbent) |", "|---|---|---|---|"]
        for c, e in entry["iqm_S"].items():
            lines.append(f"| {c} | {stats_rev2.fmt_ci(e['U'])} | {stats_rev2.fmt_ci(e['U_rep'])} | {stats_rev2.fmt_ci(e['incumbent'])} |")
    dest = root / "part_c"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "c4_relaxation.json").write_text(json.dumps(out, indent=2))
    (dest / "c4_relaxation.md").write_text("# C4 oracle relaxation (scripts/part_c/c4_relaxation.py)\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
