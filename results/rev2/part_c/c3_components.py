"""C3: profit components, per-day episodes vs SOC carried, T1 test (saved episodes only).

    .venv/bin/python results/rev2/part_c/c3_components.py   -> c3_components_T1.csv
"""
from pathlib import Path

import pandas as pd

P = Path(__file__).resolve().parent
K = ["dam_eur", "id_eur", "afrr_capacity_eur", "afrr_activation_eur", "imbalance_eur", "degradation_eur",
     "penalties_eur", "terminal_value_eur", "profit_eur"]
X = K + ["shortfall_mwh", "final_soc"]
c3 = pd.concat([pd.read_csv(f) for f in (P / "c3/T1-Nominal").glob("*/*.csv")])
b = pd.read_csv(P.parent / "benchmark_T1-Nominal.csv")
b = b[b.split == "test"]
out = pd.concat({"per_day": b.groupby("controller")[X].mean(), "carried": c3.groupby("controller")[X].mean()})
out.index.names = ["protocol", "controller"]
out["residual"] = out[K[:5]].sum(axis=1) - out.degradation_eur - out.penalties_eur + out.terminal_value_eur - out.profit_eur
out.to_csv(P / "c3_components_T1.csv")
print(out.round(2).to_string())
print("\ncarried - per_day"); print((out.loc["carried"] - out.loc["per_day"]).round(2).to_string())
