"""Turn the clean tables into one modelling table: one row per region per month.

Every feature is something you would know at the end of month t. The target is what
happens next: the real house price change over the following 12 months.
"""
import numpy as np
import pandas as pd

HORIZON = 12  # months ahead we predict


def make_ml_table(national: pd.DataFrame, regional: pd.DataFrame, drop_ni: bool = True) -> pd.DataFrame:
    nat = national.set_index("month").sort_index()
    r = regional.copy()
    if drop_ni:  # no seasonally adjusted series and a quarterly index
        r = r[r["area"] != "Northern Ireland"]
    lp = r.pivot(index="month", columns="area", values="log_real_price").sort_index()

    # National features (same for every region in a month)
    f_nat = pd.DataFrame(index=nat.index)
    f_nat["mortgage_rate"] = nat["mortgage_rate"]
    f_nat["bank_rate"] = nat["bank_rate"]
    f_nat["mortgage_change_3m"] = nat["mortgage_rate"].diff(3)
    f_nat["mortgage_change_12m"] = nat["mortgage_rate"].diff(12)
    f_nat["bank_rate_change_12m"] = nat["bank_rate"].diff(12)
    f_nat["spread"] = nat["mortgage_rate"] - nat["bank_rate"]
    f_nat["cpi_rate"] = nat["cpi_rate"]

    rows = []
    rel = lp.sub(lp.mean(axis=1), axis=0)  # region price vs average of regions, in logs
    for a in lp.columns:
        s = lp[a]
        d = pd.DataFrame(index=lp.index)
        d["area"] = a
        d["growth_3m"] = 100 * (s - s.shift(3))
        d["growth_12m"] = 100 * (s - s.shift(12))
        d["price_vs_avg"] = rel[a]
        d["target_next_12m"] = 100 * (s.shift(-HORIZON) - s)
        rows.append(d)
    t = pd.concat(rows).join(f_nat, how="left")
    t["stretch_x_rate_change"] = t["price_vs_avg"] * t["mortgage_change_12m"]
    t = t.reset_index().rename(columns={"index": "month"})
    t["year"] = t["month"].dt.year
    return t


FEATURES_RATES = ["mortgage_rate", "bank_rate", "mortgage_change_3m", "mortgage_change_12m",
                  "bank_rate_change_12m", "spread", "stretch_x_rate_change"]
FEATURES_OTHER = ["growth_3m", "growth_12m", "price_vs_avg", "cpi_rate", "area"]
FEATURES = FEATURES_OTHER + FEATURES_RATES
