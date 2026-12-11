"""Build the clean datasets for the UK rate-hikes project.

Run from anywhere:  python src/build_dataset.py
Writes three tables to data/processed/:
  national_monthly.csv  one row per month: Bank Rate, mortgage rate, CPI, UK and England real prices
  regional_monthly.csv  one row per region per month (12 non-overlapping regions/nations)
  regional_exposure.csv one row per region: pre-hike measures of how stretched buyers were
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Raw downloads live in data/raw/ (see data/raw/README.md)
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

FILES = {
    "prices": "Average-prices-2026-08.csv",                            # UK HPI average prices, to Aug 2026
    "hpi_full": "UK-HPI-full-file-2025-12.csv",                        # UK HPI full file (sales by funding type)
    "bank_rate": "Bank Rate history and data  Bank of England Database.csv",
    "cpi": "Consumer Price Inflation CPI).csv",                        # ONS MM23
}
MORTGAGE_FILE = ROOT / "data" / "mortgage_rate_2yr_75ltv_IUMBV34_1995_2026.csv"

# One geography level only: 9 English regions + Wales, Scotland, Northern Ireland.
# These do not overlap, so no sale is counted twice.
REGIONS = {
    "E12000001": "North East", "E12000002": "North West", "E12000003": "Yorkshire & Humber",
    "E12000004": "East Midlands", "E12000005": "West Midlands", "E12000006": "East of England",
    "E12000007": "London", "E12000008": "South East", "E12000009": "South West",
    "W92000004": "Wales", "S92000003": "Scotland", "N92000002": "Northern Ireland",
}
NATIONAL = {"K02000001": "UK", "E92000001": "England"}


def load_bank_rate() -> pd.DataFrame:
    """Monthly Bank Rate in force at the end of each month (from the list of change dates)."""
    b = pd.read_csv(RAW / FILES["bank_rate"])
    b.columns = ["date", "bank_rate"]
    b["date"] = pd.to_datetime(b["date"], format="%d %b %y")
    b["bank_rate"] = pd.to_numeric(b["bank_rate"], errors="coerce")
    b = b.dropna().drop_duplicates().sort_values("date")
    months = pd.period_range("1995-01", "2026-12", freq="M")
    ends = pd.DataFrame({"month": months, "month_end": months.to_timestamp(how="end").normalize()})
    m = pd.merge_asof(ends, b, left_on="month_end", right_on="date", direction="backward")
    return m[["month", "bank_rate"]]


def load_mortgage() -> pd.DataFrame:
    """BoE IUMBV34: quoted 2-year fixed mortgage rate, 75% LTV, monthly, 1995 onwards."""
    m = pd.read_csv(MORTGAGE_FILE)
    m["month"] = pd.PeriodIndex(m["month"], freq="M")
    return m


def load_cpi() -> pd.DataFrame:
    """ONS CPI index (D7BT, 2015=100) and annual rate (D7G7), monthly."""
    raw = pd.read_csv(RAW / FILES["cpi"], header=None, low_memory=False)
    codes = raw.iloc[1]
    cols = {"D7BT": "cpi_index", "D7G7": "cpi_rate"}
    keep = [0] + [codes[codes == c].index[0] for c in cols]
    c = raw.iloc[:, keep].copy()
    c.columns = ["period", *cols.values()]
    c = c[c["period"].astype(str).str.match(r"^\d{4} [A-Z]{3}$")].copy()
    c["month"] = pd.to_datetime(c["period"], format="%Y %b").dt.to_period("M")
    for k in cols.values():
        c[k] = pd.to_numeric(c[k], errors="coerce")
    return c.dropna(subset=["cpi_index"]).drop_duplicates("month")[["month", *cols.values()]]


def load_prices(cpi: pd.DataFrame) -> pd.DataFrame:
    """Seasonally adjusted average prices by area, deflated to real prices (Aug 2026 pounds)."""
    p = pd.read_csv(RAW / FILES["prices"])
    p = p[p["Area_Code"].isin({**REGIONS, **NATIONAL})].copy()
    p["area"] = p["Area_Code"].map({**REGIONS, **NATIONAL})
    p["month"] = pd.to_datetime(p["Date"]).dt.to_period("M")
    p = p.drop_duplicates(["month", "Area_Code"])
    # Northern Ireland has no seasonally adjusted series (its index is quarterly), so use
    # the unadjusted price there and flag it.
    p["price_nominal"] = p["Average_Price_SA"].fillna(p["Average_Price"].where(p["area"] == "Northern Ireland"))
    p["seasonally_adjusted"] = p["Average_Price_SA"].notna()
    p = p.dropna(subset=["price_nominal"]).merge(cpi[["month", "cpi_index"]], on="month", how="inner")
    base = cpi.loc[cpi["month"] == p["month"].max(), "cpi_index"].iloc[0]
    p["price_real"] = p["price_nominal"] * base / p["cpi_index"]
    p["log_real_price"] = np.log(p["price_real"])
    return p[["month", "area", "price_nominal", "price_real", "log_real_price", "seasonally_adjusted"]]


def load_exposure(prices: pd.DataFrame) -> pd.DataFrame:
    """Pre-hike (2021) measures of how exposed / stretched buyers were in each region."""
    h = pd.read_csv(RAW / FILES["hpi_full"],
                    usecols=["Date", "AreaCode", "CashSalesVolume", "MortgageSalesVolume"])
    h["Date"] = pd.to_datetime(h["Date"], format="%d/%m/%Y")
    h = h[h["AreaCode"].isin(REGIONS) & (h["Date"].dt.year == 2021)]
    g = h.groupby("AreaCode")[["CashSalesVolume", "MortgageSalesVolume"]].sum(min_count=1)
    g["mortgage_share_2021"] = g["MortgageSalesVolume"] / (g["MortgageSalesVolume"] + g["CashSalesVolume"])
    g.index = g.index.map(REGIONS)

    p21 = prices[prices["month"].dt.year == 2021].groupby("area")["price_nominal"].mean()
    out = pd.DataFrame({"mortgage_share_2021": g["mortgage_share_2021"]})
    out["price_2021"] = p21.reindex(out.index)
    out["price_vs_uk_2021"] = out["price_2021"] / p21["UK"]
    # Pandemic run-up: real price growth Jan 2020 -> Jun 2022 (how frothy the market was)
    lr = prices.pivot(index="month", columns="area", values="log_real_price")
    out["runup_2020_22_pct"] = 100 * (np.exp(lr.loc[pd.Period("2022-06")] - lr.loc[pd.Period("2020-01")]) - 1).reindex(out.index)
    return out.rename_axis("area").reset_index()


def build(save: bool = True):
    cpi = load_cpi()
    prices = load_prices(cpi)
    national = (load_bank_rate().merge(load_mortgage(), on="month", how="left")
                .merge(cpi, on="month", how="left"))
    for a in NATIONAL.values():
        s = prices[prices["area"] == a].set_index("month")[["price_real", "log_real_price"]]
        s.columns = [f"{c}_{a.lower()}" for c in s.columns]
        national = national.merge(s, left_on="month", right_index=True, how="left")
    national = national[national["month"] <= pd.Period("2026-10")]
    regional = prices[prices["area"].isin(REGIONS.values())].sort_values(["area", "month"]).reset_index(drop=True)
    exposure = load_exposure(prices)
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        national.to_csv(OUT / "national_monthly.csv", index=False)
        regional.to_csv(OUT / "regional_monthly.csv", index=False)
        exposure.to_csv(OUT / "regional_exposure.csv", index=False)
    return national, regional, exposure


if __name__ == "__main__":
    n, r, e = build()
    print("Raw data read from:", RAW)
    print("national:", n.shape, n["month"].min(), "to", n["month"].max())
    print("regional:", r.shape, r["area"].nunique(), "regions")
    print(e.round(3).to_string(index=False))
