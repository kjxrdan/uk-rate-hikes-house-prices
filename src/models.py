"""Small econometrics helpers: pass-through regression and local projections."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


def pass_through(bank: pd.Series, mortgage: pd.Series, lags: int = 6, start=None, end=None):
    """Regress monthly change in mortgage rate on current and lagged changes in Bank Rate.
    Returns cumulative pass-through after 0..lags months, with HAC standard errors."""
    d = pd.concat({"dm": mortgage.diff(), **{f"db{l}": bank.diff().shift(l) for l in range(lags + 1)}}, axis=1).dropna()
    d = d.loc[start:end]
    m = sm.OLS(d["dm"], sm.add_constant(d.drop(columns="dm"))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    cum = []
    for k in range(lags + 1):
        w = np.zeros(len(m.params)); w[1:k + 2] = 1
        t = m.t_test(w)
        cum.append((k, float(t.effect[0]), float(t.sd[0][0])))
    return pd.DataFrame(cum, columns=["months", "cum_pass_through", "se"]), int(m.nobs)


def local_projection(log_price: pd.Series, rate: pd.Series, horizons: int = 18, lags: int = 12, start=None, end=None):
    """Jorda local projection: % change in real prices h months after a 1pp rise in the rate.

    y_h = 100*(log p_{t+h} - log p_{t-1}) on d rate_t, controlling for 12 lags of monthly
    price growth and of rate changes. Newey-West standard errors.
    """
    dp, dr = log_price.diff(), rate.diff()
    X = pd.concat({"shock": dr, **{f"dp{l}": dp.shift(l) for l in range(1, lags + 1)},
                   **{f"dr{l}": dr.shift(l) for l in range(1, lags + 1)}}, axis=1)
    rows = []
    for h in range(horizons + 1):
        y = 100 * (log_price.shift(-h) - log_price.shift(1))
        d = pd.concat([y.rename("y"), X], axis=1).dropna().loc[start:end]
        m = sm.OLS(d["y"], sm.add_constant(d.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": h + 1})
        rows.append((h, m.params["shock"], m.bse["shock"], int(m.nobs)))
    return pd.DataFrame(rows, columns=["h", "effect", "se", "n"])


def panel_differential_lp(regional: pd.DataFrame, rate: pd.Series, exposure: pd.Series,
                          horizons=(0, 3, 6, 9, 12, 15, 18), lags: int = 12, start="2005-01"):
    """How much MORE a region's real prices respond to a 1pp mortgage-rate rise per 1 SD of exposure.

    Region and month fixed effects absorb anything common to all regions in a month (national
    rate, inflation, the economy), so only the cross-region difference is used. SEs clustered by month.
    """
    P = regional[["area", "month", "log_real_price"]].sort_values(["area", "month"]).copy()
    z = exposure.reindex(P["area"].unique())
    z = (z - z.mean()) / z.std()
    P["z"] = P["area"].map(z)
    P["dmz"] = P["month"].map(rate.diff()) * P["z"]
    g = P.groupby("area")["log_real_price"]
    dpg = g.diff()
    for l in range(1, lags + 1):
        P[f"dp{l}"] = dpg.groupby(P["area"]).shift(l)
    rows = []
    ctrl = " + ".join(f"dp{l}" for l in range(1, lags + 1))
    for h in horizons:
        P["y"] = 100 * (g.shift(-h) - g.shift(1))
        d = P[P["month"] >= pd.Period(start)].dropna(subset=["y", "dmz"] + [f"dp{l}" for l in range(1, lags + 1)]).copy()
        d["m"] = d["month"].astype(str)
        fit = smf.ols(f"y ~ dmz + C(area) + C(m) + {ctrl}", d).fit(cov_type="cluster", cov_kwds={"groups": d["m"]})
        rows.append((h, fit.params["dmz"], fit.bse["dmz"], int(fit.nobs)))
    return pd.DataFrame(rows, columns=["h", "extra_effect_per_sd", "se", "n"])
