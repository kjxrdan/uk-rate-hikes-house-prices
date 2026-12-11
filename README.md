# Which UK regions felt the 2022–24 rate hikes most, and why?

An econometric and machine learning study of UK house prices and interest rates, 1995–2026.

Bank Rate rose from 0.1% to 5.25% between December 2021 and August 2023. This project measures how UK house prices responded, how long the response took, and why some regions fell much further than others.

**Headline:** in real terms, London prices fell **13.1%** between the first hike (Dec 2021) and Dec 2024, against **4.5%** in the North West. Across the 12 UK regions and nations, the more expensive a region was before the hikes, the further it fell (correlation −0.79, p = 0.002).

![Regional falls](results/figures/fig3_regional_falls.png)

## Findings

1. **Mortgage rates followed Bank Rate.** From Nov 2021 to Aug 2023 Bank Rate rose 5.15 points and the average 2-year fixed (75% LTV) rate rose 4.65, about 90% pass-through. Month by month the link is weaker (about a third within six months), because fixed rates price in *expected* Bank Rate through swap markets before the Bank moves.
2. **UK real prices fell 8.3%** from Dec 2021 to Dec 2024, even though nominal prices rose 8.1%. Inflation did most of the work.
3. **The response is slow.** A local projection on England data since 1995 finds almost no effect for six months after a 1-point rise in mortgage rates, then a steady fall: −2.4% after 12 months (s.e. 1.8) and −5.2% after 18 months (s.e. 2.3).
4. **Stretched regions fell more.** London, the South East, East and South West fell 11.4% on average, the rest of the UK 5.2%. A region's 2021 price relative to the UK average (a proxy for price-to-income) explains most of the gap: doubling the relative price goes with a 5.7-point bigger fall. The pandemic run-up does *not* explain it (regions that boomed most actually fell *less*, r = +0.42).
5. **Panel test.** Using every month since 2005 with region and month fixed effects (so all national factors are netted out), a region with a one-standard-deviation higher price level falls an extra 1.6% (s.e. 0.7) 18 months after a 1-point mortgage-rate rise.
6. **Mini-budget natural experiment.** In Sep–Oct 2022 the 2-year fixed rate jumped 1.82 points in one month, driven by the fiscal announcement and gilt market rather than housing. In the year *before*, a region's price level had no link with its price change (r = 0.08). In the year *after*, the link was strong (r = −0.75): the South fell 9.0% in real terms, the rest of the UK 6.9%.

| | |
|---|---|
| ![](results/figures/fig1_national.png) | ![](results/figures/fig2_lagged_response.png) |
| ![](results/figures/fig4_stretch_vs_fall.png) | ![](results/figures/fig6_mini_budget.png) |

## Machine learning: could a model have seen it coming?

Each row is one region in one month (11 regions, 1996–2025). The models predict the next 12 months' real price change using only what was known at the time. The workflow: exploratory analysis and outlier checks, a baseline, linear regression and a random forest, then leakage checks, residual diagnostics, ablation and a permutation test.

- **Honest validation matters.** Scored on random rows, a random forest's error was 1.3 points. With whole years held out it was 3.9, because overlapping 12-month targets let a random split peek at the answer. All results below train on 1996–2020 only and test on Jan 2022 to Aug 2025.
- **Where, not how much.** Trained before the hikes, a linear model with interest-rate features ranked the regions' falls with a Spearman correlation of **0.90**, against 0.65 without the rate features and 0.80 for "last year's growth repeats". None of 500 shuffled rate histories ranked the regions as well. The same model overstated the size of the fall badly (−7.0% predicted vs −2.8% actual on average), because 2022's rate rise was bigger than anything in its training data.
- **Ablation:** the stretch × rate-change columns carry most of the ranking skill. Rate features *hurt* the level forecast.
- **Classification** (will real prices fall next year?): rates did not help (recall of falls 0.59 with rates vs 0.73 without). The share of falls jumped from 25% in training to 79% in the test period, so accuracy alone is misleading.

![ML ranking](results/figures/fig7_ml_region_ranking.png)

## Method

- **Data:** UK HPI seasonally adjusted average prices for the 9 English regions plus Wales, Scotland and Northern Ireland (one non-overlapping level, so no sale is double counted), Jan 1995 to Aug 2026; Bank of England Bank Rate and quoted 2-year fixed mortgage rate (IUMBV34); ONS CPI (D7BT) to deflate prices to Aug 2026 pounds; UK HPI sales by funding type for 2021 exposure measures.
- **Lagged response:** Jordà local projections, 12 lags of price growth and rate changes as controls, Newey–West standard errors.
- **Regional:** cross-section of real price changes against pre-hike exposure, then a panel local projection with region and month fixed effects and month-clustered standard errors.
- **Natural experiment:** before/after comparison of the price-level link around the September 2022 mini-budget.

## Limitations

- This is evidence of association, strengthened by the panel and mini-budget designs, not a clean causal estimate. The Bank raises rates because of inflation, which also affects house prices.
- Only 12 regions, and price level is a proxy for buyer stretch; ONS price-to-earnings ratios or average LTVs would be better.
- London also had region-specific shocks (weak pre-2022 growth, post-pandemic shift out of cities).
- Northern Ireland has no seasonally adjusted series and a quarterly index.
- HPI records completions, which lag agreed sales by two to three months.

## Reproduce

```bash
pip install -r requirements.txt
# download the raw files into data/raw/ (see data/raw/README.md)
python src/build_dataset.py          # writes data/processed/
jupyter notebook notebooks/   # 01 econometrics, 02 machine learning
```

`results/results_econometrics.json` and `results/results_ml.json` hold every number quoted above.

## Structure

```
src/build_dataset.py   cleaning and merging, one function per source
src/models.py          pass-through, local projection, panel local projection
src/ml_features.py     one row per region-month, features known at the time
notebooks/01_*.ipynb   econometrics: national picture, lags, regions, mini-budget
notebooks/02_*.ipynb   machine learning: explore, models, leakage, ablation, permutation test
results/figures/       charts used above
results/*.json         every quoted number
data/                  mortgage-rate history, processed tables, raw-data instructions
```
