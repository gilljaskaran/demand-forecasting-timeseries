# Demand Forecasting with Holt-Winters Exponential Smoothing

Forecasts monthly demand 12 months ahead and validates the forecast
against real holdout data, mirroring a scenario/forecasting exercise
used to support strategic planning (e.g. budget, staffing, or inventory
decisions).

## Approach

1. **Data:** 60 months (5 years) of monthly demand with trend, yearly
   seasonality, and noise — `generate_data.py` builds this and saves it
   to `demand.csv`.
2. **Train/holdout split:** trained on the first 48 months, held out the
   final 12 months as unseen "actuals" to test the forecast against —
   never evaluating on data the model saw.
3. **Model:** Holt-Winters Exponential Smoothing (`statsmodels`) with
   additive trend and additive yearly seasonality (`seasonal_periods=12`).
4. **Evaluation:** forecast the holdout period, then score it against the
   real holdout values with MAPE and RMSE — not just eyeballing the chart.

## Results

- **Holdout MAPE: 2.62%**
- **Holdout RMSE: 21.0** (on a series averaging ~700 units/month)

| Month | Actual | Forecast |
|---|---|---|
| 2025-01 | 624.3 | 640.4 |
| 2025-04 | 719.1 | 741.0 |
| 2025-07 | 818.1 | 800.9 |
| 2025-10 | 756.2 | 729.0 |
| 2025-12 | 676.9 | 692.3 |

(Full 12-month comparison in `forecast_vs_actual.csv`.) `forecast_results.png`
plots training data, actual holdout values, and the forecast together —
the forecast tracks both the seasonal swing and the overall trend closely.

## Assumptions & limitations

- Seasonality is treated as stable year over year (additive, fixed
  12-month period); a real business series with shifting seasonality or
  external shocks (promotions, supply disruptions) would need those as
  explicit regressors (e.g. SARIMAX) rather than pure exponential
  smoothing.
- No exogenous variables (price, marketing spend, macro factors) are
  included — this is a baseline time-series-only forecast, which is
  usually the first model built before adding causal drivers.

## Tools

Python, Pandas, NumPy, Statsmodels (Holt-Winters/ETS), Matplotlib.

## How to run

```
pip install pandas numpy statsmodels matplotlib
python generate_data.py
python forecast.py
```
