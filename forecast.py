"""
Demand Forecasting with Holt-Winters Exponential Smoothing
Splits the series into train/holdout, fits an ETS model with additive
trend + additive yearly seasonality, forecasts the holdout period, and
evaluates against actuals with MAPE and RMSE.
"""
import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("demand.csv", parse_dates=["Month"], index_col="Month")
df.index.freq = "MS"

HOLDOUT = 12  # forecast the final 12 months, evaluate against real values
train, test = df.iloc[:-HOLDOUT], df.iloc[-HOLDOUT:]

model = ExponentialSmoothing(
    train["Demand"], trend="add", seasonal="add", seasonal_periods=12
).fit()

forecast = model.forecast(HOLDOUT)

mape = float(np.mean(np.abs((test["Demand"].values - forecast.values) / test["Demand"].values)) * 100)
rmse = float(np.sqrt(np.mean((test["Demand"].values - forecast.values) ** 2)))

print(f"Holdout MAPE: {mape:.2f}%")
print(f"Holdout RMSE: {rmse:.2f}")

comparison = pd.DataFrame({"Actual": test["Demand"].values, "Forecast": forecast.values.round(1)}, index=test.index)
print("\nActual vs Forecast (holdout period):\n", comparison)
comparison.to_csv("forecast_vs_actual.csv")

plt.figure(figsize=(10, 5))
plt.plot(train.index, train["Demand"], label="Train")
plt.plot(test.index, test["Demand"], label="Actual (holdout)", marker="o")
plt.plot(test.index, forecast.values, label="Forecast", marker="x", linestyle="--")
plt.title(f"Demand Forecast vs Actual (MAPE={mape:.1f}%, RMSE={rmse:.1f})")
plt.xlabel("Month"); plt.ylabel("Demand"); plt.legend()
plt.tight_layout()
plt.savefig("forecast_results.png", dpi=130)
print("\nSaved plot -> forecast_results.png")
