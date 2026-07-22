"""
Generates a synthetic but realistic monthly demand/sales series with
trend, yearly seasonality, and noise -- the kind of series a
scenario/forecasting exercise would be run against.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n_months = 60  # 5 years of monthly data
dates = pd.date_range("2021-01-01", periods=n_months, freq="MS")

t = np.arange(n_months)
trend = 500 + 4.5 * t                                   # gradual growth
seasonality = 80 * np.sin(2 * np.pi * (t % 12) / 12 - 1.4)  # yearly seasonal swing
noise = rng.normal(0, 20, n_months)
demand = (trend + seasonality + noise).round(1)

df = pd.DataFrame({"Month": dates, "Demand": demand})
df.to_csv("demand.csv", index=False)
print(df.tail())
print(f"Generated {n_months} months of demand data -> demand.csv")
