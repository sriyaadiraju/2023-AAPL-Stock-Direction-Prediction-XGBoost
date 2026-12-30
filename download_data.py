# get AAPL daily prices from Yahoo Finance
# Sep-Dec 2022 is only used as warm up for the moving averages, the model uses 2023
# usage: python download_data.py
import yfinance as yf

df = yf.download("AAPL", start="2022-09-01", end="2024-01-01", auto_adjust=False, progress=False)
df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
df.to_csv("data/AAPL.csv")
print(df.shape, df.index.min().date(), df.index.max().date())
