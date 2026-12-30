# AAPL Stock Direction Prediction (2023)

Can daily price and volume patterns predict whether Apple's stock closes **up or down tomorrow**? XGBoost and Logistic Regression on AAPL daily data from Yahoo Finance, 2023.

![AAPL price](aapl_price.png)

## Data
- AAPL daily Open, High, Low, Close, Adj Close, Volume from Yahoo Finance (`download_data.py`, saved in `data/AAPL.csv`)
- 2023: 249 trading days, price went from about $124 to $192
- Sep-Dec 2022 is only used to warm up the 20 day moving averages
- Up days in 2023: 56%

## Features
All built from today and earlier, nothing from the future:

| Feature | What it is |
|---|---|
| `ret_1d, ret_2d, ret_3d, ret_5d` | % return over the last 1, 2, 3, 5 days |
| `close_vs_ma5/10/20` | how far the price is above or below its 5, 10, 20 day moving average |
| `volatility_10d` | std of daily returns over 10 days |
| `rsi_14` | Relative Strength Index (overbought / oversold) |
| `volume_vs_avg20` | today's volume vs the 20 day average |
| `high_low_range` | day's high-low range as % of close |

**Target:** 1 if tomorrow's close > today's close, else 0.

## Train / test split
Split by time, never shuffled: **train Jan-Sep 2023 (187 days), test Oct-Dec 2023 (62 days)**. A random split would let the model train on days after the ones it is tested on, which is not possible in real trading.

## Results (Oct-Dec 2023 test set)
| Model | Accuracy | Macro F1 |
|---|---|---|
| Baseline: always predict "Up" | 54.8% | 35.4% |
| Logistic Regression | 48.4% | 39.3% |
| **XGBoost** | **58.1%** | **55.1%** |

![confusion matrix](confusion_matrix.png)

- XGBoost beats the always "Up" baseline by about 3 points and is much more balanced (it actually predicts down days, macro F1 55% vs 35%)
- It is better at catching up days (recall 76%) than down days (recall 36%)
- With only 62 test days the edge is small and not statistically significant (binomial test p ≈ 0.70), so this is not a trading strategy. Daily direction is close to a coin flip, which is what most research finds too
- Full report in `classification_report.txt`, feature importance in `feature_importance.png`

## How to run
```bash
pip install -r requirements.txt
python download_data.py   # optional, data/AAPL.csv is already included
python train.py
```

## Files
| File | What it does |
|---|---|
| `download_data.py` | Downloads AAPL prices from Yahoo Finance with `yfinance` |
| `train.py` | Features, time split, Logistic Regression + XGBoost, evaluation and charts |
| `results.json` | Accuracy and F1 per model |
| `classification_report.txt` | Precision / recall per class (XGBoost) |
| `confusion_matrix.png`, `feature_importance.png`, `aapl_price.png` | Charts |
