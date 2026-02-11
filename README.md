# DS.v2.5.3.3.5
# Multi-Asset Market Analysis & Forecasting

End-to-end quantitative analysis of financial markets using **Yahoo Finance OHLCV data**, covering exploratory analysis, statistical inference, forecasting, survival analysis, and asset ranking.

---

## Project Overview

This project analyzes multiple financial assets (stocks + BTC) to:
- Understand market behavior through EDA and statistics
- Forecast short-term prices using time-series models
- Model time-to-event dynamics (≥5% daily price increase)
- Rank assets by expected next-day performance

The workflow is fully reproducible and modular.

---

## Data Source

- **Yahoo Finance**
- Daily OHLCV data (`Open, High, Low, Close, Adjusted Close, Volume`)
- Assets: AAPL, MSFT, AMZN, GOOGL, META, BTC-USD
- Period: from 2010 onward

---

## Project Structure

```
src/
├── functions.py        # Core logic (EDA, models, evaluation, plots)
├── notebook.ipynb      # End-to-end analysis notebook
├── market_data.xlsx    # Raw market data
├── workspace.code-workspace
└── __pycache__/
```

---

## Feature Engineering

Engineered behavioral features:
- **ret** – daily return (%)
- **volatility** – rolling return std (20-day, %)
- **volume_chg** – daily volume change (%)

---

## Exploratory Data Analysis (EDA)

- Return & volatility distributions by asset
- Extreme market days
- BTC vs stocks comparison
- Correlation: raw vs behavioral features
- Calendar effects

**Insight:**  
Returns are heavy-tailed, volatility is asset-specific, BTC behaves structurally differently from equities.

---

## Statistical Inference

Welch t-tests:
- Mean daily stock return > 0
- High volatility → larger absolute returns

Confidence intervals and statistical significance reported.

---

## Time Series Forecasting

### ARIMA Baseline
- Log-price ARIMA per asset
- Metrics: MAE, RMSE, MAPE%

### Machine Learning
- Gradient Boosting Regressor
- Lagged log-return features
- Train / Validation / Test split
- Generalization gap analysis

---

## Survival Analysis

**Event:** ≥5% daily price increase  
**Model:** Cox Proportional Hazards (global model)

Outputs:
- C-index per asset
- Survival curves (high vs low risk)
- Risk score distributions
- Survival probability by horizon

---

## Asset Ranking Model

- Predict next-day returns
- Rank assets daily by expected gain
- Evaluate using Spearman rank correlation
- Visual inspection of predicted vs actual rankings

---

## Key Results

- Gradient Boosting outperforms ARIMA on most assets
- Survival analysis captures asymmetric upside risk
- Ranking model shows positive but noisy rank correlation
- BTC exhibits higher volatility and larger absolute errors

---

## How to Run

```bash
pip install yfinance pandas numpy matplotlib seaborn scikit-learn statsmodels lifelines scipy
```

Run:
- `notebook.ipynb` for full workflow
- `functions.py` for reusable components

---

## Future Improvements

- Macro & sentiment features
- Learning-to-rank models (LambdaRank)
- Tree-based survival models
- Walk-forward validation
- Portfolio backtesting

---

## Author

**Karolis Vaivada**  
Data Science & AI | Quantitative Market Analysis
