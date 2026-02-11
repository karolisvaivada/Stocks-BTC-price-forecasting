import yfinance as yf
import pandas as pd
from typing import List
import numpy as np
import pandas as pd
import seaborn as sns
from typing import Tuple, List, Dict
import matplotlib.pyplot as plt
import math
from scipy.stats import t, ttest_1samp, ttest_ind, stats
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import GradientBoostingRegressor
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from lifelines import KaplanMeierFitter
from scipy.stats import spearmanr

sns.set_theme(context="notebook", style="whitegrid")
sns.set_context("notebook")
plt.style.use("seaborn-v0_8-whitegrid")


__all__ = [ 
    "create_market_dataset",
    "get_dynamic_colors",
    "check_df",
    "full_market_validation",
    "describe_assets",
    "detect_asset_anomalies",
    "reshape_with_engineered_features",
    "eda_distributions",
    "eda_asset_summary",
    "eda_extreme_days",
    "eda_relationships",
    "eda_btc_vs_stocks",
    "eda_calendar_effects",
    "eda_correlation_heatmap",
    "statistical_inference_report_market",
    "plot_random_month_per_asset",
    "split_train_val_test",
    "arima_baseline_with_splits",
    "gb_forecast_pipeline",
    "plot_gb_forecast_performance",
    "build_survival_dataset",
    "train_cox_model",
    "evaluate_survival_per_asset",
    "plot_survival_curves_by_risk",
    "plot_risk_score_distribution",
    "plot_survival_probability_horizon",
    "prepare_ranking_data",
    "train_ranking_model",
    "generate_daily_rankings",
    "evaluate_ranking_performance",




 ]


def create_market_dataset(
    stock_tickers: List[str],
    include_btc: bool = True,
    start_date: str = "2010-01-01",
    output_path: str = "market_data.csv"
) -> pd.DataFrame:
    """
    Download daily Yahoo Finance data for stocks and optionally Bitcoin,
    combine into long format, and save as CSV.

    Parameters
    ----------
    stock_tickers : list of str
        Stock symbols (e.g., ["AAPL", "MSFT"]).
    include_btc : bool
        Whether to add Bitcoin data (BTC-USD).
    start_date : str
        Start date for download.
    output_path : str
        File path to save resulting CSV.

    Returns
    -------
    pd.DataFrame
        Combined dataset.
    """
    tickers = stock_tickers.copy()

    if include_btc:
        tickers.append("BTC-USD")

    raw = yf.download(
        tickers=tickers,
        start=start_date,
        interval="1d",
        auto_adjust=False,
        group_by="ticker"
    )

    df_list = []

    for ticker in tickers:
        tmp = raw[ticker].copy()
        tmp["ticker"] = ticker
        tmp.reset_index(inplace=True)
        df_list.append(tmp)

    df = pd.concat(df_list, ignore_index=True)

    df.columns = [
        "date", "open", "high", "low",
        "close", "adj_close", "volume", "ticker"
    ]

    df.sort_values(["ticker", "date"], inplace=True)

    df.to_csv(output_path, index=False)

    return df

def _safe_palette(n: int) -> List:
    """
    Internal: pick a perceptually-uniform palette sized to `n` categories.
    """
    if n <= 8:
        return sns.color_palette("Set2", n_colors=n)   
    if n <= 10:
        return sns.color_palette("tab10", n_colors=n)
    return [plt.get_cmap("viridis")(i / max(n - 1, 1)) for i in range(n)]

def get_dynamic_colors(df: pd.DataFrame, group_column: str) -> dict:
    """
    Generate a color for each unique value in a grouping column.

    Parameters
    ----------
    df : pandas.DataFrame
        Data frame containing the grouping column.
    group_column : str
        Column with categorical groups.

    Returns
    -------
    dict
        Mapping of group value -> RGBA color.
    """
    unique_groups = list(pd.Series(df[group_column]).dropna().unique())
    palette = _safe_palette(len(unique_groups))
    return {group: palette[i] for i, group in enumerate(unique_groups)}

def check_df(dataframe: pd.DataFrame, head: int = 5, transpose: bool = True) -> None:
    """
    Print a compact, readable summary of a DataFrame.

    Parameters
    ----------
    dataframe : pandas.DataFrame
        Data frame to inspect.
    head : int, default 5
        Number of rows to show from head/tail.
    transpose : bool, default True
        If True, transpose quantile stats for readability.
    """
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_rows", None)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    pd.set_option("display.width", 500)

    print("############## Shape ##############")
    print(dataframe.shape)
    print("############## Types ##############")
    print(dataframe.dtypes)
    print("############## Head ##############")
    print(dataframe.head(head))
    print("############## Tail ##############")
    print(dataframe.tail(head))
    print("############## NA ##############")
    print(dataframe.isnull().sum())
    print("############## Quantiles ##############")
    q = dataframe.describe([0, 0.05, 0.50, 0.95, 0.99, 1])
    print(q.T if transpose else q)

def full_market_validation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate dataset and show explicit duplication LOGIC examples.
    """

    print("----- INITIAL CHECKS -----")
    print("DataFrame shape at start:", df.shape)

    print("Total real duplicated rows:", df.duplicated().sum())

    print("\n----- DUPLICATE VALUE DEMONSTRATIONS -----")

    same_date = df[df.duplicated(subset=["date"], keep=False)]
    print("\nRows sharing SAME DATE:")
    print("Duplicated dates repeated:", same_date["date"].nunique())

    for value in same_date["date"].unique()[:1]:
        count = (df["date"] == value).sum()
        print("Date VALUE:", value, "repeated:", count, "times")
        print(df[df["date"] == value].head(2))

    print("\nRows sharing SAME TICKER:")
    for ticker in df["ticker"].unique()[:1]:
        count = (df["ticker"] == ticker).sum()
        print("Ticker VALUE:", ticker, "repeated:", count, "times")
        print(df[df["ticker"] == ticker].head(2))

    same_open = df[df.duplicated(subset=["open"], keep=False)]
    print("\nRows sharing SAME OPEN price:")
    for value in same_open["open"].unique()[:1]:
        count = (df["open"] == value).sum()
        print("Open VALUE:", value, "repeated:", count, "times")
        print(df[df["open"] == value].head(2))

    same_high = df[df.duplicated(subset=["high"], keep=False)]
    print("\nRows sharing SAME HIGH value:")
    for value in same_high["high"].unique()[:1]:
        count = (df["high"] == value).sum()
        print("High VALUE:", value, "repeated:", count, "times")
        print(df[df["high"] == value].head(2))

    same_low = df[df.duplicated(subset=["low"], keep=False)]
    print("\nRows sharing SAME LOW value:")
    for value in same_low["low"].unique()[:1]:
        count = (df["low"] == value).sum()
        print("Low VALUE:", value, "repeated:", count, "times")
        print(df[df["low"] == value].head(2))

    same_close = df[df.duplicated(subset=["close"], keep=False)]
    print("\nRows sharing SAME CLOSE value:")
    for value in same_close["close"].unique()[:1]:
        count = (df["close"] == value).sum()
        print("Close VALUE:", value, "repeated:", count, "times")
        print(df[df["close"] == value].head(2))

    cols_no_date_ticker = [c for c in df.columns if c not in ["date", "ticker"]]
    empty_core = df[cols_no_date_ticker].isna().all(axis=1).sum()
    print("\nEmpty rows excluding date and ticker:", empty_core)

    print("\n----- CLEANING LOGIC -----")

    stocks = df[df["ticker"] != "BTC-USD"].dropna(subset=["adj_close"])

    btc = df[df["ticker"] == "BTC-USD"].sort_values("date").ffill()

    cleaned_df = pd.concat([stocks, btc], ignore_index=True)

    print("Final DataFrame head:")
    print(cleaned_df.head())

    print("Overall describe:")
    print(cleaned_df.describe())

    print("Overall DataFrame shape:", cleaned_df.shape)

    return cleaned_df

def reshape_with_engineered_features(
    df: pd.DataFrame,
    vol_window: int = 20
) -> pd.DataFrame:
    """
    Reshape cleaned market data and add engineered features.
    Engineered features are returned in PERCENT units.
    """

    required = {
        "date", "ticker",
        "open", "high", "low",
        "close", "adj_close", "volume"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data.sort_values(["ticker", "date"], inplace=True)

    data["ret"] = data.groupby("ticker")["adj_close"].pct_change()

    data["volatility"] = (
        data.groupby("ticker")["ret"]
        .rolling(vol_window)
        .std()
        .reset_index(level=0, drop=True)
    )

    data["volume_chg"] = data.groupby("ticker")["volume"].pct_change()

    data["ret"] = data["ret"] * 100
    data["volatility"] = data["volatility"] * 100
    data["volume_chg"] = data["volume_chg"] * 100

    print("Reshaped dataset shape:", data.shape)
    print("Columns:", list(data.columns))

    return data

def describe_assets(df: pd.DataFrame) -> None:
    """
    Show describe output for each stock and Bitcoin independently.
    """

    print("Overall DataFrame shape:", df.shape)

    assets = df["ticker"].unique()

    for ticker in assets:

        print("\n-----------------------------")
        print("ASSET:", ticker)
        print("-----------------------------")

        subset = df[df["ticker"] == ticker]

        print("Subset shape:", subset.shape)
        print(subset.describe())

def detect_asset_anomalies(df: pd.DataFrame,
                           return_limit: float = 0.10) -> pd.DataFrame:
    """
    Detect and visualize outliers for adjusted close price and volume.
    Engineered features are returned in PERCENT units.
    """

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")

    required = {"date", "ticker", "adj_close", "volume"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    print("Initial DataFrame shape:", data.shape)
    print("Total real duplicated rows:", data.duplicated().sum())

    outliers_all = []

    for ticker in sorted(data["ticker"].dropna().unique()):

        s = data[data["ticker"] == ticker].copy()
        s.sort_values("date", inplace=True)

        s["ret"] = s["adj_close"].pct_change()
        s["volatility"] = s["ret"].rolling(20).std() * np.sqrt(252)
        s["volume_chg"] = s["volume"].pct_change()

        s["is_outlier"] = s["ret"].abs() >= return_limit
        out = s[s["is_outlier"]].copy()

        print("\nAsset:", ticker)
        print("Rows:", s.shape[0])
        print("Return outliers:", s["is_outlier"].sum())

        outliers_all.append(out)

        plt.figure(figsize=(14, 8))
        plt.suptitle(f"{ticker} | Anomalies dashboard")

        ax1 = plt.subplot(3, 1, 1)
        ax1.set_facecolor("white")
        ax1.plot(s["date"], s["adj_close"])
        ax1.scatter(out["date"], out["adj_close"], marker="x")
        ax1.set_ylabel("Adjusted Close")

        ax2 = plt.subplot(3, 1, 2)
        ax2.set_facecolor("white")
        ax2.plot(s["date"], s["ret"])
        ax2.scatter(out["date"], out["ret"], marker="x")
        ax2.axhline(return_limit, linestyle=":")
        ax2.axhline(-return_limit, linestyle=":")
        ax2.set_ylabel("Return (decimal)")

        ax3 = plt.subplot(3, 1, 3)
        ax3.set_facecolor("white")
        ax3.plot(s["date"], s["volume"])
        ax3.scatter(out["date"], out["volume"], marker="x")
        ax3.set_ylabel("Volume")

        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

    final_outliers = pd.concat(outliers_all, ignore_index=True)

    percent_cols = ["ret", "volatility", "volume_chg"]
    final_outliers[percent_cols] = final_outliers[percent_cols] * 100

    print("\nTotal extreme outliers (all assets):", final_outliers.shape)
    print("Head (engineered features in %):")
    print(
        final_outliers[
            ["date", "ticker", "adj_close", "volume",
             "ret", "volatility", "volume_chg", "is_outlier"]
        ].head()
    )

    return final_outliers

def eda_distributions(df: pd.DataFrame):
    """
    Plot distributions of all numeric features separately for each asset,
    using correct scaling (log-binned for price/volume).
    """

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    log_features = ["open", "high", "low", "close", "adj_close", "volume"]

    for ticker in sorted(df["ticker"].dropna().unique()):
        asset_df = df[df["ticker"] == ticker]

        if asset_df.empty:
            continue

        n_cols = 3
        n_plots = len(numeric_cols)
        n_rows = (n_plots + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
        axes = axes.flatten()

        fig.suptitle(f"Distributions for {ticker}", fontsize=14)

        for i, col in enumerate(numeric_cols):
            series = asset_df[col].dropna()
            ax = axes[i]

            if series.empty:
                ax.set_visible(False)
                continue

            if col in log_features and series.min() > 0:
                bins = np.logspace(
                    np.log10(series.min()),
                    np.log10(series.max()),
                    50
                )
                ax.hist(series, bins=bins)
                ax.set_xscale("log")
            else:
                ax.hist(series, bins=100)

            ax.set_title(col)
            ax.set_xlabel(col)
            ax.set_ylabel("Frequency")
            ax.set_facecolor("white")

        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.show()

def eda_asset_summary(df):
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    df.boxplot(column="ret", by="ticker", ax=axes[0])
    axes[0].set_title("Return distribution by asset (%)")
    axes[0].set_facecolor("white")

    df.boxplot(column="volatility", by="ticker", ax=axes[1])
    axes[1].set_title("Volatility distribution by asset (%)")
    axes[1].set_facecolor("white")

    plt.suptitle("")
    plt.tight_layout()
    plt.show()

def eda_extreme_days(df, threshold=5):
    df = df.copy()
    df["extreme"] = df["ret"].abs() >= threshold

    counts = df.groupby("ticker")["extreme"].sum()

    counts.plot(kind="bar", figsize=(10, 4))
    plt.title(f"Extreme days count (|ret| ≥ {threshold}%)")
    plt.ylabel("Number of days")
    plt.gca().set_facecolor("white")
    plt.tight_layout()
    plt.show()

def eda_relationships(
    df: pd.DataFrame,
    sample_frac: float = 0.2,
    random_state: int = 42
):
    """
    Scatter-based relationship EDA using subsampling and transparency.
    """

    required = {"ticker", "ret", "volatility", "volume_chg"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    for ticker in sorted(df["ticker"].dropna().unique()):

        asset_df = df[df["ticker"] == ticker].dropna(
            subset=["ret", "volatility", "volume_chg"]
        )

        if asset_df.empty:
            continue

        if sample_frac < 1.0:
            asset_df = asset_df.sample(
                frac=sample_frac,
                random_state=random_state
            )

        fig, axes = plt.subplots(1, 2, figsize=(14, 4))
        fig.suptitle(f"Scatter relationships – {ticker}", fontsize=14)

        axes[0].scatter(
            asset_df["volatility"],
            asset_df["ret"],
            s=8,
            alpha=0.3
        )
        axes[0].set_xlabel("Volatility (%)")
        axes[0].set_ylabel("Return (%)")
        axes[0].set_title("Return vs Volatility")
        axes[0].set_facecolor("white")

        axes[1].scatter(
            asset_df["volume_chg"],
            asset_df["ret"],
            s=8,
            alpha=0.3
        )
        axes[1].set_xlabel("Volume change (%)")
        axes[1].set_ylabel("Return (%)")
        axes[1].set_title("Return vs Volume change")
        axes[1].set_facecolor("white")

        plt.tight_layout()
        plt.show()

def eda_btc_vs_stocks(df: pd.DataFrame, start_year: int = 2016):
    """
    Compare BTC vs:
    1) most volatile stock
    2) highest return-magnitude stock
    from a given year onward.
    """

    required = {"date", "ticker", "ret", "volatility"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data[data["date"].dt.year >= start_year]

    stocks = data[data["ticker"] != "BTC-USD"]

    stock_stats = (
        stocks
        .groupby("ticker")
        .agg(
            mean_volatility=("volatility", "mean"),
            mean_abs_return=("ret", lambda x: x.abs().mean())
        )
        .dropna()
    )

    most_volatile_stock = stock_stats["mean_volatility"].idxmax()
    highest_return_stock = stock_stats["mean_abs_return"].idxmax()

    print(f"From {start_year}+")
    print("Most volatile stock:", most_volatile_stock)
    print("Highest return magnitude stock:", highest_return_stock)

    btc = data[data["ticker"] == "BTC-USD"]

    comparisons = {
        "Most volatile stock": most_volatile_stock,
        "Highest return stock": highest_return_stock
    }

    for label, stock in comparisons.items():
        stock_df = data[data["ticker"] == stock]

        fig, axes = plt.subplots(1, 2, figsize=(14, 4))
        fig.suptitle(f"BTC vs {stock} ({label})", fontsize=14)

        axes[0].hist(
            stock_df["ret"].dropna(),
            bins=100,
            alpha=0.6,
            label=stock
        )
        axes[0].hist(
            btc["ret"].dropna(),
            bins=100,
            alpha=0.6,
            label="BTC"
        )
        axes[0].set_title("Return distribution")
        axes[0].set_xlabel("Return (%)")
        axes[0].set_ylabel("Frequency")
        axes[0].legend()
        axes[0].set_facecolor("white")

        axes[1].hist(
            stock_df["volatility"].dropna(),
            bins=100,
            alpha=0.6,
            label=stock
        )
        axes[1].hist(
            btc["volatility"].dropna(),
            bins=100,
            alpha=0.6,
            label="BTC"
        )
        axes[1].set_title("Volatility distribution")
        axes[1].set_xlabel("Volatility (%)")
        axes[1].set_ylabel("Frequency")
        axes[1].legend()
        axes[1].set_facecolor("white")

        plt.tight_layout(rect=[0, 0, 1, 0.9])
        plt.show()

def eda_calendar_effects(df):
    df = df.copy()
    df["dow"] = df["date"].dt.dayofweek

    dow_mean = df.groupby("dow")["ret"].mean()

    dow_mean.plot(kind="bar", figsize=(8, 4))
    plt.title("Average return by day of week (%)")
    plt.xlabel("Day of week (0=Mon)")
    plt.ylabel("Return (%)")
    plt.gca().set_facecolor("white")
    plt.tight_layout()
    plt.show()

def eda_correlation_heatmap(df: pd.DataFrame, method: str = "spearman"):
    """
    Combined correlation overview:
    - Raw reduced features (adj_close, volume)
    - Behavioral engineered features (ret, volatility, volume_chg)
    """

    raw_features = ["adj_close", "volume"]
    missing_raw = set(raw_features) - set(df.columns)
    if missing_raw:
        raise ValueError(f"Missing raw features: {sorted(missing_raw)}")

    raw_df = df[raw_features].dropna()
    raw_corr = raw_df.corr(method=method)

    behavioral_features = ["ret", "volatility", "volume_chg"]
    missing_beh = set(behavioral_features) - set(df.columns)
    if missing_beh:
        raise ValueError(f"Missing behavioral features: {sorted(missing_beh)}")

    beh_df = df[behavioral_features].dropna()
    beh_corr = beh_df.corr(method=method)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.suptitle("Correlation overview (raw vs behavioral features)", fontsize=14)

    im1 = axes[0].imshow(raw_corr, cmap="coolwarm", vmin=-1, vmax=1)
    axes[0].set_title("Raw market structure")
    axes[0].set_xticks(range(len(raw_features)))
    axes[0].set_yticks(range(len(raw_features)))
    axes[0].set_xticklabels(raw_features)
    axes[0].set_yticklabels(raw_features)

    for i in range(len(raw_features)):
        for j in range(len(raw_features)):
            axes[0].text(j, i, f"{raw_corr.iloc[i, j]:.2f}",
                         ha="center", va="center")

    im2 = axes[1].imshow(beh_corr, cmap="coolwarm", vmin=-1, vmax=1)
    axes[1].set_title("Behavioral dynamics")
    axes[1].set_xticks(range(len(behavioral_features)))
    axes[1].set_yticks(range(len(behavioral_features)))
    axes[1].set_xticklabels(behavioral_features)
    axes[1].set_yticklabels(behavioral_features)

    for i in range(len(behavioral_features)):
        for j in range(len(behavioral_features)):
            axes[1].text(j, i, f"{beh_corr.iloc[i, j]:.2f}",
                         ha="center", va="center")

    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(im2, cax=cbar_ax)
    cbar.set_label(f"{method.capitalize()} correlation")

    plt.tight_layout(rect=[0, 0, 0.9, 0.9])
    plt.show()

def statistical_inference_report_market(df: pd.DataFrame) -> pd.DataFrame:
    """
    Statistical inference report for market hypotheses.
    """

    alpha = 0.05
    results = []

    stock_returns = df[df["ticker"] != "BTC-USD"]["ret"].dropna()

    mean_ret = stock_returns.mean()
    std_ret = stock_returns.std(ddof=1)
    n = len(stock_returns)

    t_stat, p_two = ttest_1samp(stock_returns, 0.0)
    p_one = p_two / 2 if t_stat > 0 else 1.0

    ci_low, ci_high = t.interval(
        0.95,
        df=n - 1,
        loc=mean_ret,
        scale=std_ret / np.sqrt(n)
    )

    results.append({
        "Hypothesis": "H1: Mean stock return > 0",
        "Group 1": "Stocks",
        "Group 2": "0 benchmark",
        "Mean 1": mean_ret,
        "Mean 2": 0.0,
        "T-stat": t_stat,
        "P-value": p_one,
        "CI low": ci_low,
        "CI high": ci_high,
        "Reject H0": p_one < alpha
    })

    x = df[["ret", "volatility"]].dropna().copy()
    x["abs_ret"] = x["ret"].abs()

    q25 = x["volatility"].quantile(0.25)
    q75 = x["volatility"].quantile(0.75)

    low = x.loc[x["volatility"] <= q25, "abs_ret"]
    high = x.loc[x["volatility"] >= q75, "abs_ret"]

    t_stat, p_two = ttest_ind(high, low, equal_var=False)
    p_one = p_two / 2 if t_stat > 0 else 1.0

    diff_mean = high.mean() - low.mean()
    se = np.sqrt(high.var(ddof=1)/len(high) + low.var(ddof=1)/len(low))
    ci_low = diff_mean - 1.96 * se
    ci_high = diff_mean + 1.96 * se

    results.append({
        "Hypothesis": "H2: High volatility → larger |return|",
        "Group 1": "High volatility",
        "Group 2": "Low volatility",
        "Mean 1": high.mean(),
        "Mean 2": low.mean(),
        "T-stat": t_stat,
        "P-value": p_one,
        "CI low": ci_low,
        "CI high": ci_high,
        "Reject H0": p_one < alpha
    })

    report = pd.DataFrame(results)

    print("\n" + "=" * 80)
    print("STATISTICAL INFERENCE REPORT (Welch t-tests)")
    print(f"Significance level α = {alpha}")
    print("=" * 80)
    

    return report

def plot_random_month_per_asset(
    df: pd.DataFrame,
    seed: int = 42
):
    """
    For each asset, randomly select one month and plot price evolution.
    """

    np.random.seed(seed)

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values(["ticker", "date"])

    print("Random monthly pattern visualization\n")

    for ticker, g in data.groupby("ticker"):
        g = g.copy()

        g["year_month"] = g["date"].dt.to_period("M")

        months = g["year_month"].unique()
        if len(months) == 0:
            continue

        chosen_month = np.random.choice(months)
        sample = g[g["year_month"] == chosen_month]

        if len(sample) < 5:
            continue

        plt.figure(figsize=(10, 4))
        plt.plot(sample["date"], sample["adj_close"], marker="o")
        plt.title(f"{ticker} | Random month: {chosen_month}")
        plt.xlabel("Date")
        plt.ylabel("Adjusted Close")
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

def split_train_val_test(
    df: pd.DataFrame,
    train_size: float = 0.7,
    val_size: float = 0.15
):
    """
    Chronological train / validation / test split per asset.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns: date, ticker
    train_size : float
        Fraction of data used for training
    val_size : float
        Fraction of data used for validation

    Returns
    -------
    train_df : pd.DataFrame
    val_df : pd.DataFrame
    test_df : pd.DataFrame
    """

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"])

    train_parts = []
    val_parts = []
    test_parts = []

    for ticker, g in df.groupby("ticker"):
        n = len(g)
        if n < 50:
            continue  

        train_end = int(n * train_size)
        val_end = int(n * (train_size + val_size))

        train_parts.append(g.iloc[:train_end])
        val_parts.append(g.iloc[train_end:val_end])
        test_parts.append(g.iloc[val_end:])

    train_df = pd.concat(train_parts).reset_index(drop=True)
    val_df = pd.concat(val_parts).reset_index(drop=True)
    test_df = pd.concat(test_parts).reset_index(drop=True)

    print("Train shape:", train_df.shape)
    print("Validation shape:", val_df.shape)
    print("Test shape:", test_df.shape)

    return train_df, val_df, test_df

def arima_baseline_with_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    order: tuple = (1, 1, 1),
    min_train_size: int = 60,
    verbose: bool = True
):
    """
    ARIMA baseline trained on TRAIN set and evaluated on TEST set.

    Metrics:
    - TEST_MAE
    - TEST_RMSE
    - TEST_MAPE_%
    """

    from statsmodels.tsa.arima.model import ARIMA
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    import numpy as np
    import pandas as pd

    results = []

    for ticker in sorted(train_df["ticker"].unique()):
        train_series = (
            train_df[train_df["ticker"] == ticker]
            .sort_values("date")
            .set_index("date")["adj_close"]
            .dropna()
        )

        test_series = (
            test_df[test_df["ticker"] == ticker]
            .sort_values("date")
            .set_index("date")["adj_close"]
            .dropna()
        )

        if len(train_series) < min_train_size or len(test_series) < 5:
            continue

        train_series.index = pd.to_datetime(train_series.index)
        test_series.index = pd.to_datetime(test_series.index)

        train_series = train_series.asfreq("D", method="ffill")
        test_series = test_series.asfreq("D", method="ffill")

        train_log = np.log(train_series)
        test_log = np.log(test_series)

        try:
            model = ARIMA(train_log, order=order)
            fitted = model.fit()

            preds_log = fitted.forecast(steps=len(test_log))
            preds = np.exp(preds_log)
            actual = np.exp(test_log)

            mae = mean_absolute_error(actual, preds)
            rmse = np.sqrt(mean_squared_error(actual, preds))
            mape = np.mean(np.abs((actual - preds) / actual)) * 100

            results.append({
                "ticker": ticker,
                "TEST_MAPE_%": round(mape, 3),
                "TEST_MAE": round(mae, 2),
                "TEST_RMSE": round(rmse, 2),
                "model": "ARIMA"
            })

        except Exception as e:
            if verbose:
                print(f"{ticker}: ARIMA failed ({e})")

    metrics_df = pd.DataFrame(results).sort_values("TEST_MAPE_%")

    if verbose:
        print("\nARIMA BASELINE RESULTS (TEST SET)")
        print(metrics_df)

    return metrics_df

def gb_price_pipeline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    n_lags: int = 5
) -> tuple[pd.DataFrame, GradientBoostingRegressor]:
    """
    Final Gradient Boosting pipeline for next-day stock price prediction.

    - Target: next-day price
    - Method: predict log-price change, reconstruct price
    - Splits: Train / Validation / Test
    - Generalization gap: VAL − TRAIN
    """

    def prepare(df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["date"] = pd.to_datetime(d["date"])
        d = d.sort_values(["ticker", "date"])

        frames = []
        for ticker, g in d.groupby("ticker"):
            g = g.copy()

            g["log_price"] = np.log(g["adj_close"])
            g["target"] = g["log_price"].shift(-1) - g["log_price"]

            for l in range(1, n_lags + 1):
                g[f"log_ret_lag_{l}"] = g["log_price"].diff(l)

            frames.append(g)

        return pd.concat(frames).dropna()

    tr = prepare(train_df)
    va = prepare(val_df)
    te = prepare(test_df)

    feature_cols = [c for c in tr.columns if c.startswith("log_ret_lag_")]

    X_train, y_train = tr[feature_cols], tr["target"]
    X_val, y_val = va[feature_cols], va["target"]
    X_test, y_test = te[feature_cols], te["target"]

    param_grid = [
        {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 2},
        {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 3},
        {"n_estimators": 400, "learning_rate": 0.03, "max_depth": 3},
    ]

    best_model = None
    best_val_mape = np.inf

    for params in param_grid:
        model = GradientBoostingRegressor(random_state=42, **params)
        model.fit(X_train, y_train)

        val_pred = model.predict(X_val)
        val_price = va["adj_close"].values * np.exp(val_pred)
        true_price = va["adj_close"].values * np.exp(y_val.values)

        val_mape = np.mean(np.abs((true_price - val_price) / true_price)) * 100

        if val_mape < best_val_mape:
            best_val_mape = val_mape
            best_model = model

    def evaluate(split_df: pd.DataFrame):
        pred_log = best_model.predict(split_df[feature_cols])
        pred_price = split_df["adj_close"].values * np.exp(pred_log)
        true_price = split_df["adj_close"].values * np.exp(split_df["target"].values)

        mae = mean_absolute_error(true_price, pred_price)
        rmse = np.sqrt(mean_squared_error(true_price, pred_price))
        mape = np.mean(np.abs((true_price - pred_price) / true_price)) * 100

        return mae, rmse, mape

    results = []

    for ticker in sorted(tr["ticker"].unique()):
        tr_g = tr[tr["ticker"] == ticker]
        va_g = va[va["ticker"] == ticker]
        te_g = te[te["ticker"] == ticker]

        if len(tr_g) == 0 or len(va_g) == 0 or len(te_g) == 0:
            continue

        tr_mae, tr_rmse, tr_mape = evaluate(tr_g)
        va_mae, va_rmse, va_mape = evaluate(va_g)
        te_mae, te_rmse, te_mape = evaluate(te_g)

        results.append({
            "ticker": ticker,
            "TRAIN_MAPE_%": round(tr_mape, 3),
            "VAL_MAPE_%": round(va_mape, 3),
            "TEST_MAPE_%": round(te_mape, 3),
            "GENERALIZATION_GAP_% (VAL-TRAIN)": round(va_mape - tr_mape, 3),
            "TRAIN_MAE": round(tr_mae, 2),
            "VAL_MAE": round(va_mae, 2),
            "TEST_MAE": round(te_mae, 2),
            "model": "GradientBoosting (price)"
        })

    results_df = pd.DataFrame(results).sort_values("TEST_MAPE_%")
    return results_df, best_model

def plot_gb_forecast_performance(
    model,
    df_split: pd.DataFrame,
    ticker: str,
    n_lags: int = 5,
    max_points: int = 200
):
    """
    Plot Gradient Boosting next-day price forecast performance
    for ONE asset on TEST data.

    Shows:
    1) Actual vs Predicted price (time series)
    2) Residuals over time

    Parameters
    ----------
    model : trained GradientBoostingRegressor
    df_split : pd.DataFrame
        TEST split (must include adj_close, ticker, date)
    ticker : str
        Asset ticker to plot
    n_lags : int
        Number of lag features used during training
    max_points : int
        Plot only last N observations (for clarity)
    """

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    df = df_split.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["ticker"] == ticker].sort_values("date")

    df["log_price"] = np.log(df["adj_close"])
    df["target"] = df["log_price"].shift(-1) - df["log_price"]


    for l in range(1, n_lags + 1):
        df[f"log_ret_lag_{l}"] = df["log_price"].diff(l)

    df = df.dropna()

    feature_cols = [c for c in df.columns if c.startswith("log_ret_lag_")]

    pred_log = model.predict(df[feature_cols])
    pred_price = df["adj_close"].values * np.exp(pred_log)
    true_price = df["adj_close"].values * np.exp(df["target"].values)

    plot_df = pd.DataFrame({
        "date": df["date"].values,
        "actual": true_price,
        "predicted": pred_price
    })

    plot_df["residual"] = plot_df["actual"] - plot_df["predicted"]

    plot_df = plot_df.tail(max_points)

    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(14, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]}
    )

    axes[0].plot(plot_df["date"], plot_df["actual"], label="Actual", linewidth=2)
    axes[0].plot(plot_df["date"], plot_df["predicted"], label="Predicted", linestyle="--")
    axes[0].set_title(f"{ticker} | Gradient Boosting Forecast (Test Set)")
    axes[0].set_ylabel("Price")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].bar(plot_df["date"], plot_df["residual"], width=1.0)
    axes[1].axhline(0, linestyle="--", linewidth=1)
    axes[1].set_ylabel("Residual")
    axes[1].set_xlabel("Date")
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()

def build_survival_dataset(
    df: pd.DataFrame,
    event_threshold: float = 0.05,
    max_horizon: int = 30
) -> pd.DataFrame:
    """
    Create survival dataset:
    - duration: days until +5% return
    - event: whether event occurred
    """

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values(["ticker", "date"])

    frames = []

    for ticker, g in data.groupby("ticker"):
        g = g.copy()
        g["ret"] = g["adj_close"].pct_change()
        g["event"] = (g["ret"] >= event_threshold).astype(int)

        g["volatility"] = g["ret"].rolling(20).std()
        g["volume_chg"] = g["volume"].pct_change()

        g = g.dropna().reset_index(drop=True)

        durations = []
        events = []

        for i in range(len(g)):
            window = g.iloc[i : i + max_horizon]
            event_idx = window["event"].idxmax() if window["event"].any() else None

            if event_idx is not None:
                durations.append(event_idx - i)
                events.append(1)
            else:
                durations.append(max_horizon)
                events.append(0)

        g["duration"] = durations
        g["event_observed"] = events
        frames.append(g)

    return pd.concat(frames, ignore_index=True)


def train_cox_model(df_surv: pd.DataFrame):
    """
    Train a single Cox model on all assets.
    """

    features = ["volatility", "volume_chg"]
    df_model = df_surv[
        ["duration", "event_observed", "ticker"] + features
    ].dropna()

    cph = CoxPHFitter()
    cph.fit(
        df_model[["duration", "event_observed"] + features],
        duration_col="duration",
        event_col="event_observed"
    )

    return cph, features

def evaluate_survival_per_asset(
    df_surv: pd.DataFrame,
    model: CoxPHFitter,
    features: list
) -> pd.DataFrame:
    """
    Evaluate survival model per asset using C-index.
    """

    results = []

    for ticker, g in df_surv.groupby("ticker"):
        g = g.dropna(subset=features + ["duration", "event_observed"])

        if len(g) < 50:
            continue

        risk_scores = model.predict_partial_hazard(g[features])

        c_index = concordance_index(
            g["duration"],
            -risk_scores,
            g["event_observed"]
        )

        event_rate = g["event_observed"].mean()

        results.append({
            "ticker": ticker,
            "C_index": round(c_index, 3),
            "event_rate": round(event_rate, 3),
            "n_samples": len(g)
        })

    return pd.DataFrame(results).sort_values("C_index", ascending=False)

def plot_survival_curves_by_risk(
    df_surv: pd.DataFrame,
    cox_model,
    feature_cols: list,
    ticker: str | None = None
):
    """
    Plot survival curves for high vs low risk groups.
    """

    df = df_surv.copy()
    if ticker is not None:
        df = df[df["ticker"] == ticker]

    df["risk_score"] = cox_model.predict_partial_hazard(df[feature_cols])

    median_risk = df["risk_score"].median()
    df["risk_group"] = np.where(
        df["risk_score"] >= median_risk, "High risk", "Low risk"
    )

    kmf = KaplanMeierFitter()

    plt.figure(figsize=(8, 5))
    for group in ["High risk", "Low risk"]:
        mask = df["risk_group"] == group
        kmf.fit(
            durations=df.loc[mask, "duration"],
            event_observed=df.loc[mask, "event"],
            label=group
        )
        kmf.plot_survival_function()

    title = "Survival curves (High vs Low risk)"
    if ticker:
        title += f" – {ticker}"

    plt.title(title)
    plt.xlabel("Days")
    plt.ylabel("Survival probability\n(P(no ≥5% increase yet))")
    plt.grid(True)
    plt.show()

def plot_risk_score_distribution(
    df_surv: pd.DataFrame,
    cox_model,
    features: list[str],
    ticker: str | None = None,
    bins: int = 50
):
    """
    Plot log-risk (log partial hazard) distribution from Cox model.
    """

    data = df_surv.copy()
    if ticker is not None:
        data = data[data["ticker"] == ticker]

    risk = cox_model.predict_partial_hazard(data[features])

    log_risk = np.log(risk)

    plt.figure(figsize=(8, 4))
    plt.hist(log_risk, bins=bins)
    plt.xlabel("Log risk score (βX)")
    plt.ylabel("Frequency")
    title = "Log-risk score distribution"
    if ticker:
        title += f" — {ticker}"
    plt.title(title)
    plt.tight_layout()
    plt.show()

def plot_survival_probability_horizon(
    df_surv: pd.DataFrame,
    cox_model,
    feature_cols: list,
    horizons=(1, 5, 10),
    ticker: str | None = None
):
    df = df_surv.copy()
    if ticker:
        df = df[df["ticker"] == ticker]

    surv_funcs = cox_model.predict_survival_function(
        df[feature_cols],
        times=horizons
    )

    mean_surv = surv_funcs.mean(axis=1)

    plt.figure(figsize=(7, 4))
    plt.plot(horizons, mean_surv, marker="o")
    plt.title("Average survival probability by horizon")
    plt.xlabel("Days ahead")
    plt.ylabel("Survival probability")
    plt.grid(True)
    plt.show()

def prepare_ranking_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create dataset for learning-to-rank.
    Target: next-day return.
    Drops rows with missing features.
    """

    d = df.copy()
    d = d.sort_values(["ticker", "date"])

    d["target_return"] = d.groupby("ticker")["ret"].shift(-1)

    feature_cols = ["ret", "volatility", "volume_chg"]

    d = d.dropna(subset=feature_cols + ["target_return"])

    return d

def train_ranking_model(train_df: pd.DataFrame):
    features = ["ret", "volatility", "volume_chg"]

    X = train_df[features]
    y = train_df["target_return"]

    model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )

    model.fit(X, y)

    return model, features

def generate_daily_rankings(
    df: pd.DataFrame,
    model,
    features
) -> pd.DataFrame:
    """
    Produce daily stock rankings based on predicted next-day returns.
    """

    d = df.copy()

    d["predicted_return"] = model.predict(d[features])

    rankings = []

    for date, g in d.groupby("date"):
        g = g.copy()

        g["predicted_rank"] = g["predicted_return"].rank(
            ascending=False,
            method="first"
        )

        g["actual_rank"] = g["target_return"].rank(
            ascending=False,
            method="first"
        )

        rankings.append(
            g[[
                "date",
                "ticker",
                "predicted_return",
                "predicted_rank",
                "target_return",
                "actual_rank"
            ]]
        )

    return pd.concat(rankings).reset_index(drop=True)

def evaluate_ranking_performance(daily_rankings: pd.DataFrame):
    scores = []

    for date, g in daily_rankings.groupby("date"):
        corr, _ = spearmanr(g["predicted_rank"], g["actual_rank"])
        scores.append(corr)

    return {
        "mean_spearman": np.nanmean(scores),
        "median_spearman": np.nanmedian(scores),
        "n_days": len(scores)
    }