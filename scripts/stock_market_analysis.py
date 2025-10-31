# -*- coding: utf-8 -*-
'''
Stock Market Analysis (clean script)
-----------------------------------
- Multi-ticker download via yfinance (auto_adjust=True)
- Uses 'Close' prices consistently (no 'Adj Close')
- Dict-based storage: stocks[ticker] is a DataFrame (OHLCV)
- Headless plotting: saves all figures into ./output
- Optional LSTM (runs only if TensorFlow/Keras is available)
- Designed to be PyCharm-friendly and GitHub-presentable
'''

from __future__ import annotations

import os
import sys
import argparse
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

# Headless plotting setup
import matplotlib
matplotlib.use('Agg')  # do not open GUI windows
import matplotlib.pyplot as plt
import seaborn as sns

OUTPUT_DIR = "../output"

_FCNT = 1
def savefig_current(name: str | None = None):
    # Save current matplotlib figure and close it to avoid memory warnings.
    global _FCNT
    if name is None:
        name = f"figure_{_FCNT:02d}.png"
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, bbox_inches='tight', dpi=150)
    plt.close()
    _FCNT += 1
    return path


def download_data(tickers: List[str], start: datetime, end: datetime) -> Dict[str, pd.DataFrame]:
    # Download OHLCV for the given tickers as a dict of DataFrames
    data = {}
    for t in tickers:
        df = yf.download(t, start=start, end=end, auto_adjust=True, progress=False)
        if df.empty:
            print(f"[warn] No data for {t}. Skipping.", file=sys.stderr)
            continue
        data[t] = df
    if not data:
        raise RuntimeError("No data downloaded. Check tickers or date range.")
    return data


def compute_moving_averages(df: pd.DataFrame, windows=(10, 20, 50)) -> pd.DataFrame:
    out = df.copy()
    for win in windows:
        out[f"MA_{win}"] = out['Close'].rolling(window=win).mean()
    return out


def plot_closing_prices(stocks: Dict[str, pd.DataFrame]):
    n = len(stocks)
    cols = 2
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4*rows), squeeze=False)
    for ax, (ticker, df) in zip(axes.flatten(), stocks.items()):
        df['Close'].plot(ax=ax, title=f"Closing Price: {ticker}")
        ax.set_xlabel("Date")
        ax.set_ylabel("Close")
    for ax in axes.flatten()[len(stocks):]:
        ax.axis('off')
    fig.tight_layout()
    savefig_current("closing_prices.png")


def plot_volume(stocks: Dict[str, pd.DataFrame]):
    n = len(stocks)
    cols = 2
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4*rows), squeeze=False)
    for ax, (ticker, df) in zip(axes.flatten(), stocks.items()):
        df['Volume'].plot(ax=ax, title=f"Volume: {ticker}")
        ax.set_xlabel("Date")
        ax.set_ylabel("Volume")
    for ax in axes.flatten()[len(stocks):]:
        ax.axis('off')
    fig.tight_layout()
    savefig_current("volumes.png")


def plot_moving_averages(stocks: Dict[str, pd.DataFrame]):
    n = len(stocks)
    cols = 2
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4*rows), squeeze=False)
    for ax, (ticker, df) in zip(axes.flatten(), stocks.items()):
        tmp = compute_moving_averages(df)
        tmp[['Close','MA_{0}'.format(10),'MA_{0}'.format(20),'MA_{0}'.format(50)]].plot(ax=ax, title=f"MAs: {ticker}")
        ax.set_xlabel("Date")
    for ax in axes.flatten()[len(stocks):]:
        ax.axis('off')
    fig.tight_layout()
    savefig_current("moving_averages.png")


def build_close_dataframe(stocks: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    # Return wide DataFrame of Close prices with columns=tickers.
    frames = []
    for t, df in stocks.items():
        frames.append(df[['Close']].rename(columns={'Close': t}))
    close_df = pd.concat(frames, axis=1)
    return close_df


def plot_daily_returns(stocks: Dict[str, pd.DataFrame]):
    n = len(stocks)
    cols = 2
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4*rows), squeeze=False)
    for ax, (ticker, df) in zip(axes.flatten(), stocks.items()):
        ret = df['Close'].pct_change()
        ret.name = "Daily Return"
        ret.plot(ax=ax, title=f"Daily Return: {ticker}")
        ax.set_xlabel("Date")
    for ax in axes.flatten()[len(stocks):]:
        ax.axis('off')
    fig.tight_layout()
    savefig_current("daily_returns.png")


def plot_correlation_heatmap(close_df: pd.DataFrame):
    plt.figure(figsize=(8, 6))
    sns.heatmap(close_df.pct_change().corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation of Daily Returns")
    savefig_current("correlation_heatmap.png")


def prepare_lstm_series(series: np.ndarray, look_back: int = 60) -> Tuple[np.ndarray, np.ndarray]:
    # Create input sequences and labels for univariate series.
    X, y = [], []
    for i in range(look_back, len(series)):
        X.append(series[i - look_back:i, 0])
        y.append(series[i, 0])
    X, y = np.array(X), np.array(y)
    # reshape to (samples, timesteps, features)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    return X, y

def try_run_lstm(close_series: pd.Series, look_back: int = 60):
    """Train a tiny LSTM if TensorFlow is available. Otherwise, skip gracefully."""
    try:
        import os
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # λιγότερα logs
        from tensorflow import keras
        from sklearn.preprocessing import MinMaxScaler
    except Exception as e:
        print(f"[info] TensorFlow not available ({e}). Skipping LSTM section.")
        return

    # scale to 0-1
    scaler = MinMaxScaler(feature_range=(0, 1))
    dataset = close_series.values.reshape(-1, 1).astype("float32")
    scaled = scaler.fit_transform(dataset)

    # train/test split (80/20)
    split = int(len(scaled) * 0.8)
    train, test = scaled[:split], scaled[split:]

    def prepare(series: np.ndarray):
        X, y = [], []
        for i in range(look_back, len(series)):
            X.append(series[i - look_back:i, 0])
            y.append(series[i, 0])
        X = np.array(X)
        y = np.array(y)
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))  # (samples, timesteps, features)
        return X, y

    X_train, y_train = prepare(train)
    # για test: “ραψιμο” του τελευταίου segment του train μπροστά στο test
    X_test, y_test = prepare(np.vstack([train[-look_back:], test]))

    model = keras.Sequential([
        keras.Input(shape=(X_train.shape[1], 1)),
        keras.layers.LSTM(50, return_sequences=True),
        keras.layers.LSTM(50, return_sequences=False),
        keras.layers.Dense(25),
        keras.layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    model.fit(X_train, y_train, epochs=3, batch_size=32, verbose=0)

    # predictions
    preds = model.predict(X_test, verbose=0).astype("float32")
    preds = scaler.inverse_transform(preds).flatten()
    true = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    # plot predictions vs true
    plt.figure(figsize=(12, 6))
    plt.plot(true, label="True")
    plt.plot(preds, label="Predicted")
    plt.title("LSTM Prediction (test set)")
    plt.legend()
    savefig_current("lstm_prediction.png")

def main(argv: List[str] | None = None):
    parser = argparse.ArgumentParser(description="Clean Stock Analysis")
    parser.add_argument('--tickers', type=str, default='AAPL,GOOG,MSFT,AMZN', help='Comma-separated tickers')
    parser.add_argument('--years', type=int, default=1, help='How many past years to fetch')
    parser.add_argument('--target', type=str, default=None, help='Target ticker for LSTM (default: first ticker)')
    args = parser.parse_args(argv)

    tickers = [t.strip().upper() for t in args.tickers.split(',') if t.strip()]
    end = datetime.now()
    start = end - timedelta(days=365*max(1, args.years))

    print(f"Downloading: {tickers} from {start.date()} to {end.date()} ...")
    stocks = download_data(tickers, start, end)

    # Basic plots
    plot_closing_prices(stocks)
    plot_volume(stocks)
    plot_moving_averages(stocks)

    # Combined close dataframe
    close_df = build_close_dataframe(stocks)
    plot_daily_returns(stocks)
    plot_correlation_heatmap(close_df)

    # LSTM on a single target ticker
    target = (args.target or tickers[0]).upper()
    if target not in stocks:
        print(f"[warn] Target {target} not in downloaded tickers; skipping LSTM.")
    else:
        try_run_lstm(stocks[target]['Close'])

    print(f"All figures saved in: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()
