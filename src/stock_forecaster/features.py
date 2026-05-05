"""
features.py
===========
Feature engineering, target construction, and label encoding utilities
for the CNN-BiLSTM v7 stock forecasting system.

Functions
---------
build_ticker_encoder  -- LabelEncoder fitted on all unique tickers
build_sector_encoder  -- LabelEncoder fitted on all unique sectors
add_log_return_target -- multi-horizon log-return targets
winsorize_targets     -- clip extreme return values by quantile
add_extra_features    -- Bollinger Band, RSI divergence, ATR, v7 regime features
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from .config import PRICE_FEATURES, HORIZONS


# ── Encoder builders ──────────────────────────────────────────────────────────

def build_ticker_encoder(df: pd.DataFrame) -> LabelEncoder:
    """Fit and return a LabelEncoder over every unique ticker in *df*."""
    le = LabelEncoder()
    le.fit(df['Ticker'].unique())
    print(f'Ticker encoder: {len(le.classes_)} tickers')
    return le


def build_sector_encoder(df: pd.DataFrame) -> LabelEncoder:
    """Fit and return a LabelEncoder over every unique sector in *df*."""
    le = LabelEncoder()
    le.fit(df['Sector'].fillna('Unknown').unique())
    print(f'Sector encoder: {len(le.classes_)} sectors -> {le.classes_.tolist()}')
    return le


# ── Target engineering ────────────────────────────────────────────────────────

def add_log_return_target(df: pd.DataFrame, horizons: list = HORIZONS) -> pd.DataFrame:
    """
    Add forward log-return columns for each horizon.

    target_h{h} = log( Open_{t+h} / Open_t )

    Rows where any target is NaN (last *max_h* rows per ticker) are dropped.
    """
    df = df.sort_values('Date').reset_index(drop=True)
    df['Open_t'] = df['Open'].copy()
    target_cols = []
    for h in horizons:
        col = f'target_h{h}'
        df[col] = np.log(df['Open'].shift(-h) / df['Open'])
        target_cols.append(col)
    df = df.dropna(subset=target_cols).reset_index(drop=True)
    return df


def winsorize_targets(y: np.ndarray, lower: float = 0.005, upper: float = 0.995) -> np.ndarray:
    """
    Clip each horizon column of *y* at the given quantile bounds.

    Prevents extreme log-returns from dominating gradient updates during
    the early training epochs.
    """
    out = y.copy()
    for col in range(y.shape[1]):
        lo = np.quantile(y[:, col], lower)
        hi = np.quantile(y[:, col], upper)
        out[:, col] = np.clip(y[:, col], lo, hi)
    return out


# ── Feature engineering ───────────────────────────────────────────────────────

def add_extra_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute and append all v7 derived features to *df* in-place.

    v6 features added
    -----------------
    bb_width        -- Bollinger Band width (2σ / μ) over 20-day window
    rsi_divergence  -- 14-period RSI minus 5-period RSI
    price_vs_ma20   -- (Close - MA20) / MA20  (normalised deviation)
    atr_14          -- Average True Range over 14 days

    v7 regime features added
    ------------------------
    regime_vix   -- VIX-based market fear bucket
                     0 = calm (VIX<15), 1 = normal (15-25),
                     2 = elevated (25-35), 3 = crisis (VIX>35)
    regime_trend -- 1 if SP500 is above its 200-day MA (bull), else 0
    regime_vol   -- 1 if short-term vol > long-term vol (expanding)
    """
    df = df.sort_values(['Ticker', 'Date']).reset_index(drop=True)

    # ── Bollinger Band width ──────────────────────────────────────────────────
    roll_std  = df.groupby('Ticker')['Close'].transform(
        lambda x: x.rolling(20, min_periods=10).std())
    roll_mean = df.groupby('Ticker')['Close'].transform(
        lambda x: x.rolling(20, min_periods=10).mean())
    df['bb_width'] = (2 * roll_std) / (roll_mean.abs() + 1e-9)

    # ── RSI divergence ────────────────────────────────────────────────────────
    def rsi_series(series, period):
        delta = series.diff()
        gain  = delta.clip(lower=0).rolling(period, min_periods=period).mean()
        loss  = (-delta.clip(upper=0)).rolling(period, min_periods=period).mean()
        return 100 - (100 / (1 + gain / (loss + 1e-9)))

    rsi5 = df.groupby('Ticker')['Close'].transform(lambda x: rsi_series(x, 5))
    df['rsi_divergence'] = df['rsi_14'] - rsi5
    df['price_vs_ma20']  = (df['Close'] - df['ma_20']) / (df['ma_20'].abs() + 1e-9)

    # ── ATR-14 ────────────────────────────────────────────────────────────────
    prev_close = df.groupby('Ticker')['Close'].shift(1)
    tr = pd.concat([
        df['High'] - df['Low'],
        (df['High'] - prev_close).abs(),
        (df['Low']  - prev_close).abs(),
    ], axis=1).max(axis=1)
    df['atr_14'] = tr.groupby(df['Ticker']).transform(
        lambda x: x.rolling(14, min_periods=5).mean())

    # ── v7: VIX regime ────────────────────────────────────────────────────────
    df['regime_vix'] = pd.cut(
        df['VIX'],
        bins=[0, 15, 25, 35, 9999],
        labels=[0, 1, 2, 3],
    ).astype(float).fillna(1.0)

    # ── v7: Trend regime (SP500 vs 200-day MA) ────────────────────────────────
    dates_sorted   = df.sort_values('Date')
    sp500_by_date  = dates_sorted.drop_duplicates('Date').set_index('Date')['SP500']
    sp500_ma200    = sp500_by_date.rolling(200, min_periods=50).mean()
    sp500_ma200_map = sp500_ma200.to_dict()
    df['_sp500_ma200'] = df['Date'].map(sp500_ma200_map)
    df['regime_trend'] = (df['SP500'] > df['_sp500_ma200']).astype(float).fillna(0.5)
    df.drop(columns=['_sp500_ma200'], inplace=True)

    # ── v7: Volatility regime ─────────────────────────────────────────────────
    df['regime_vol'] = (df['stock_vol_10d'] > df['stock_vol_20d']).astype(float)

    print(f'All features added. Total price features: {len(PRICE_FEATURES)}')
    print(f'  regime_vix   : {df["regime_vix"].value_counts().sort_index().to_dict()}')
    print(f'  regime_trend : {df["regime_trend"].value_counts().to_dict()}')
    print(f'  regime_vol   : {df["regime_vol"].value_counts().to_dict()}')
    return df
