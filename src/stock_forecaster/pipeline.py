"""
pipeline.py
===========
Sliding-window construction and per-ticker data pipeline for the
CNN-BiLSTM v7 stock forecasting system.

Classes
-------
StockPipeline  -- chronological split, per-feature scaling, window generation

Functions
---------
build_windows  -- convert a scaled per-ticker DataFrame into 9-tuple arrays
stack_pool     -- concatenate a list of 9-tuple splits into pooled arrays
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import (
    PRICE_FEATURES, MARKET_FEATURES, VOLUME_FEATURES,
    TARGET_COLS, HORIZONS,
    LOOKBACK, TRAIN_FRAC, VAL_FRAC,
)
from .features import add_log_return_target


# ── Sliding-window builder ────────────────────────────────────────────────────

def build_windows(
    df: pd.DataFrame,
    ticker_id: int,
    sector_id: int,
    lookback: int = LOOKBACK,
    horizons: list = HORIZONS,
) -> tuple:
    """
    Convert a scaled, per-ticker DataFrame into a 9-tuple of arrays.

    Returns
    -------
    (X_price, X_market, X_volume, X_ticker, X_sector,
     y_reg, y_cls, open_t, dates)

    Shapes (N = number of windows)
    --------------------------------
    X_price   : (N, lookback, n_price_features)
    X_market  : (N, lookback, n_market_features)
    X_volume  : (N, lookback, n_volume_features)
    X_ticker  : (N, 1)   int32
    X_sector  : (N, 1)   int32
    y_reg     : (N, n_horizons)  log-return targets
    y_cls     : (N, n_horizons)  binary direction (1 = positive return)
    open_t    : (N,)     un-scaled Open price at forecast origin
    dates     : (N, n_horizons)  forecast target dates
    """
    max_h      = max(horizons)
    price_arr  = df[PRICE_FEATURES].values.astype(np.float32)
    market_arr = df[MARKET_FEATURES].values.astype(np.float32)
    volume_arr = df[VOLUME_FEATURES].values.astype(np.float32)
    target_arr = df[TARGET_COLS].values.astype(np.float32)
    open_arr   = df['Open_t'].values
    date_arr   = df['Date'].values

    X_p, X_m, X_v = [], [], []
    y_reg_list, y_cls_list = [], []
    open_list, date_list, ticker_list, sector_list = [], [], [], []

    for i in range(lookback, len(df) - max_h):
        X_p.append(price_arr [i - lookback : i])
        X_m.append(market_arr[i - lookback : i])
        X_v.append(volume_arr[i - lookback : i])

        reg = target_arr[i]
        cls = (reg > 0).astype(np.float32)

        y_reg_list.append(reg)
        y_cls_list.append(cls)
        open_list.append(open_arr[i])
        date_list.append(np.array([date_arr[i + h] for h in horizons]))
        ticker_list.append(ticker_id)
        sector_list.append(sector_id)

    return (
        np.array(X_p,          dtype=np.float32),
        np.array(X_m,          dtype=np.float32),
        np.array(X_v,          dtype=np.float32),
        np.array(ticker_list,  dtype=np.int32).reshape(-1, 1),
        np.array(sector_list,  dtype=np.int32).reshape(-1, 1),
        np.array(y_reg_list,   dtype=np.float32),
        np.array(y_cls_list,   dtype=np.float32),
        np.array(open_list,    dtype=np.float64),
        np.array(date_list),
    )


# ── Per-ticker pipeline ───────────────────────────────────────────────────────

class StockPipeline:
    """
    End-to-end per-ticker data processing pipeline.

    Responsibilities
    ----------------
    1. Clean and forward-fill market features (up to 3 days)
    2. Chronological train / val / test split (no lookahead)
    3. Fit StandardScaler on train, apply to all three splits
    4. Build sliding windows for each split via build_windows()

    Attributes
    ----------
    scalers      : dict  -- {ticker: {'price': ..., 'market': ..., 'volume': ...}}
    split_dates  : dict  -- {ticker: {'train_end': ..., 'val_end': ..., 'test_end': ...}}
    """

    def __init__(
        self,
        lookback:   int   = LOOKBACK,
        train_frac: float = TRAIN_FRAC,
        val_frac:   float = VAL_FRAC,
    ):
        self.lookback   = lookback
        self.train_frac = train_frac
        self.val_frac   = val_frac
        self.scalers     = {}
        self.split_dates = {}

    @staticmethod
    def _clean(df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_values('Date').reset_index(drop=True)
        df[MARKET_FEATURES] = df[MARKET_FEATURES].ffill(limit=3)
        all_feats = PRICE_FEATURES + MARKET_FEATURES + VOLUME_FEATURES
        return df.dropna(subset=all_feats)

    def _chron_split(self, df: pd.DataFrame):
        n     = len(df)
        t_end = int(n * self.train_frac)
        v_end = int(n * (self.train_frac + self.val_frac))
        return df.iloc[:t_end].copy(), df.iloc[t_end:v_end].copy(), df.iloc[v_end:].copy()

    def _scale(self, train_df, val_df, test_df, ticker: str):
        sc = {
            'price' : StandardScaler(),
            'market': StandardScaler(),
            'volume': StandardScaler(),
        }
        sc['price' ].fit(train_df[PRICE_FEATURES])
        sc['market'].fit(train_df[MARKET_FEATURES])
        sc['volume'].fit(train_df[VOLUME_FEATURES])
        self.scalers[ticker] = sc

        def apply(df):
            d = df.copy()
            d[PRICE_FEATURES]  = sc['price' ].transform(d[PRICE_FEATURES])
            d[MARKET_FEATURES] = sc['market'].transform(d[MARKET_FEATURES])
            d[VOLUME_FEATURES] = sc['volume'].transform(d[VOLUME_FEATURES])
            return d

        return apply(train_df), apply(val_df), apply(test_df)

    def process(
        self,
        df_raw:    pd.DataFrame,
        ticker:    str,
        ticker_id: int,
        sector_id: int,
    ) -> dict:
        """
        Full pipeline for a single ticker.

        Parameters
        ----------
        df_raw    : raw per-ticker DataFrame (un-scaled, with all feature cols)
        ticker    : ticker symbol string (used as scaler key)
        ticker_id : integer id from LabelEncoder
        sector_id : integer id from sector LabelEncoder

        Returns
        -------
        dict with keys 'train', 'val', 'test', each a 9-tuple from build_windows()
        """
        df = self._clean(df_raw.copy())
        df = add_log_return_target(df)

        min_rows = self.lookback + max(HORIZONS) + 10
        if len(df) < min_rows:
            raise ValueError(f'Only {len(df)} rows; need >= {min_rows}.')

        tr_raw, va_raw, te_raw = self._chron_split(df)

        self.split_dates[ticker] = {
            'train_end': tr_raw['Date'].iloc[-1],
            'val_end'  : va_raw['Date'].iloc[-1],
            'test_end' : te_raw['Date'].iloc[-1],
        }

        # Preserve un-scaled Open and Date before scaling overwrites them
        for s in (tr_raw, va_raw, te_raw):
            s['_Open_t_raw'] = s['Open_t'].values
            s['_Date_raw']   = s['Date'].values

        tr_sc, va_sc, te_sc = self._scale(tr_raw, va_raw, te_raw, ticker)

        for sc, raw in zip((tr_sc, va_sc, te_sc), (tr_raw, va_raw, te_raw)):
            sc['Open_t'] = raw['_Open_t_raw']
            sc['Date']   = raw['_Date_raw']

        return {
            name: build_windows(
                s,
                ticker_id=ticker_id,
                sector_id=sector_id,
                lookback=self.lookback,
            )
            for name, s in zip(('train', 'val', 'test'), (tr_sc, va_sc, te_sc))
        }


# ── Pool stacker ──────────────────────────────────────────────────────────────

def stack_pool(pool_list: list) -> tuple:
    """
    Concatenate a list of 9-tuples (one per ticker) into a single pooled 9-tuple.

    Parameters
    ----------
    pool_list : list of 9-tuples from build_windows()

    Returns
    -------
    Single 9-tuple with arrays concatenated along axis 0
    """
    return tuple(
        np.concatenate([s[i] for s in pool_list], axis=0)
        for i in range(9)
    )
