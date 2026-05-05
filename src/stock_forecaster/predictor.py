"""
predictor.py
============
Save / load utilities and the V7Predictor inference class for the
CNN-BiLSTM v7 stock forecasting system.

This module is designed for *post-training* use: once models are trained
in the notebook, the entire bundle (weights + scalers + encoders + meta)
is serialised to disk.  In a new kernel — with no training code — you can
load the bundle with a single call and start predicting immediately.

Functions
---------
save_v7_bundle  -- persist all artefacts to a directory
load_v7_bundle  -- reconstruct a V7Predictor from disk

Classes
-------
V7Predictor     -- self-contained inference object with predict(),
                   predict_all_horizons(), and price_path() methods
"""

import os
import pickle

import numpy as np
import pandas as pd
import tensorflow as tf

from .config import (
    PRICE_FEATURES, MARKET_FEATURES, VOLUME_FEATURES,
    HORIZONS, LOOKBACK,
)
from .features import add_extra_features, add_log_return_target


# ── Save bundle ───────────────────────────────────────────────────────────────

def save_v7_bundle(ensemble_models: list, pipeline, ticker_encoder,
                    sector_encoder, save_dir: str = 'saved_model_v7') -> str:
    """
    Persist everything needed for future inference to *save_dir/*.

    Saved artefacts
    ---------------
    ensemble_0.keras, ensemble_1.keras, ...  — Keras model weights
    scalers.pkl                               — per-ticker StandardScalers
    ticker_encoder.pkl                        — LabelEncoder for tickers
    sector_encoder.pkl                        — LabelEncoder for sectors
    meta.pkl                                  — feature lists, horizons, etc.

    Parameters
    ----------
    ensemble_models : list of trained Keras Model objects
    pipeline        : StockPipeline instance (provides scalers + split_dates)
    ticker_encoder  : fitted sklearn LabelEncoder
    sector_encoder  : fitted sklearn LabelEncoder
    save_dir        : output directory (created if it does not exist)

    Returns
    -------
    save_dir path string
    """
    os.makedirs(save_dir, exist_ok=True)

    for i, m in enumerate(ensemble_models):
        p = os.path.join(save_dir, f'ensemble_{i}.keras')
        m.save(p)
        print(f'  [ok] ensemble_{i}.keras')

    with open(os.path.join(save_dir, 'scalers.pkl'), 'wb') as f:
        pickle.dump(pipeline.scalers, f)
    print('  [ok] scalers.pkl')

    with open(os.path.join(save_dir, 'ticker_encoder.pkl'), 'wb') as f:
        pickle.dump(ticker_encoder, f)
    with open(os.path.join(save_dir, 'sector_encoder.pkl'), 'wb') as f:
        pickle.dump(sector_encoder, f)
    print('  [ok] ticker_encoder.pkl + sector_encoder.pkl')

    meta = {
        'PRICE_FEATURES' : PRICE_FEATURES,
        'MARKET_FEATURES': MARKET_FEATURES,
        'VOLUME_FEATURES': VOLUME_FEATURES,
        'ALL_FEATURES'   : PRICE_FEATURES + MARKET_FEATURES + VOLUME_FEATURES,
        'HORIZONS'       : HORIZONS,
        'LOOKBACK'       : LOOKBACK,
        'tickers'        : list(ticker_encoder.classes_),
        'sectors'        : list(sector_encoder.classes_),
        'trained_on'     : pd.Timestamp.now().isoformat(),
        'n_ensemble'     : len(ensemble_models),
    }
    with open(os.path.join(save_dir, 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)
    print('  [ok] meta.pkl')
    print(f'\n[DONE] Bundle saved → {save_dir}/')
    return save_dir


# ── V7Predictor ───────────────────────────────────────────────────────────────

class V7Predictor:
    """
    Self-contained inference object. No training code needed after loading.

    Usage
    -----
    pred   = load_v7_bundle('saved_model_v7')
    result = pred.predict('AAPL', 'Technology', df_aapl, horizon=5)
    lrets  = pred.price_path('AAPL', 'Technology', df_aapl, max_horizon=21)

    Then pass *lrets* directly to monte_carlo.build_confidence_chart().
    """

    def __init__(self, models: list, scalers: dict, ticker_enc,
                 sector_enc, meta: dict):
        self.models     = models
        self.scalers    = scalers
        self.ticker_enc = ticker_enc
        self.sector_enc = sector_enc
        self.meta       = meta
        self.PF  = meta['PRICE_FEATURES']
        self.MF  = meta['MARKET_FEATURES']
        self.VF  = meta['VOLUME_FEATURES']
        self.LB  = meta['LOOKBACK']
        self.HOR = meta['HORIZONS']

    def _scale(self, df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        if ticker not in self.scalers:
            raise KeyError(f"No scaler for '{ticker}'.")
        sc = self.scalers[ticker]
        d  = df.copy()
        d[self.PF] = sc['price' ].transform(d[self.PF])
        d[self.MF] = sc['market'].transform(d[self.MF])
        d[self.VF] = sc['volume'].transform(d[self.VF])
        return d

    def _encode(self, ticker: str, sector: str):
        try:    tid = int(self.ticker_enc.transform([ticker])[0])
        except: tid = 0;  print(f"[WARN] Unknown ticker '{ticker}' → id 0")
        s = sector or 'Unknown'
        try:    sid = int(self.sector_enc.transform([s])[0])
        except: sid = 0
        return tid, sid

    def _window(self, df_sc: pd.DataFrame, tid: int, sid: int):
        tail = df_sc.tail(self.LB)
        if len(tail) < self.LB:
            raise ValueError(f'Need >= {self.LB} rows, got {len(tail)}.')
        X_p = tail[self.PF].values.astype('float32')[None]
        X_m = tail[self.MF].values.astype('float32')[None]
        X_v = tail[self.VF].values.astype('float32')[None]
        X_t = np.array([[tid]], dtype='int32')
        X_s = np.array([[sid]], dtype='int32')
        return X_p, X_m, X_v, X_t, X_s

    def predict(self, ticker: str, sector: str, df_raw: pd.DataFrame,
                horizon: int = 1, verbose: bool = True) -> dict:
        """
        Predict price at a single horizon.

        Parameters
        ----------
        ticker   : stock ticker (must be in training set)
        sector   : sector string (e.g. 'Technology')
        df_raw   : un-scaled per-ticker DataFrame with all feature columns
        horizon  : forecast horizon — must be one of HORIZONS

        Returns
        -------
        dict with keys: ticker, sector, current_price, horizon_days,
                        price_pred, pct_change_pred, log_return_pred,
                        direction, ensemble_preds, ensemble_std
        """
        if horizon not in self.HOR:
            raise ValueError(f'horizon must be one of {self.HOR}')
        h_idx    = self.HOR.index(horizon)
        tid, sid = self._encode(ticker, sector)
        df_sc    = self._scale(df_raw.copy(), ticker)
        inputs   = self._window(df_sc, tid, sid)

        preds = []
        for model in self.models:
            out = model.predict(inputs, verbose=0)
            reg = out[0] if isinstance(out, (list, tuple)) else out
            preds.append(float(reg[0, h_idx]))

        log_ret   = float(np.mean(preds))
        S0        = float(df_raw['Open'].iloc[-1])
        price_hat = S0 * np.exp(log_ret)
        pct       = (np.exp(log_ret) - 1) * 100

        result = dict(
            ticker=ticker, sector=sector, horizon_days=horizon,
            current_price=round(S0, 4), log_return_pred=round(log_ret, 6),
            price_pred=round(price_hat, 4), pct_change_pred=round(pct, 3),
            direction='UP' if log_ret > 0 else 'DOWN',
            ensemble_preds=[round(p, 6) for p in preds],
            ensemble_std=round(float(np.std(preds)), 6),
        )
        if verbose:
            arrow = 'UP (+)' if log_ret > 0 else 'DOWN (-)'
            print(f'\n{ticker} | H={horizon}d | '
                  f'${S0:.4f} → ${price_hat:.4f} ({pct:+.2f}%) | '
                  f'{arrow} | ensemble_std={result["ensemble_std"]:.5f}')
        return result

    def predict_all_horizons(self, ticker: str, sector: str,
                              df_raw: pd.DataFrame) -> dict:
        """Return {horizon: result_dict} for all HORIZONS."""
        return {h: self.predict(ticker, sector, df_raw, horizon=h, verbose=False)
                for h in self.HOR}

    def price_path(self, ticker: str, sector: str,
                   df_raw: pd.DataFrame, max_horizon: int = 21) -> np.ndarray:
        """
        Return log-return array for horizons ≤ *max_horizon*.
        Pass the result directly to monte_carlo.build_confidence_chart().
        """
        horizons     = [h for h in self.HOR if h <= max_horizon]
        all_h_result = self.predict_all_horizons(ticker, sector, df_raw)
        return np.array([all_h_result[h]['log_return_pred'] for h in horizons])


# ── Load bundle ───────────────────────────────────────────────────────────────

def load_v7_bundle(save_dir: str = 'saved_model_v7') -> V7Predictor:
    """
    Load a saved bundle and return a V7Predictor ready for inference.

    No training code or GPU required. The RotaryPE custom layer is
    re-defined inline so the model loads correctly in a fresh kernel.

    Parameters
    ----------
    save_dir : path to the directory created by save_v7_bundle()

    Returns
    -------
    V7Predictor instance
    """

    # Re-define RotaryPE so tf.keras.models.load_model can resolve it
    class _RotaryPE(tf.keras.layers.Layer):
        def call(self, x):
            shape = tf.shape(x);  T = shape[1];  D = x.shape[-1]
            if D is None: return x
            half = D // 2
            pos  = tf.cast(tf.range(T), tf.float32)[:, None]
            dim  = tf.cast(tf.range(half), tf.float32)[None, :]
            freq = 1.0 / (10000.0 ** (2.0 * dim / float(D)))
            ang  = pos * freq
            sin  = tf.cast(tf.sin(ang), x.dtype)
            cos  = tf.cast(tf.cos(ang), x.dtype)
            x1, x2 = x[..., :half], x[..., half:D]
            return tf.concat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
        def get_config(self):
            return super().get_config()

    print(f'[Loading] {save_dir}/')
    models = []
    for i in range(10):
        p = os.path.join(save_dir, f'ensemble_{i}.keras')
        if not os.path.exists(p):
            break
        models.append(tf.keras.models.load_model(
            p, compile=False, custom_objects={'RotaryPE': _RotaryPE}))
        print(f'  [ok] ensemble_{i}.keras')

    def _load(name):
        with open(os.path.join(save_dir, name), 'rb') as f:
            return pickle.load(f)

    scalers    = _load('scalers.pkl')
    ticker_enc = _load('ticker_encoder.pkl')
    sector_enc = _load('sector_encoder.pkl')
    meta       = _load('meta.pkl')

    pred = V7Predictor(models, scalers, ticker_enc, sector_enc, meta)
    print(f'[ok] Bundle loaded — {len(models)} model(s), '
          f'{len(scalers)} ticker scalers.')
    return pred
