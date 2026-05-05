"""
backtesting.py
==============
Walk-forward backtesting engine for the stock forecasting system.

Strategy
--------
  Long/Short: trade +1 lot when P(up) >= 0.5, else -1 lot.
  Transaction cost applied on every position change (default 10 bps).
  Risk-free rate assumed 4% annual for Sharpe calculation.

Functions
---------
backtest -- core P&L engine returning cumulative returns, drawdown, and
            risk-adjusted performance metrics.
"""

import numpy as np
import pandas as pd

from .config import TC_COST, HORIZONS


def backtest(
    yr_true:       np.ndarray,
    yc_pred:       np.ndarray,
    ref_arr:       np.ndarray,
    tc:            float = TC_COST,
    h:             int   = 1,
) -> dict:
    """
    Run a long/short backtest for a single horizon *h*.

    Parameters
    ----------
    yr_true  : (N, n_horizons) true log-returns from the test set
    yc_pred  : (N, n_horizons) predicted direction probabilities P(up)
    ref_arr  : (N,) reference Open prices (used for Buy & Hold log-returns)
    tc       : round-trip transaction cost per trade (default 10 bps)
    h        : horizon to backtest (must be in HORIZONS)

    Returns
    -------
    dict with keys:
      cum_strat  : cumulative strategy return series (array)
      cum_bah    : cumulative buy-and-hold return series (array)
      drawdown   : strategy drawdown series (array)
      sharpe     : annualised Sharpe ratio (float)
      max_dd     : maximum drawdown (float, negative)
      ann_ret    : annualised strategy return (float)
      win_rate   : fraction of profitable trades × 100 (float)
      calmar     : Calmar ratio = ann_ret / |max_dd| (float)
      sr         : per-step log-return series (array)
    """
    h_i    = HORIZONS.index(h) if h in HORIZONS else 0
    lt     = yr_true[:, h_i]

    # Signal: +1 long, -1 short based on direction probability
    sig    = np.where(yc_pred[:, h_i] >= 0.5, 1.0, -1.0)
    tc_vec = np.abs(np.diff(np.r_[0.0, sig])) * tc   # cost on each flip

    # Strategy log-return: signal × realised log-return − transaction cost
    sr    = sig * lt - tc_vec
    bah   = lt.copy()

    cum_s = np.exp(np.cumsum(sr))  - 1   # strategy wealth index − 1
    cum_b = np.exp(np.cumsum(bah)) - 1   # buy-and-hold wealth index − 1

    # Risk metrics
    rf     = 0.04 / 252                  # daily risk-free rate
    exc    = sr - rf
    sharpe = (exc.mean() / (exc.std() + 1e-9)) * np.sqrt(252)

    wealth = np.exp(np.cumsum(sr))
    peak   = np.maximum.accumulate(wealth)
    dd     = (wealth - peak) / (peak + 1e-9)   # drawdown (≤ 0)
    max_dd = dd.min()

    ann_ret = np.sum(sr) * (252 / len(sr))     # annualised return
    calmar  = ann_ret / (abs(max_dd) + 1e-9)

    return dict(
        cum_strat = cum_s,
        cum_bah   = cum_b,
        drawdown  = dd,
        sharpe    = sharpe,
        max_dd    = max_dd,
        ann_ret   = ann_ret,
        win_rate  = np.mean(sr > 0) * 100,
        calmar    = calmar,
        sr        = sr,
    )


def backtest_all_models(pred_map: dict, yr_te: np.ndarray,
                        open_te: np.ndarray,
                        stat_res: dict = None,
                        h: int = 1) -> dict:
    """
    Run backtest for all models in *pred_map* and optionally for the
    statistical ensemble.

    Parameters
    ----------
    pred_map  : {model_name: (yr_pred, yc_pred)}
    yr_te     : (N, n_horizons) true log-returns
    open_te   : (N,) reference Open prices
    stat_res  : StatisticalEnsemble result dict (optional)
    h         : horizon to backtest

    Returns
    -------
    {model_name: backtest_dict}
    """
    bt = {}

    for mn, (yr, yc) in pred_map.items():
        bt[mn] = backtest(yr_te, yc, open_te, h=h)

    if stat_res:
        all_lr_p = []
        for _, hd in stat_res.items():
            if h in hd:
                all_lr_p.append(hd[h]['predicted_lr'].values)
        if all_lr_p:
            n = min(len(p) for p in all_lr_p)
            n = min(n, len(yr_te))
            avg_p    = np.mean([p[:n] for p in all_lr_p], axis=0)
            stat_cls = np.zeros((len(yr_te), len(HORIZONS)))
            h_i      = HORIZONS.index(h) if h in HORIZONS else 0
            stat_cls[:n, h_i] = (avg_p > 0).astype(float)
            bt['statistical'] = backtest(yr_te, stat_cls, open_te, h=h)

    return bt
