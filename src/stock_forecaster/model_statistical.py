"""
model_statistical.py
====================
Statistical ensemble benchmark: ARIMA + GARCH + Prophet weighted forecast.

This module provides a classical baseline against which all deep learning
models are compared. It intentionally uses no price-prediction neural
network — only interpretable parametric models fitted per ticker.

Ensemble weights
----------------
  ARIMA  : 0.40  — captures auto-regressive trend from log-price
  GARCH  : 0.20  — volatility-adjusted directional signal
  Prophet: 0.40  — seasonality + trend change-points
  (If Prophet is unavailable: ARIMA 0.65, GARCH 0.35)

References
----------
  ARIMA    : Box & Jenkins, 1970
  GARCH    : Bollerslev, 1986
  Prophet  : Taylor & Letham, 2018  https://doi.org/10.1080/00031305.2017.1380080
"""

import warnings
import numpy as np
import pandas as pd

from .config import ARIMA_ORDER, GARCH_P, GARCH_Q, STAT_LOOKBACK, HORIZONS

warnings.filterwarnings('ignore')

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False


# ── StatisticalEnsemble class ─────────────────────────────────────────────────

class StatisticalEnsemble:
    """
    Fit ARIMA, GARCH, and (optionally) Prophet to a price series, then
    produce weighted log-return forecasts for arbitrary horizons.

    Usage
    -----
    se = StatisticalEnsemble()
    se.fit(price_array)          # numpy array of Close prices
    lr = se.predict(horizon=5, last_price=152.0)
    """

    W = {'arima': 0.40, 'garch': 0.20, 'prophet': 0.40}

    def __init__(self, use_prophet: bool = PROPHET_AVAILABLE):
        self.use_prophet = use_prophet
        self._arima = self._garch = self._prophet = None

    def fit(self, prices: np.ndarray) -> 'StatisticalEnsemble':
        """
        Fit all three component models to *prices* (un-logged Close values).

        Failures in any component are silently caught; missing components
        contribute zero to the ensemble.
        """
        log_p   = np.log(prices + 1e-9)
        log_ret = np.diff(log_p)

        # ── ARIMA ─────────────────────────────────────────────────────────────
        try:
            from statsmodels.tsa.arima.model import ARIMA as _ARIMA
            self._arima = _ARIMA(log_p, order=ARIMA_ORDER).fit()
        except Exception:
            try:
                from pmdarima import auto_arima
                self._arima = auto_arima(log_p, seasonal=False,
                                         error_action='ignore', suppress_warnings=True)
            except Exception:
                pass

        # ── GARCH ─────────────────────────────────────────────────────────────
        try:
            from arch import arch_model
            gm = arch_model(log_ret * 100, vol='Garch',
                            p=GARCH_P, q=GARCH_Q, dist='normal', rescale=False)
            self._garch = gm.fit(disp='off', show_warning=False)
        except Exception:
            pass

        # ── Prophet ───────────────────────────────────────────────────────────
        if self.use_prophet:
            try:
                n  = len(prices)
                ds = pd.bdate_range('2010-01-01', periods=n)
                pf = pd.DataFrame({'ds': ds, 'y': log_p})
                self._prophet = Prophet(
                    yearly_seasonality=True,
                    weekly_seasonality=True,
                    changepoint_prior_scale=0.05,
                    uncertainty_samples=0,
                ).fit(pf, algorithm='LBFGS')
            except Exception:
                pass

        return self

    def predict(self, h: int, last_price: float) -> float:
        """
        Forecast log-return at horizon *h* days ahead.

        Parameters
        ----------
        h          : forecast horizon in trading days
        last_price : current Open price (un-logged)

        Returns
        -------
        Weighted log-return forecast (scalar float)
        """
        base_log_p = np.log(last_price + 1e-9)
        preds = {}

        # ARIMA forecast
        if self._arima is not None:
            try:
                fc = (self._arima.forecast(steps=h)
                      if hasattr(self._arima, 'forecast')
                      else self._arima.predict(n_periods=h))
                val = fc.iloc[-1] if hasattr(fc, 'iloc') else fc[-1]
                preds['arima'] = float(val) - base_log_p
            except Exception:
                preds['arima'] = 0.0
        else:
            preds['arima'] = 0.0

        # GARCH volatility-adjusted sign
        if self._garch is not None:
            try:
                fc_var = self._garch.forecast(horizon=h, reindex=False)
                vol_h  = float(np.sqrt(fc_var.variance.values[-1, -1])) / 100
                sign   = np.sign(preds['arima'])
                preds['garch'] = sign * vol_h * 0.5
            except Exception:
                preds['garch'] = 0.0
        else:
            preds['garch'] = 0.0

        # Prophet forecast
        if self._prophet is not None:
            try:
                fut  = self._prophet.make_future_dataframe(
                    periods=h, freq='B', include_history=False)
                fc_p = self._prophet.predict(fut)
                preds['prophet'] = float(fc_p['yhat'].iloc[-1]) - base_log_p
            except Exception:
                preds['prophet'] = preds['arima']
        else:
            preds['prophet'] = preds['arima']

        # Weighted combination
        if self.use_prophet:
            return (preds['arima']   * self.W['arima'] +
                    preds['garch']   * self.W['garch'] +
                    preds['prophet'] * self.W['prophet'])
        return preds['arima'] * 0.65 + preds['garch'] * 0.35


# ── Batch evaluation helper ───────────────────────────────────────────────────

def run_stat_ensemble(ticker_data_dict: dict, all_dfs_dict: dict,
                      pipeline) -> dict:
    """
    Fit a StatisticalEnsemble per ticker using its training data, then
    generate predictions for every test window.

    Parameters
    ----------
    ticker_data_dict : {ticker: {'train': 9-tuple, 'val': 9-tuple, 'test': 9-tuple}}
    all_dfs_dict     : {ticker: DataFrame with 'date' and 'close' columns}
    pipeline         : StockPipeline instance (for split_dates)

    Returns
    -------
    {ticker: {horizon: DataFrame(date, actual_lr, predicted_lr, close)}}
    """
    results = {}

    for ticker, splits in ticker_data_dict.items():
        ts = splits['test']
        if ts is None:
            continue

        # 9-tuple: X_p, X_m, X_v, X_t, X_s, y_reg, y_cls, open_t, dates
        _, _, _, _, _, Yr_, _, Open_, Dt_ = ts

        df  = all_dfs_dict[ticker].sort_values('date')
        sd  = pipeline.split_dates.get(ticker, {})
        t_end = sd.get('train_end', df['date'].median())
        t_end = pd.to_datetime(t_end)
        df['date'] = pd.to_datetime(df['date'])

        prices = df[df['date'] <= t_end]['close'].values[-STAT_LOOKBACK:]
        if len(prices) < 30:
            continue

        try:
            se = StatisticalEnsemble().fit(prices)
        except Exception as e:
            print(f'  [STAT SKIP] {ticker}: {e}')
            continue

        ticker_res = {}
        for h_i, h in enumerate(HORIZONS):
            rows = []
            for i in range(len(Open_)):
                try:
                    pred_lr = se.predict(h, float(Open_[i]))
                except Exception:
                    pred_lr = 0.0
                rows.append({
                    'date'        : Dt_[i][h_i] if hasattr(Dt_[i], '__len__') else Dt_[i],
                    'actual_lr'   : float(Yr_[i, h_i]),
                    'predicted_lr': pred_lr,
                    'close'       : float(Open_[i]),
                })
            ticker_res[h] = pd.DataFrame(rows)
        results[ticker] = ticker_res

    return results
