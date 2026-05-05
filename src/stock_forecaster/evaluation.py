"""
evaluation.py
=============
Inference wrappers and evaluation metrics for the v7 forecasting system.
"""

import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

from .config import PRICE_FEATURES, HORIZONS

REGIME_LABELS = {0: 'Calm Bull', 1: 'Calm Bear', 2: 'Volatile Bull',
                 3: 'Volatile Bear', 4: 'Crisis'}
REGIME_COLORS = {0: '#4CAF50', 1: '#F44336', 2: '#FF9800',
                 3: '#9C27B0', 4: '#795548'}


def predict_ensemble(models, Xp, Xm, Xv, Xt, Xs):
    """Average predictions from all ensemble models (proposed v7 format)."""
    reg_preds, cls_preds = [], []
    for m in models:
        preds = m.predict([Xp, Xm, Xv, Xt, Xs], verbose=0)
        reg_preds.append(preds[0]);  cls_preds.append(preds[1])
    return np.mean(reg_preds, axis=0), np.mean(cls_preds, axis=0)


def predict_split_multi(models, split_tuple):
    """Run ensemble on a 9-tuple split; return {horizon: DataFrame}."""
    Xp, Xm, Xv, Xt, Xs, y_reg, y_cls, open_t, dates = split_tuple
    y_reg_pred, y_cls_pred = predict_ensemble(models, Xp, Xm, Xv, Xt, Xs)
    results = {}
    for i, h in enumerate(HORIZONS):
        lt, lp = y_reg[:, i], y_reg_pred[:, i]
        cls_true, cls_pred = y_cls[:, i], y_cls_pred[:, i]
        act_p    = open_t * np.exp(lt);  pred_p = open_t * np.exp(lp)
        residual = pred_p - act_p
        results[h] = pd.DataFrame({
            'date'           : dates[:, i] if dates.ndim > 1 else dates,
            'actual_price'   : act_p,
            'predicted_price': pred_p,
            'log_ret_true'   : lt,
            'log_ret_pred'   : lp,
            'cls_prob'       : cls_pred,
            'residual'       : residual,
            'abs_error'      : np.abs(residual),
            'pct_error'      : np.abs(residual) / (act_p + 1e-9) * 100,
            'dir_correct_cls': ((cls_pred >= 0.5) == cls_true.astype(bool)).astype(float),
            'dir_correct_reg': ((lp >= 0.0) == (lt >= 0.0)).astype(float),
        })
    return results


def horizon_metrics_v7(df_h):
    """Per-horizon metric dict for proposed model DataFrames."""
    lr_corr = np.corrcoef(df_h['log_ret_true'], df_h['log_ret_pred'])[0, 1]
    return dict(mae=df_h['abs_error'].mean(), rmse=np.sqrt((df_h['residual']**2).mean()),
                mape=df_h['pct_error'].mean(), bias=df_h['residual'].mean(),
                lr_corr=lr_corr,
                dir_acc_cls=df_h['dir_correct_cls'].mean() * 100,
                dir_acc_reg=df_h['dir_correct_reg'].mean() * 100,
                n=len(df_h))


def infer(model_or_list, is_proposed=False,
          Xp=None, Xm=None, Xv=None, Xt=None, Xs=None, X=None):
    """Unified inference for proposed (5-input) and benchmark (flat) models."""
    if is_proposed:
        rr, cc = [], []
        for m in (model_or_list if isinstance(model_or_list, list) else [model_or_list]):
            p = m.predict([Xp, Xm, Xv, Xt, Xs], verbose=0, batch_size=512)
            rr.append(p[0]);  cc.append(p[1])
        return np.mean(rr, 0), np.mean(cc, 0)
    p = model_or_list.predict(X, verbose=0, batch_size=512)
    return p[0], p[1]


def metrics(yr_true, yr_pred, yc_pred, ref_price_arr):
    """MAPE / RMSE / DirAcc / IC per horizon for any DL model."""
    res = {}
    for i, h in enumerate(HORIZONS):
        lt, lp = yr_true[:, i], yr_pred[:, i]
        ap = ref_price_arr * np.exp(lt);  pp = ref_price_arr * np.exp(lp)
        mape = np.mean(np.abs(ap - pp) / (np.abs(ap) + 1e-9)) * 100
        rmse = np.sqrt(np.mean((lp - lt) ** 2))
        dt   = (lt > 0).astype(float)
        ic   = float(np.corrcoef(lt, lp)[0, 1]) if np.std(lp) > 0 else 0.0
        res[h] = dict(mape=mape, rmse=rmse, ic=ic, n=len(lt),
                      dir_acc_reg=np.mean((lp > 0).astype(float) == dt) * 100,
                      dir_acc_cls=np.mean((yc_pred[:, i] >= 0.5).astype(float) == dt) * 100)
    return res


def stat_metrics(stat_results_dict):
    """Compute metrics from StatisticalEnsemble result dict."""
    pool = {h: {'lt': [], 'lp': [], 'cl': []} for h in HORIZONS}
    for _, hd in stat_results_dict.items():
        for h, df in hd.items():
            pool[h]['lt'].extend(df['actual_lr'].tolist())
            pool[h]['lp'].extend(df['predicted_lr'].tolist())
            pool[h]['cl'].extend(df['close'].tolist())
    res = {}
    for h in HORIZONS:
        lt = np.array(pool[h]['lt']);  lp = np.array(pool[h]['lp'])
        cl = np.array(pool[h]['cl'])
        if len(lt) == 0:
            res[h] = dict(mape=0, rmse=0, dir_acc_reg=50, dir_acc_cls=50, ic=0, n=0); continue
        ap = cl * np.exp(lt);  pp = cl * np.exp(lp)
        mape = np.mean(np.abs(ap - pp) / (np.abs(ap) + 1e-9)) * 100
        rmse = np.sqrt(np.mean((lp - lt) ** 2))
        da   = np.mean((lp > 0) == (lt > 0)) * 100
        ic   = float(np.corrcoef(lt, lp)[0, 1]) if np.std(lp) > 0 else 0.0
        res[h] = dict(mape=mape, rmse=rmse, dir_acc_reg=da, dir_acc_cls=da, ic=ic, n=len(lt))
    return res


def regime_labels(Xp_arr):
    """Derive market regime label for each test sample from scaled price features."""
    try:
        vix_i   = PRICE_FEATURES.index('regime_vix')
        trend_i = PRICE_FEATURES.index('regime_trend')
        vol_i   = PRICE_FEATURES.index('regime_vol')
    except ValueError:
        return np.zeros(len(Xp_arr), int)
    vix   = Xp_arr[:, -1, vix_i]
    trend = Xp_arr[:, -1, trend_i]
    vol   = Xp_arr[:, -1, vol_i]
    return np.where(vix >= 3, 4,
           np.where((vol == 1) & (trend == 1), 2,
           np.where((vol == 1) & (trend == 0), 3,
           np.where(trend == 1, 0, 1)))).astype(int)


def evaluate_all_tickers(ensemble_models, ticker_data):
    """Parallel per-ticker evaluation; returns aggregated summary DataFrame."""
    def _eval(ticker, splits):
        h_test = predict_split_multi(ensemble_models, splits['test'])
        return [{'ticker': ticker, 'horizon': h, **horizon_metrics_v7(h_test[h])}
                for h in HORIZONS]

    rows, failed = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(_eval, t, s): t for t, s in ticker_data.items()}
        for fut in as_completed(futures):
            t = futures[fut]
            try:   rows.extend(fut.result())
            except Exception as e:
                failed.append(t); print(f'[WARN] {t}: {e}')
    if failed:
        print(f'[WARN] {len(failed)} tickers failed: {failed}')
    return pd.DataFrame(rows)
