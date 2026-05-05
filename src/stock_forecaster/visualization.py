"""
visualization.py
================
All plotting utilities for the CNN-BiLSTM v7 stock forecasting research pipeline.

Figures produced
----------------
  Fig 1  -- Metric comparison across horizons (MAPE / RMSE / DirAcc)
  Fig 2  -- Actual vs Predicted prices per model (first ticker, H=1)
  Fig 3  -- Backtesting: cumulative returns, drawdown, Sharpe bar chart
  Fig 4  -- Rolling direction accuracy + regime heatmap
  Fig 5  -- Volatility robustness analysis
  Fig 6  -- Grand summary dashboard (all metrics, all models)

  Training history  -- loss + MAE/accuracy curves per ensemble model
  Per-ticker dashboard -- 6-panel deep-dive for a single ticker
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches

from .config import (
    HORIZONS, PRICE_FEATURES,
    PALETTE, MODEL_NAMES,
)
from .evaluation import REGIME_LABELS, predict_split_multi, horizon_metrics_v7


# ── Training history plots ────────────────────────────────────────────────────

def plot_proposed_history(ensemble_history: list, save: bool = True):
    """Loss and MAE / accuracy curves for the proposed ensemble."""
    N  = len(ensemble_history)
    fig, axes = plt.subplots(N, 2, figsize=(14, 4 * N))
    if N == 1:
        axes = axes.reshape(1, -1)
    for i, hist in enumerate(ensemble_history):
        h  = hist.history
        ep = range(1, len(h['loss']) + 1)
        axes[i, 0].plot(ep, h['loss'],     'b-', lw=1, label='Train')
        axes[i, 0].plot(ep, h['val_loss'], 'r-', lw=1, label='Val')
        axes[i, 0].set_title(f'Model {i+1} — Loss', fontsize=10)
        axes[i, 0].legend();  axes[i, 0].grid(alpha=0.3)
        reg_key = 'regression_out_mae';  cls_key = 'classification_out_accuracy'
        if reg_key in h:
            axes[i, 1].plot(ep, h[reg_key], 'b-', lw=1, label='Reg MAE')
        if cls_key in h:
            ax2 = axes[i, 1].twinx()
            ax2.plot(ep, h[cls_key],               'g-', lw=1, label='Cls Acc')
            ax2.plot(ep, h[f'val_{cls_key}'],       lw=1, color='orange',
                     linestyle='--', label='Val Cls Acc')
            ax2.set_ylabel('Classification Accuracy', color='green')
            ax2.legend(loc='lower right', fontsize=7)
        axes[i, 1].set_title(f'Model {i+1} — MAE & Accuracy', fontsize=10)
        axes[i, 1].legend(loc='upper right', fontsize=7);  axes[i, 1].grid(alpha=0.3)
    plt.suptitle('Proposed Model Training History — v7 Ensemble', fontsize=13)
    plt.tight_layout()
    if save:
        plt.savefig('training_history_v7_proposed.png', dpi=90, bbox_inches='tight')
        print('Saved: training_history_v7_proposed.png')
    plt.show()


def plot_benchmark_history(history: dict, save: bool = True):
    """Loss and MAE / accuracy curves for all benchmark DL models."""
    DL = ['patchtst', 'autoformer', 'informer', 'timesnet']
    available = [(mn, history[mn]) for mn in DL if history.get(mn) is not None]
    if not available:
        print('No benchmark histories to plot.');  return
    fig, axes = plt.subplots(len(available), 2,
                             figsize=(16, 4.5 * len(available)),
                             facecolor='white', constrained_layout=True)
    if len(available) == 1:
        axes = axes.reshape(1, -1)
    fig.suptitle('Training History — Benchmark DL Models', fontsize=15)
    for row, (mn, ho) in enumerate(available):
        h   = ho[0].history if isinstance(ho, list) else ho.history
        ep  = range(1, len(h['loss']) + 1)
        clr = PALETTE.get(mn, '#333')
        ax0, ax1 = axes[row]
        ax0.plot(ep, h['loss'],     color=clr,   lw=1.5, label='Train')
        ax0.plot(ep, h['val_loss'], color='#888', lw=1.5, ls='--', label='Val')
        ax0.fill_between(ep, h['loss'], h['val_loss'], alpha=0.06, color=clr)
        ax0.set_title(f'{mn.upper()} — Loss', fontsize=11)
        ax0.legend(fontsize=9);  ax0.grid(alpha=0.3)
        mae_k = next((k for k in h if 'mae'      in k and not k.startswith('val')), None)
        acc_k = next((k for k in h if 'accuracy' in k and not k.startswith('val')), None)
        if mae_k:
            ax1.plot(ep, h[mae_k], color=clr, lw=1.5, label='Reg MAE')
        if acc_k:
            ax2 = ax1.twinx()
            ax2.plot(ep, h[acc_k],            '#4CAF50', lw=1.2, ls='-.', label='Dir Acc')
            if ('val_' + acc_k) in h:
                ax2.plot(ep, h['val_' + acc_k], '#FF9800', lw=1.2, ls=':', label='Val Acc')
            ax2.set_ylabel('Dir Accuracy', color='#4CAF50', fontsize=9)
            ax2.legend(loc='lower right', fontsize=8)
        ax1.set_title(f'{mn.upper()} — Reg MAE', fontsize=11)
        ax1.legend(fontsize=9);  ax1.grid(alpha=0.3)
    if save:
        plt.savefig('training_history_benchmarks.png', dpi=90,
                    bbox_inches='tight', facecolor='white')
        print('Saved: training_history_benchmarks.png')
    plt.show()


# ── Fig 1: Metric comparison ──────────────────────────────────────────────────

def fig1_metrics(all_metrics: dict, save: bool = True):
    fig, axes = plt.subplots(1, 3, figsize=(20, 6), facecolor='white')
    fig.suptitle('Model Comparison — MAPE · RMSE · Direction Accuracy',
                 fontsize=14, fontweight='bold')
    for ax, (mkey, mlabel, better) in zip(axes, [
            ('mape',        'MAPE (%)',          'lower'),
            ('rmse',        'RMSE (log-return)', 'lower'),
            ('dir_acc_cls', 'Direction Acc (%)', 'higher')]):
        for mn, md in all_metrics.items():
            vals = [md[h].get(mkey, md[h].get('dir_acc_reg', 50)) for h in HORIZONS]
            ax.plot(HORIZONS, vals, 'o-', color=PALETTE.get(mn, '#888'),
                    lw=2.5, ms=7, label=mn.capitalize(), alpha=0.9)
        ax.set_title(f'{mlabel}  ({"↓" if better=="lower" else "↑"} better)', fontsize=11)
        ax.set_xlabel('Horizon (days)');  ax.set_ylabel(mlabel, fontsize=9)
        ax.set_xticks(HORIZONS);  ax.legend(fontsize=9);  ax.grid(alpha=0.3)
    plt.tight_layout()
    if save:
        plt.savefig('fig1_metrics.png', dpi=120, bbox_inches='tight', facecolor='white')
        print('Saved: fig1_metrics.png')
    plt.show()


# ── Fig 2: Actual vs Predicted ────────────────────────────────────────────────

def fig2_price_pred(ticker, ticker_data, trained, stat_res, save: bool = True):
    ts = ticker_data[ticker]['test']
    if ts is None:
        print(f'[SKIP] {ticker} test split is None');  return
    Xp_, Xm_, Xv_, Xt_, Xs_, Yr_, Yc_, Open_, Dt_ = ts
    X_fl_ = np.concatenate([Xp_, Xm_, Xv_], axis=-1)
    from .evaluation import infer
    tk_preds = {}
    tk_preds['proposed'] = infer(trained['proposed'], True, Xp_, Xm_, Xv_, Xt_, Xs_)
    for mn in ['patchtst', 'autoformer', 'informer', 'timesnet']:
        if mn in trained:
            tk_preds[mn] = infer(trained[mn], X=X_fl_)
    act_p = Open_ * np.exp(Yr_[:, 0])
    ALL_K = list(tk_preds.keys()) + ['statistical']
    fig, axes = plt.subplots(2, 3, figsize=(22, 11), facecolor='white')
    fig.suptitle(f'Actual vs Predicted — {ticker}  (H=1 Day)', fontsize=14, fontweight='bold')
    axes = axes.flatten()
    for ax, mn in zip(axes, ALL_K):
        ax.plot(range(len(act_p)), act_p, color=PALETTE['actual'], lw=1.5,
                label='Actual', alpha=0.9)
        if mn == 'statistical' and ticker in stat_res and 1 in stat_res[ticker]:
            df_s = stat_res[ticker][1]
            pp   = df_s['close'].values * np.exp(df_s['predicted_lr'].values)
            n_   = min(len(pp), len(act_p))
            ax.plot(range(n_), pp[:n_], color=PALETTE['statistical'],
                    lw=1.5, ls='--', label='Statistical')
        elif mn in tk_preds:
            yr_m, _ = tk_preds[mn]
            pp = Open_ * np.exp(yr_m[:, 0])
            ax.plot(range(len(pp)), pp, color=PALETTE[mn], lw=1.5, ls='--',
                    label=mn.capitalize())
            ax.fill_between(range(len(pp)), act_p, pp, alpha=0.10, color=PALETTE[mn])
        ax.set_title(mn.upper(), fontsize=11)
        ax.set_ylabel('Price (USD)', fontsize=9);  ax.legend(fontsize=9);  ax.grid(alpha=0.25)
    plt.tight_layout()
    if save:
        plt.savefig('fig2_price_pred.png', dpi=120, bbox_inches='tight', facecolor='white')
        print('Saved: fig2_price_pred.png')
    plt.show()


# ── Fig 3: Backtesting ────────────────────────────────────────────────────────

def fig3_backtest(bt: dict, save: bool = True):
    fig = plt.figure(figsize=(22, 12), facecolor='white')
    gs  = gridspec.GridSpec(2, 2, hspace=0.4, wspace=0.3)
    ax_cum = fig.add_subplot(gs[0, :])
    ax_dd  = fig.add_subplot(gs[1, 0])
    ax_bar = fig.add_subplot(gs[1, 1])
    fig.suptitle('Backtesting — H=1 Day Long/Short Strategy', fontsize=14, fontweight='bold')
    for mn, b in bt.items():
        ax_cum.plot(b['cum_strat'] * 100, color=PALETTE.get(mn, '#888'),
                    lw=2.2, label=mn.capitalize(), alpha=0.9)
    ref = list(bt.values())[0]
    ax_cum.plot(ref['cum_bah'] * 100, color='#212121', lw=1.2, ls=':', label='Buy & Hold')
    ax_cum.axhline(0, color='#888', lw=0.7, ls='--')
    ax_cum.set_title('Cumulative Returns (%)');  ax_cum.set_ylabel('Cumulative Return (%)')
    ax_cum.legend(ncol=4, fontsize=9);  ax_cum.grid(alpha=0.25)
    for mn, b in bt.items():
        ax_dd.fill_between(range(len(b['drawdown'])), b['drawdown'] * 100,
                           color=PALETTE.get(mn, '#888'), alpha=0.35)
        ax_dd.plot(b['drawdown'] * 100, color=PALETTE.get(mn, '#888'), lw=1.2,
                   label=mn.capitalize())
    ax_dd.set_title('Drawdown (%)');  ax_dd.set_ylabel('Drawdown (%)')
    ax_dd.legend(fontsize=8);  ax_dd.grid(alpha=0.25)
    mns     = list(bt.keys())
    sharpes = [bt[m]['sharpe'] for m in mns]
    ann_r   = [bt[m]['ann_ret'] * 100 for m in mns]
    colors  = [PALETTE.get(m, '#888') for m in mns]
    x = np.arange(len(mns));  w = 0.38
    b1 = ax_bar.bar(x - w/2, sharpes, w, color=colors, alpha=0.85,
                    label='Sharpe', edgecolor='white')
    ax_b2 = ax_bar.twinx()
    ax_b2.bar(x + w/2, ann_r, w, color=colors, alpha=0.45,
              label='Ann.Ret%', edgecolor='white', hatch='//')
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([m.capitalize() for m in mns], rotation=20, fontsize=8)
    ax_bar.axhline(0, color='black', lw=0.8);  ax_bar.set_ylabel('Sharpe Ratio')
    ax_b2.set_ylabel('Annualised Return (%)');  ax_bar.set_title('Risk-Adjusted Performance')
    ax_bar.legend(loc='upper left', fontsize=9);  ax_b2.legend(loc='upper right', fontsize=9)
    for bar, v in zip(b1, sharpes):
        ax_bar.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f'{v:.2f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    if save:
        plt.savefig('fig3_backtest.png', dpi=120, bbox_inches='tight', facecolor='white')
        print('Saved: fig3_backtest.png')
    plt.show()


# ── Fig 4: Rolling accuracy + regime heatmap ──────────────────────────────────

def fig4_rolling_regime(rolling_acc: dict, regime_acc: dict, save: bool = True):
    fig, axes = plt.subplots(1, 2, figsize=(22, 7), facecolor='white')
    fig.suptitle('Model Stability & Regime Performance', fontsize=14, fontweight='bold')
    ax_roll, ax_reg = axes
    for mn, roll in rolling_acc.items():
        ax_roll.plot(roll, color=PALETTE[mn], lw=2, label=mn.capitalize(), alpha=0.85)
    ax_roll.axhline(50, color='#888', lw=1, ls='--', label='Random (50%)')
    ax_roll.set_title('Rolling Direction Accuracy (H=1, 100-step window)')
    ax_roll.set_ylabel('Direction Accuracy (%)');  ax_roll.legend(fontsize=9)
    ax_roll.set_ylim(30, 80);  ax_roll.grid(alpha=0.3)
    rnames = sorted({rn for mv in regime_acc.values() for rn in mv})
    mns_r  = list(regime_acc.keys())
    data_m = np.array([[regime_acc[mn].get(rn, {}).get('dir_acc', 50)
                        for rn in rnames] for mn in mns_r])
    im = ax_reg.imshow(data_m, cmap='RdYlGn', aspect='auto', vmin=40, vmax=70)
    ax_reg.set_xticks(range(len(rnames)))
    ax_reg.set_xticklabels(rnames, rotation=25, fontsize=9)
    ax_reg.set_yticks(range(len(mns_r)))
    ax_reg.set_yticklabels([m.capitalize() for m in mns_r])
    ax_reg.set_title('Direction Accuracy (%) by Market Regime (H=1)')
    plt.colorbar(im, ax=ax_reg, fraction=0.046, pad=0.04)
    for i in range(len(mns_r)):
        for j in range(len(rnames)):
            ax_reg.text(j, i, f'{data_m[i,j]:.1f}%',
                        ha='center', va='center', fontsize=8)
    plt.tight_layout()
    if save:
        plt.savefig('fig4_rolling_regime.png', dpi=120, bbox_inches='tight', facecolor='white')
        print('Saved: fig4_rolling_regime.png')
    plt.show()


# ── Fig 5: Volatility robustness ──────────────────────────────────────────────

def fig5_volatility(vol_analysis: dict, save: bool = True):
    fig, axes = plt.subplots(1, 2, figsize=(18, 6), facecolor='white')
    fig.suptitle('Robustness to Market Volatility', fontsize=14, fontweight='bold')
    mns_v  = list(vol_analysis.keys())
    x      = np.arange(len(mns_v));  w = 0.35
    colors = [PALETTE.get(m, '#888') for m in mns_v]
    for ax, hkey, lkey, title in [
            (axes[0], 'high_dir_acc', 'low_dir_acc', 'Direction Accuracy (%)'),
            (axes[1], 'high_mape',    'low_mape',    'MAPE (%)')]:
        hi = [vol_analysis[m].get(hkey, 50) for m in mns_v]
        lo = [vol_analysis[m].get(lkey, 50) for m in mns_v]
        b1 = ax.bar(x - w/2, hi, w, color=colors, alpha=0.85,
                    label='High Vol', edgecolor='w', hatch='//')
        ax.bar(x + w/2, lo, w, color=colors, alpha=0.50,
               label='Low Vol',  edgecolor='w')
        if 'acc' in hkey:
            ax.axhline(50, color='#888', lw=1, ls='--', label='Baseline')
        ax.set_xticks(x)
        ax.set_xticklabels([m.capitalize() for m in mns_v], rotation=20, fontsize=9)
        ax.set_title(f'{title}: High vs Low Volatility', fontsize=11)
        ax.set_ylabel(title);  ax.legend(fontsize=9);  ax.grid(alpha=0.3, axis='y')
        if 'acc' in hkey:
            ax.set_ylim(30, 80)
        for bar, v in zip(b1, hi + lo):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f'{v:.1f}', ha='center', va='bottom', fontsize=7)
    plt.tight_layout()
    if save:
        plt.savefig('fig5_volatility.png', dpi=120, bbox_inches='tight', facecolor='white')
        print('Saved: fig5_volatility.png')
    plt.show()


# ── Fig 6: Grand summary dashboard ───────────────────────────────────────────

def fig6_grand_summary(all_metrics: dict, bt: dict, regime_acc: dict,
                        save: bool = True):
    fig = plt.figure(figsize=(24, 18), facecolor='white')
    fig.suptitle('Research-Grade Stock Forecasting — Grand Summary Dashboard',
                 fontsize=17, fontweight='bold', y=1.005)
    gs = gridspec.GridSpec(3, 4, hspace=0.55, wspace=0.38)

    def _hbar(ax, vals_list, title, xlabel=''):
        names  = [v[0].capitalize() for v in vals_list]
        values = [v[1] for v in vals_list]
        ax.barh(names, values, color=[PALETTE.get(v[0], '#888') for v in vals_list],
                alpha=0.85, edgecolor='w')
        ax.set_title(title, fontsize=10);  ax.grid(alpha=0.25, axis='x')

    # Row 0 quick stats
    _hbar(fig.add_subplot(gs[0, 0]),
          sorted([(mn, all_metrics[mn][1]['mape']) for mn in all_metrics], key=lambda x: x[1]),
          'MAPE @ H=1 (↓ better)')
    _hbar(fig.add_subplot(gs[0, 1]),
          sorted([(mn, all_metrics[mn][1].get('dir_acc_cls', all_metrics[mn][1]['dir_acc_reg']))
                  for mn in all_metrics], key=lambda x: x[1], reverse=True),
          'Direction Acc @ H=1 (↑)')
    ax = fig.add_subplot(gs[0, 2])
    mns_bt = list(bt.keys())
    ax.bar(range(len(mns_bt)), [bt[m]['sharpe'] for m in mns_bt],
           color=[PALETTE.get(m, '#888') for m in mns_bt], alpha=0.85, edgecolor='w')
    ax.set_xticks(range(len(mns_bt)))
    ax.set_xticklabels([m.capitalize() for m in mns_bt], rotation=20, fontsize=8)
    ax.axhline(0, color='black', lw=0.8);  ax.set_title('Sharpe Ratio', fontsize=10)
    ax = fig.add_subplot(gs[0, 3])
    mns_ic = list(all_metrics.keys())
    ax.bar(range(len(mns_ic)), [all_metrics[m][1]['ic'] for m in mns_ic],
           color=[PALETTE.get(m, '#888') for m in mns_ic], alpha=0.85, edgecolor='w')
    ax.set_xticks(range(len(mns_ic)))
    ax.set_xticklabels([m.capitalize() for m in mns_ic], rotation=20, fontsize=8)
    ax.axhline(0, color='black', lw=0.8);  ax.set_title('IC @ H=1 (↑)', fontsize=10)

    # Row 1: cumulative returns + MAPE by horizon
    ax_c = fig.add_subplot(gs[1, :2])
    for mn, b in bt.items():
        ax_c.plot(b['cum_strat'] * 100, color=PALETTE.get(mn, '#888'),
                  lw=2, label=mn.capitalize())
    ax_c.plot(list(bt.values())[0]['cum_bah'] * 100, 'k:', lw=1.2, label='B&H')
    ax_c.axhline(0, color='#888', lw=0.7, ls='--')
    ax_c.set_title('Cumulative Returns (%)');  ax_c.legend(ncol=4, fontsize=8)
    ax_h = fig.add_subplot(gs[1, 2:])
    for mn, md in all_metrics.items():
        ax_h.plot(HORIZONS, [md[h]['mape'] for h in HORIZONS], 'o-',
                  color=PALETTE.get(mn, '#888'), lw=2, ms=6, label=mn.capitalize())
    ax_h.set_title('MAPE by Horizon');  ax_h.set_xlabel('Days')
    ax_h.set_xticks(HORIZONS);  ax_h.legend(fontsize=8);  ax_h.grid(alpha=0.25)

    # Row 2: IC by horizon + regime heatmap
    ax_ic = fig.add_subplot(gs[2, :2])
    for mn, md in all_metrics.items():
        ax_ic.plot(HORIZONS, [md[h]['ic'] for h in HORIZONS], 's-',
                   color=PALETTE.get(mn, '#888'), lw=2, ms=6, label=mn.capitalize())
    ax_ic.axhline(0, color='#888', lw=0.8, ls='--')
    ax_ic.set_title('Information Coefficient by Horizon');  ax_ic.set_xlabel('Days')
    ax_ic.set_xticks(HORIZONS);  ax_ic.legend(fontsize=8)
    ax_r  = fig.add_subplot(gs[2, 2:])
    rnames = sorted({rn for mv in regime_acc.values() for rn in mv})
    mns_r  = list(regime_acc.keys())
    if rnames and mns_r:
        dm = np.array([[regime_acc[mn].get(rn, {}).get('dir_acc', 50)
                        for rn in rnames] for mn in mns_r])
        im = ax_r.imshow(dm, cmap='RdYlGn', aspect='auto', vmin=40, vmax=70)
        ax_r.set_xticks(range(len(rnames)))
        ax_r.set_xticklabels(rnames, rotation=25, fontsize=8)
        ax_r.set_yticks(range(len(mns_r)))
        ax_r.set_yticklabels([m.capitalize() for m in mns_r])
        ax_r.set_title('Dir. Accuracy by Regime')
        plt.colorbar(im, ax=ax_r, fraction=0.046, pad=0.04)
        for i in range(len(mns_r)):
            for j in range(len(rnames)):
                ax_r.text(j, i, f'{dm[i,j]:.1f}%',
                          ha='center', va='center', fontsize=8)

    leg_patches = [mpatches.Patch(facecolor=PALETTE[m], label=m.capitalize())
                   for m in MODEL_NAMES if m in PALETTE]
    fig.legend(handles=leg_patches, loc='lower center', ncol=len(leg_patches),
               bbox_to_anchor=(0.5, -0.01), fontsize=10, framealpha=0.9)
    if save:
        plt.savefig('fig6_grand_summary.png', dpi=130, bbox_inches='tight', facecolor='white')
        print('Saved: fig6_grand_summary.png')
    plt.show()


# ── Per-ticker dashboard ──────────────────────────────────────────────────────

def plot_ticker_dashboard(ticker: str, models: list, ticker_data: dict,
                           horizon: int = 1, save: bool = True):
    """Six-panel per-ticker dashboard for the proposed model."""
    if ticker not in ticker_data:
        print(f'[SKIP] {ticker} not found.');  return
    df_train = predict_split_multi(models, ticker_data[ticker]['train'])[horizon]
    df_test  = predict_split_multi(models, ticker_data[ticker]['test'] )[horizon]
    m        = horizon_metrics_v7(df_test)

    fig = plt.figure(figsize=(22, 18), facecolor='white')
    fig.suptitle(
        f'{ticker}  CNN-BiLSTM-v7 Ensemble  H={horizon}d  '
        f'MAPE={m["mape"]:.2f}%  DirAcc(cls)={m["dir_acc_cls"]:.1f}%',
        fontsize=13, y=1.005)
    gs     = gridspec.GridSpec(3, 3, figure=fig, hspace=0.46, wspace=0.32)
    ax_tr  = fig.add_subplot(gs[0, :])
    ax_te  = fig.add_subplot(gs[1, :])
    ax_err = fig.add_subplot(gs[2, 0])
    ax_sct = fig.add_subplot(gs[2, 1])
    ax_his = fig.add_subplot(gs[2, 2])

    def _style(ax):
        ax.set_facecolor('white')
        for sp in ax.spines.values():
            sp.set_edgecolor('#cccccc')
        ax.grid(True, color='#e5e5e5', lw=0.7, ls='--')

    def _price_panel(ax, df, title, clr):
        ax.plot(df['date'], df['actual_price'],    color='#1f77b4', lw=1.4, label='Actual')
        ax.plot(df['date'], df['predicted_price'], color=clr, lw=1.2, ls='--',
                alpha=0.88, label=f'Predicted H={horizon}d')
        ax.fill_between(df['date'], df['actual_price'], df['predicted_price'],
                        alpha=0.10, color=clr)
        ax.set_title(f'{title} — Actual vs Predicted', fontsize=11)
        ax.set_ylabel('Price (USD)', fontsize=9);  ax.legend(fontsize=8)

    _style(ax_tr);  _price_panel(ax_tr, df_train, 'Train', '#d62728')
    _style(ax_te);  _price_panel(ax_te, df_test,  'Test',  '#ff7f0e')

    _style(ax_err)
    ax_err.fill_between(df_test['date'], df_test['abs_error'],
                        color='#ff7f0e', alpha=0.35)
    ax_err.plot(df_test['date'], df_test['abs_error'], color='#ff7f0e', lw=0.9)
    ax_err.axhline(m['mae'], color='#d62728', lw=1.4, ls='--',
                   label=f'Mean={m["mae"]:.2f}')
    roll = pd.Series(df_test['abs_error'].values).rolling(10, min_periods=1).mean()
    ax_err.plot(df_test['date'], roll.values, color='#2ca02c', lw=1.2, label='10d MA')
    ax_err.set_title('Absolute Error', fontsize=10);  ax_err.legend(fontsize=7)

    _style(ax_sct)
    ax_sct.scatter(df_test['log_ret_true'], df_test['log_ret_pred'],
                   alpha=0.3, s=12, color='#1f77b4', edgecolors='none')
    lim = max(abs(df_test['log_ret_true'].min()), abs(df_test['log_ret_true'].max())) * 1.05
    lim = max(lim, 0.01)
    ax_sct.plot([-lim, lim], [-lim, lim], color='#aaa', lw=1, ls='--', label='Perfect')
    slope, intercept = np.polyfit(df_test['log_ret_true'], df_test['log_ret_pred'], 1)
    xs = np.linspace(-lim, lim, 100)
    ax_sct.plot(xs, slope * xs + intercept, color='#d62728', lw=1.4,
                label=f'r={m["lr_corr"]:.3f}')
    ax_sct.set(xlim=(-lim, lim), ylim=(-lim, lim))
    ax_sct.set_title('Log-Return Scatter', fontsize=10);  ax_sct.legend(fontsize=7)

    _style(ax_his)
    ax_his.hist(df_test['residual'], bins=45,
                color='#1f77b4', edgecolor='white', alpha=0.75)
    ax_his.axvline(0, color='black', lw=1.2, ls='--')
    ax_his.axvline(m['bias'], color='#d62728', lw=1.4,
                   label=f'Bias={m["bias"]:+.3f}')
    ax_his.set_title('Residual Distribution', fontsize=10);  ax_his.legend(fontsize=7)
    metrics_txt = (
        f'MAE         : {m["mae"]:.3f} USD\n'
        f'RMSE        : {m["rmse"]:.3f} USD\n'
        f'MAPE        : {m["mape"]:.2f}%\n'
        f'Bias        : {m["bias"]:+.4f} USD\n'
        f'LR-r        : {m["lr_corr"]:.4f}\n'
        f'DirAcc(cls) : {m["dir_acc_cls"]:.1f}%\n'
        f'DirAcc(reg) : {m["dir_acc_reg"]:.1f}%'
    )
    ax_his.text(0.97, 0.97, metrics_txt, transform=ax_his.transAxes,
                fontsize=7.5, va='top', ha='right', fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='#f5f5f5',
                          edgecolor='#ccc', alpha=0.9))
    plt.tight_layout()
    if save:
        fname = f'{ticker}_H{horizon}_dashboard_v7.png'
        plt.savefig(fname, dpi=130, bbox_inches='tight', facecolor='white')
        print(f'Saved: {fname}')
    plt.show()
