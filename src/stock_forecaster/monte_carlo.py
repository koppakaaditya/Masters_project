"""
monte_carlo.py
==============
Monte Carlo confidence engine for the CNN-BiLSTM v7 prediction system.

Surrounds the model's point prediction with a stochastic fan chart built
from three simulators, each capturing a different aspect of price dynamics:

  GBM            -- baseline lognormal diffusion (Samuelson, 1965)
  Jump-Diffusion -- Merton (1976): fat tails and crash risk
  GARCH-MC       -- Bollerslev (1986): volatility clustering

The model's prediction path is overlaid on all simulated paths so you can
see exactly where it sits in the distribution — this percentile rank is
the confidence signal.

Industry usage context
----------------------
  Bank of England fan charts (1998), Goldman Sachs scenario overlays,
  Bloomberg GBM fans, Two Sigma hybrid-UQ dashboards.

Functions
---------
simulate_gbm            -- Geometric Brownian Motion paths
simulate_jump_diffusion -- Merton Jump-Diffusion paths
simulate_garch_mc       -- GARCH(1,1) Monte Carlo paths
compute_fan_quantiles   -- quantile bands across all paths
mc_confidence_score     -- confidence score (0-100) and direction agreement
build_confidence_chart  -- one-call master wrapper: calibrate + simulate + plot
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches

from .config import HORIZONS, PALETTE


# ── Simulators ────────────────────────────────────────────────────────────────

def simulate_gbm(S0: float, mu: float, sigma: float, T: int,
                 N_paths: int = 400, dt: float = 1 / 252, seed: int = 42) -> np.ndarray:
    """
    Geometric Brownian Motion paths (Black-Scholes / Samuelson 1965).

    dS = μ·S·dt + σ·S·dW

    Returns
    -------
    paths : (N_paths, T+1) price matrix, paths[:, 0] == S0
    """
    rng   = np.random.default_rng(seed)
    paths = np.zeros((N_paths, T + 1));  paths[:, 0] = S0
    drift = (mu - 0.5 * sigma ** 2) * dt
    vol   = sigma * np.sqrt(dt)
    for t in range(1, T + 1):
        Z          = rng.standard_normal(N_paths)
        paths[:, t] = paths[:, t - 1] * np.exp(drift + vol * Z)
    return paths


def simulate_jump_diffusion(S0: float, mu: float, sigma: float, T: int,
                             lam: float = 5.0, mu_j: float = -0.015,
                             sigma_j: float = 0.04,
                             N_paths: int = 400, dt: float = 1 / 252,
                             seed: int = 43) -> np.ndarray:
    """
    Merton (1976) Jump-Diffusion: GBM + Poisson-driven log-normal jumps.

    Captures fat tails and crash risk absent from plain GBM.

    Parameters
    ----------
    lam     : average jump frequency (jumps per year)
    mu_j    : mean log-jump size
    sigma_j : volatility of log-jump size
    """
    rng   = np.random.default_rng(seed)
    kappa = np.exp(mu_j + 0.5 * sigma_j ** 2) - 1.0
    drift = (mu - lam * kappa - 0.5 * sigma ** 2) * dt
    vol   = sigma * np.sqrt(dt)
    paths = np.zeros((N_paths, T + 1));  paths[:, 0] = S0
    for t in range(1, T + 1):
        Z       = rng.standard_normal(N_paths)
        n_jumps = rng.poisson(lam * dt, N_paths)
        log_jump = np.array([
            rng.normal(mu_j, sigma_j, int(n)).sum() if n > 0 else 0.0
            for n in n_jumps
        ])
        paths[:, t] = paths[:, t - 1] * np.exp(drift + vol * Z) * np.exp(log_jump)
    return paths


def simulate_garch_mc(S0: float, mu: float, omega: float, alpha: float,
                       beta: float, T: int, sigma0: float = 0.25,
                       N_paths: int = 400, dt: float = 1 / 252,
                       seed: int = 44) -> np.ndarray:
    """
    GARCH(1,1) Monte Carlo (Bollerslev 1986).

    h_t = ω + α·r²_{t-1} + β·h_{t-1}

    Models time-varying volatility with volatility clustering.
    """
    rng    = np.random.default_rng(seed)
    mu_d   = mu / 252
    omega_d = omega / 252
    h0     = (sigma0 ** 2) / 252
    paths  = np.zeros((N_paths, T + 1));  paths[:, 0] = S0
    h      = np.full(N_paths, h0)
    for t in range(1, T + 1):
        Z          = rng.standard_normal(N_paths)
        r_t        = mu_d + np.sqrt(np.maximum(h, 1e-12)) * Z
        paths[:, t] = paths[:, t - 1] * np.exp(r_t)
        h          = omega_d + alpha * r_t ** 2 + beta * h
    return paths


# ── Parameter calibration ──────────────────────────────────────────────────────

def _fit_garch_params(log_returns: np.ndarray):
    """Fit GARCH(1,1) from a log-return series. Falls back to sensible defaults."""
    try:
        from arch import arch_model
        am  = arch_model(log_returns * 100, vol='Garch', p=1, q=1, dist='normal')
        res = am.fit(disp='off')
        p   = res.params
        omega = float(p.get('omega',  0.05)) / 10000
        alpha = float(np.clip(p.get('alpha[1]', 0.08), 0.01, 0.25))
        beta  = float(np.clip(p.get('beta[1]',  0.88), 0.50, 0.97))
        return max(omega, 1e-7), alpha, beta
    except Exception:
        sig2  = log_returns.var()
        alpha, beta = 0.08, 0.88
        return sig2 * (1 - alpha - beta), alpha, beta


def _calibrate_jumps(log_returns: np.ndarray, sigma_daily: float):
    """Identify jumps as |r| > 2σ and calibrate Merton parameters."""
    mask = np.abs(log_returns) > 2 * sigma_daily
    lam  = max(mask.mean() * 252, 1.0)
    if mask.sum() > 2:
        mu_j    = log_returns[mask].mean()
        sigma_j = log_returns[mask].std() + 1e-6
    else:
        mu_j, sigma_j = -0.02, 0.05
    return lam, mu_j, sigma_j


def regime_adjusted_sigma(sigma_hist: float, vix: float, regime_vix: int = 1) -> float:
    """Blend historical vol with VIX-implied vol, scaled by VIX regime bucket."""
    scale = {0: 0.80, 1: 1.00, 2: 1.40, 3: 1.80}.get(int(regime_vix), 1.0)
    return 0.5 * sigma_hist * scale + 0.5 * (vix / 100.0)


# ── Quantile bands + confidence score ────────────────────────────────────────

QUANTILE_LEVELS = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]


def compute_fan_quantiles(all_paths: np.ndarray,
                           levels: list = QUANTILE_LEVELS) -> dict:
    """Compute quantile bands across all simulated paths."""
    return {q: np.quantile(all_paths, q, axis=0) for q in levels}


def mc_confidence_score(model_prices: np.ndarray, all_paths: np.ndarray,
                         horizon: int) -> dict:
    """
    Confidence score 0–100: 100 means the model sits exactly at the
    stochastic median. Also returns directional agreement.
    """
    T           = horizon
    finals      = all_paths[:, T]
    model_final = float(model_prices[T]) if len(model_prices) > T else float(model_prices[-1])
    S0          = float(all_paths[0, 0])

    pct_rank   = (finals < model_final).mean() * 100
    confidence = max(0.0, 100 - abs(pct_rank - 50) * 2)

    model_dir  = 1 if model_final > S0 else -1
    dir_agree  = (np.sign(finals - S0) == model_dir).mean() * 100

    return dict(
        confidence    = round(confidence, 1),
        pct_rank      = round(pct_rank, 1),
        dir_agreement = round(dir_agree, 1),
        model_final   = round(model_final, 4),
        median_path   = round(float(np.median(finals)), 4),
        p5            = round(float(np.percentile(finals,  5)), 4),
        p95           = round(float(np.percentile(finals, 95)), 4),
        p25           = round(float(np.percentile(finals, 25)), 4),
        p75           = round(float(np.percentile(finals, 75)), 4),
    )


# ── Fan chart plotter ─────────────────────────────────────────────────────────

def plot_mc_fan_chart(all_paths, fan_q, model_prices, score,
                       actual_prices=None, ticker='STOCK',
                       horizon=21, meta=None, n_sample=60,
                       save_path=None, figsize=(20, 11)):
    """
    Dark-themed fan chart overlaying GBM / Jump-Diffusion / GARCH-MC paths
    with the CNN-BiLSTM v7 prediction as the gold reference line.

    Parameters
    ----------
    all_paths     : (3*N_paths, T+1) stacked path matrix
    fan_q         : {quantile: array} from compute_fan_quantiles()
    model_prices  : (T+1,) model price path
    score         : dict from mc_confidence_score()
    actual_prices : (T+1,) real prices to overlay (optional)
    ticker        : ticker symbol for titles
    horizon       : forecast horizon in trading days
    meta          : calibration metadata dict (optional)
    save_path     : file path to save figure (optional)
    """
    N, T1   = all_paths.shape
    T       = T1 - 1
    N_each  = N // 3
    x       = np.arange(T1)
    GBM_P   = all_paths[:N_each]
    JD_P    = all_paths[N_each: 2 * N_each]
    GA_P    = all_paths[2 * N_each:]

    fig = plt.figure(figsize=figsize, facecolor='#0D1117')
    gs  = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[2.5, 1],
                             hspace=0.40, wspace=0.30)
    ax_main = fig.add_subplot(gs[0, :])
    ax_dist = fig.add_subplot(gs[1, :2])
    ax_info = fig.add_subplot(gs[1, 2])

    _BG = '#161B22';  _GRID = '#21262D';  _TICK = '#8B949E'
    for ax in [ax_main, ax_dist, ax_info]:
        ax.set_facecolor(_BG)
        for sp in ax.spines.values():
            sp.set_edgecolor('#30363D')
        ax.tick_params(colors=_TICK, labelsize=8)
        ax.grid(True, color=_GRID, lw=0.6, ls='--', alpha=0.75)

    # Individual sample paths
    rng_s = np.random.default_rng(0)
    for sub, clr in [(GBM_P, '#42A5F5'), (JD_P, '#FF7043'), (GA_P, '#66BB6A')]:
        idx = rng_s.choice(len(sub), min(n_sample // 3, len(sub)), replace=False)
        for i in idx:
            ax_main.plot(x, sub[i], color=clr, alpha=0.04, lw=0.7)

    # Confidence bands
    ax_main.fill_between(x, fan_q[0.05], fan_q[0.95], alpha=0.11, color='#42A5F5')
    ax_main.fill_between(x, fan_q[0.10], fan_q[0.90], alpha=0.17, color='#42A5F5')
    ax_main.fill_between(x, fan_q[0.25], fan_q[0.75], alpha=0.28, color='#42A5F5')

    ax_main.plot(x, fan_q[0.50], color='#B0BEC5', lw=1.2, ls='--', alpha=0.65,
                 label='Stochastic Median', zorder=4)
    for bnd in [fan_q[0.05], fan_q[0.95]]:
        ax_main.plot(x, bnd, color='#42A5F5', lw=0.7, ls='--', alpha=0.45, zorder=3)

    if actual_prices is not None:
        ax_main.plot(x[:len(actual_prices)], actual_prices,
                     color='#ECEFF1', lw=1.6, alpha=0.88, zorder=7,
                     label='Actual Price', marker='o', markersize=2)

    mp = np.array(model_prices)
    for lw_g, al_g in [(10, 0.05), (6, 0.10), (3, 0.18)]:
        ax_main.plot(x[:len(mp)], mp, color='#FFD700', lw=lw_g, alpha=al_g, zorder=5)
    ax_main.plot(x[:len(mp)], mp, color='#FFD700', lw=2.4, zorder=6,
                 label='CNN-BiLSTM v7 Prediction', solid_capstyle='round')

    conf = score['confidence']
    zcol = '#00C853' if conf >= 70 else '#FFD600' if conf >= 45 else '#FF3D00'
    ax_main.annotate(
        f"Model → ${score['model_final']:.2f}",
        xy=(T, float(mp[-1])),
        xytext=(max(T - T * 0.15, 1), float(mp[-1])),
        color=zcol, fontsize=8.5, fontweight='bold',
        arrowprops=dict(arrowstyle='->', color=zcol, lw=1.2),
    )
    ax_main.set_title(
        f'{ticker}  |  Monte Carlo Fan Chart  |  Horizon: {T} trading days',
        color='#E6EDF3', fontsize=12, fontweight='bold', pad=10)
    ax_main.set_xlabel('Trading Days Ahead', color=_TICK)
    ax_main.set_ylabel('Price (USD)', color=_TICK)
    handles, _ = ax_main.get_legend_handles_labels()
    sim_patches = [
        mpatches.Patch(color='#42A5F5', alpha=0.55, label='GBM paths'),
        mpatches.Patch(color='#FF7043', alpha=0.55, label='Jump-Diffusion'),
        mpatches.Patch(color='#66BB6A', alpha=0.55, label='GARCH-MC'),
        mpatches.Patch(color='#42A5F5', alpha=0.28, label='90%/80%/50% CI'),
    ]
    ax_main.legend(handles=handles + sim_patches,
                   fontsize=7.5, loc='upper left', ncol=2,
                   facecolor=_BG, edgecolor='#30363D', labelcolor='#C9D1D9')

    finals = all_paths[:, T]
    for sub, clr, lbl in [(all_paths, '#42A5F5', 'All'),
                           (GBM_P,    '#42A5F5', 'GBM'),
                           (JD_P,     '#FF7043', 'Jump-Diffusion'),
                           (GA_P,     '#66BB6A', 'GARCH-MC')]:
        ax_dist.hist(sub[:, T], bins=60 if sub is not all_paths else 80,
                     density=True, color=clr, alpha=0.22, edgecolor='none', label=lbl)

    mf = score['model_final']
    for lw_g, al_g in [(8, 0.15), (4, 0.30)]:
        ax_dist.axvline(mf, color='#FFD700', lw=lw_g, alpha=al_g)
    ax_dist.axvline(mf, color='#FFD700', lw=1.8, zorder=5, label=f'Model: ${mf:.2f}')
    ax_dist.axvline(score['median_path'], color='#B0BEC5', lw=1.2, ls='--',
                    alpha=0.70, label=f"Median: ${score['median_path']:.2f}")
    ax_dist.axvspan(score['p5'], score['p95'], alpha=0.07, color='#42A5F5')
    ax_dist.set_title(f'Price Distribution at Day {T}', color='#E6EDF3', fontsize=9)
    ax_dist.set_xlabel('Price (USD)', color=_TICK);  ax_dist.set_ylabel('Density', color=_TICK)
    ax_dist.legend(fontsize=7, facecolor=_BG, edgecolor='#30363D',
                   labelcolor='#C9D1D9', ncol=2)

    ax_info.axis('off')
    zlbl = 'HIGH' if conf >= 70 else 'MODERATE' if conf >= 45 else 'LOW'
    ax_info.text(0.50, 0.96, 'CONFIDENCE SCORE', transform=ax_info.transAxes,
                 ha='center', va='top', fontsize=8, color=_TICK, fontweight='bold')
    ax_info.text(0.50, 0.82, f'{conf:.1f}%', transform=ax_info.transAxes,
                 ha='center', va='center', fontsize=32, fontweight='bold',
                 color=zcol, fontfamily='monospace')
    ax_info.text(0.50, 0.70, f'[{zlbl}]', transform=ax_info.transAxes,
                 ha='center', va='center', fontsize=10, color=zcol, fontweight='bold')
    rows_info = [
        ('Model Price',    f"${score['model_final']:.2f}"),
        ('Median Path',    f"${score['median_path']:.2f}"),
        ('Pct. Rank',      f"{score['pct_rank']:.1f}th"),
        ('Dir. Agreement', f"{score['dir_agreement']:.1f}%"),
        ('5th  pct.',      f"${score['p5']:.2f}"),
        ('95th pct.',      f"${score['p95']:.2f}"),
    ]
    if meta:
        rows_info += [
            ('σ adj (ann.)',  f"{meta.get('sigma_adj', 0)*100:.1f}%"),
            ('λ jumps/yr',   f"{meta.get('lam_jumps', 0):.1f}"),
            ('Paths total',  f"{meta.get('total_paths', 0):,}"),
        ]
    y = 0.60
    for lbl, val in rows_info:
        ax_info.text(0.06, y, lbl, transform=ax_info.transAxes,
                     fontsize=7.5, color=_TICK)
        ax_info.text(0.94, y, val, transform=ax_info.transAxes,
                     fontsize=7.5, color='#E6EDF3', ha='right', fontweight='bold')
        y -= 0.055

    fig.text(0.01, 0.005,
             'GBM (Samuelson 1965) | Jump-Diffusion (Merton 1976) | '
             'GARCH-MC (Bollerslev 1986) | Fan chart method: Bank of England (1998)',
             color='#484F58', fontsize=6.2)
    plt.suptitle(
        f'{ticker}  —  Hybrid Confidence Forecast '
        f'(CNN-BiLSTM v7 + Stochastic Path Ensemble)',
        color='#E6EDF3', fontsize=13, fontweight='bold', y=1.01)

    if save_path:
        plt.savefig(save_path, dpi=130, bbox_inches='tight', facecolor='#0D1117')
        print(f'[Saved] {save_path}')
    plt.show()
    return fig


# ── Master one-call wrapper ───────────────────────────────────────────────────

def build_confidence_chart(
    ticker:                     str,
    df_ticker_raw:              pd.DataFrame,
    model_predicted_log_returns: np.ndarray,
    horizon:                    int   = 21,
    N_paths:                    int   = 500,
    actual_prices = None,
    save_path = None,
    figsize:                    tuple = (20, 11),
):
    """
    One-call interface: calibrate from raw data, run 3 × N_paths stochastic
    paths, overlay the model prediction, and render the fan chart.

    Parameters
    ----------
    ticker                       : stock ticker symbol
    df_ticker_raw                : raw per-ticker DataFrame, sorted by Date.
                                   Required columns: Open, stock_ret_1d, VIX, regime_vix
    model_predicted_log_returns  : (n_horizons,) log-return predictions at each HORIZON
    horizon                      : max horizon in trading days
    N_paths                      : paths per simulator (total = 3 × N_paths)
    actual_prices                : observed prices to overlay (optional)
    save_path                    : file path to save figure (optional)

    Returns
    -------
    (fig, all_paths, score, meta)
    """
    df     = df_ticker_raw.sort_values('Date').reset_index(drop=True)
    recent = df.tail(252)

    log_rets    = recent['stock_ret_1d'].dropna().values
    S0          = float(df['Open'].iloc[-1])
    vix         = float(df['VIX'].iloc[-1])
    regime      = int(df['regime_vix'].iloc[-1])

    mu_hist    = log_rets.mean() * 252
    sigma_hist = log_rets.std() * np.sqrt(252)
    sigma_adj  = regime_adjusted_sigma(sigma_hist, vix, regime)
    sigma_daily = sigma_adj / np.sqrt(252)

    lam, mu_j, sigma_j = _calibrate_jumps(log_rets, sigma_daily)
    omega, alpha, beta  = _fit_garch_params(log_rets)

    gbm_p   = simulate_gbm(S0, mu_hist, sigma_adj, horizon, N_paths, seed=42)
    jd_p    = simulate_jump_diffusion(S0, mu_hist, sigma_adj, horizon,
                                       lam, mu_j, sigma_j, N_paths, seed=43)
    garch_p = simulate_garch_mc(S0, mu_hist, omega, alpha, beta,
                                 horizon, sigma_adj, N_paths, seed=44)
    all_paths = np.vstack([gbm_p, jd_p, garch_p])

    # Build model price path from anchor log-returns at HORIZONS steps
    log_ret_arr  = np.atleast_1d(model_predicted_log_returns)
    h_anchors    = [h for h in HORIZONS if h <= horizon]
    price_anchors = (
        [S0] +
        [S0 * np.exp(float(log_ret_arr[i]))
         for i, h in enumerate(HORIZONS)
         if h <= horizon and i < len(log_ret_arr)]
    )
    model_prices = np.interp(
        np.arange(horizon + 1),
        [0] + h_anchors,
        price_anchors,
    )

    fan_q = compute_fan_quantiles(all_paths)
    score = mc_confidence_score(model_prices, all_paths, horizon)

    meta = dict(
        sigma_hist=sigma_hist, sigma_adj=sigma_adj,
        lam_jumps=lam, mu_jump=mu_j, sigma_jump=sigma_j,
        garch=(omega, alpha, beta), vix=vix, regime=regime,
        total_paths=len(all_paths),
    )

    zcol = '[HIGH]' if score['confidence'] >= 70 else \
           '[MED]'  if score['confidence'] >= 45 else '[LOW]'
    print(f"\n{'='*58}")
    print(f"  CONFIDENCE ANALYSIS — {ticker}  (H={horizon} days)")
    print(f"{'='*58}")
    print(f"  Model target price  : ${score['model_final']:.4f}")
    print(f"  Stochastic median   : ${score['median_path']:.4f}")
    print(f"  Pct. rank           : {score['pct_rank']:.1f}th percentile")
    print(f"  Dir. agreement      : {score['dir_agreement']:.1f}% of paths")
    print(f"  {zcol} CONFIDENCE SCORE: {score['confidence']:.1f} / 100")
    print(f"  5th / 95th pct.     : ${score['p5']:.2f} — ${score['p95']:.2f}")
    print(f"  σ annualised        : {sigma_adj*100:.1f}%   VIX: {vix:.1f}")
    print(f"  Jump intensity λ    : {lam:.2f} jumps/yr")
    print(f"  Total paths         : {len(all_paths):,}")
    print(f"{'='*58}\n")

    fig = plot_mc_fan_chart(all_paths, fan_q, model_prices, score,
                             actual_prices=actual_prices,
                             ticker=ticker, horizon=horizon,
                             meta=meta, save_path=save_path, figsize=figsize)
    return fig, all_paths, score, meta
