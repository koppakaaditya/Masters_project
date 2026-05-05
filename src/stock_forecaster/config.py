"""
config.py
=========
Central configuration for the CNN-BiLSTM v7 Stock Forecasting System.

All hyperparameters, feature groups, model dimensions, and training
settings are defined here. Import from this module everywhere else so
there is a single source of truth.
"""

# ── Feature groups ─────────────────────────────────────────────────────────────
PRICE_FEATURES = [
    'Open', 'High', 'Low', 'Close', 'Adj_Close',
    'stock_ret_1d', 'stock_ret_5d', 'stock_ret_10d',
    'stock_vol_10d', 'stock_vol_20d',
    'ma_10', 'ma_20', 'ema_10', 'rsi_14',
    'hl_range', 'oc_change',
    'bb_width', 'rsi_divergence', 'price_vs_ma20', 'atr_14',
    # v7 regime features
    'regime_vix', 'regime_trend', 'regime_vol',
]

MARKET_FEATURES = [
    'SP500', 'NASDAQ', 'DOW', 'RUSSELL2000', 'NYSE',
    'VIX', 'QQQ', 'SPY', 'IWM', 'GLD', 'SLV', 'USO', 'FED_FUNDS',
]

VOLUME_FEATURES = ['Volume', 'log_volume', 'volume_change']

ALL_FEATURES = PRICE_FEATURES + MARKET_FEATURES + VOLUME_FEATURES
N_FEATURES   = len(ALL_FEATURES)

# ── Prediction horizons ────────────────────────────────────────────────────────
HORIZONS    = [1, 3, 5, 10, 21]
TARGET_COLS = [f'target_h{h}' for h in HORIZONS]
DIR_COLS    = [f'dir_h{h}'    for h in HORIZONS]

# ── Walk-forward split ratios ──────────────────────────────────────────────────
TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15
TEST_FRAC  = 0.15

# ── Sliding-window settings ────────────────────────────────────────────────────
LOOKBACK    = 40
CNN_KERNELS = [3, 5, 10, 21]

# ── Training hyperparameters ───────────────────────────────────────────────────
EPOCHS        = 80
BATCH_SIZE    = 512
LEARNING_RATE = 3e-4
DROPOUT_RATE  = 0.30
L2_REG        = 2e-4

# ── Proposed model (CNN-BiLSTM v7) architecture ────────────────────────────────
CNN_FILTERS      = 64
TRANSFORMER_DIM  = 256
ATTN_HEADS       = 4
LSTM_UNITS       = [64, 64]
TICKER_EMBED_DIM = 32
SECTOR_EMBED_DIM = 16
SE_RATIO         = 8
HORIZON_WEIGHTS  = [1.0, 1.0, 1.0, 1.0, 1.0]   # per-horizon loss weights
N_ENSEMBLE       = 3

# ── Artefact paths ─────────────────────────────────────────────────────────────
MODEL_PATH          = 'cnn_lstm_v7_{}.keras'
SCALERS_PATH        = 'scalers_v7.pkl'
ENCODER_PATH        = 'ticker_encoder_v7.pkl'
SECTOR_ENCODER_PATH = 'sector_encoder_v7.pkl'
PLOT_TICKERS        = ['AAPL', 'MSFT', 'GOOGL']

# ── Benchmark DL model dimensions ─────────────────────────────────────────────
PATCH_LEN        = 12
PATCH_STRIDE     = 6
PATCHTST_DIM     = 128
PATCHTST_HEADS   = 4
PATCHTST_LAYERS  = 2

INFORMER_DIM     = 128
INFORMER_HEADS   = 4
INFORMER_LAYERS  = 3

AUTOFORMER_DIM   = 128
AUTOFORMER_HEADS = 4
MOVING_AVG       = 25

TIMESNET_DIM     = 64
TIMESNET_FILTS   = 32
TOP_K_FREQ       = 3

# ── Statistical ensemble ───────────────────────────────────────────────────────
ARIMA_ORDER      = (2, 1, 2)
GARCH_P, GARCH_Q = 1, 1
STAT_LOOKBACK    = 252

# ── Backtesting ────────────────────────────────────────────────────────────────
TC_COST = 0.001          # round-trip transaction cost (10 bps)

# ── Plotting palette ───────────────────────────────────────────────────────────
PALETTE = {
    'proposed'   : '#2196F3',
    'patchtst'   : '#4CAF50',
    'autoformer' : '#FF9800',
    'informer'   : '#9C27B0',
    'timesnet'   : '#F44336',
    'statistical': '#795548',
    'actual'     : '#212121',
}
MODEL_NAMES = ['proposed', 'patchtst', 'autoformer', 'informer', 'timesnet', 'statistical']
