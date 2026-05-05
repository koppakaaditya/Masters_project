"""
stock_forecaster
================
Research-grade multi-horizon stock return forecasting system (v7).

Proposed model: Multi-Scale CNN [3,5,10,21] + SE + RoPE Transformer
                + BiLSTM · Dual Head · Sector Embedding · 3-Model Ensemble

Benchmarks: PatchTST · Informer · Autoformer · TimesNet · Statistical Ensemble
"""

from .config import *                          # noqa: F401,F403
from .features import (                        # noqa: F401
    build_ticker_encoder, build_sector_encoder,
    add_log_return_target, winsorize_targets, add_extra_features,
)
from .pipeline import StockPipeline, build_windows, stack_pool   # noqa: F401
from .model_proposed import build_model, RotaryPE                # noqa: F401
from .model_patchtst import build_patchtst                       # noqa: F401
from .model_informer import build_informer                       # noqa: F401
from .model_autoformer import build_autoformer                   # noqa: F401
from .model_timesnet import build_timesnet                       # noqa: F401
from .model_statistical import StatisticalEnsemble, run_stat_ensemble  # noqa: F401
from .evaluation import (                      # noqa: F401
    predict_ensemble, predict_split_multi, horizon_metrics_v7,
    infer, metrics, stat_metrics, regime_labels, evaluate_all_tickers,
)
from .backtesting import backtest, backtest_all_models           # noqa: F401
from .monte_carlo import (                     # noqa: F401
    simulate_gbm, simulate_jump_diffusion, simulate_garch_mc,
    compute_fan_quantiles, mc_confidence_score, build_confidence_chart,
)
from .predictor import V7Predictor, save_v7_bundle, load_v7_bundle  # noqa: F401
