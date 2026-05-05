# Stock Forecasting v7 — CNN-BiLSTM Ensemble vs Transformer Benchmarks

> **Research-grade probabilistic forecasting pipeline** for multi-horizon stock return prediction with comprehensive benchmark comparison and Monte Carlo confidence estimation.

---

## Overview

This project implements and benchmarks a custom **CNN-BiLSTM v7 ensemble** against state-of-the-art transformer-based architectures and classical statistical models for multi-horizon stock return forecasting.

### Prediction Targets
- **Log returns** over horizons **H = {1, 3, 5, 10, 21}** trading days
- Dual head: **regression** (point forecast) + **classification** (directional signal)
- Probabilistic confidence via **Monte Carlo fan charts**

### Models Compared

| Category | Model |
|---|---|
| **Proposed** | CNN-BiLSTM v7 (3× ensemble) |
| **Transformer** | PatchTST, Informer, Autoformer, TimesNet |
| **Statistical** | ARIMA + GARCH + Prophet ensemble |

---

## Architecture — CNN-BiLSTM v7

The proposed model combines five specialized input streams into a deep hybrid architecture:

```
Inputs:
  price_seq   (N, 40, 15)  — OHLCV + technical indicators
  market_seq  (N, 40, 8)   — macro/sector features
  volume_seq  (N, 40, 6)   — volume microstructure
  ticker_id   (N,)          — learnable ticker embedding
  sector_id   (N,)          — learnable sector embedding

Encoder:
  ┌─────────────────────────────────────────┐
  │  Multi-Scale CNN  (k=3,5,7 + SE block)  │
  │  Rotary Positional Encoding (RoPE)      │
  │  Transformer Encoder (4 heads, 2 layers)│
  │  BiLSTM (128 → 64 units)               │
  └─────────────────────────────────────────┘
          ↓
  Dual Head:
    regression_out   → H1, H3, H5, H10, H21 log-returns
    classification_out → directional probability (up/flat/down)
```

**Key design choices:**
- **Rotary PE** — relative position encoding that generalises across sequence lengths
- **Squeeze-Excitation blocks** — channel-wise feature recalibration after CNN
- **Multi-scale convolutions** — captures short, medium, and long momentum simultaneously
- **BiLSTM** — bidirectional temporal context for the full lookback window
- **N=3 ensemble** — reduces variance, provides implicit uncertainty estimate

---

## Project Structure

```
stock-forecasting-v7/
├── src/
│   └── stock_forecaster/
│       ├── __init__.py          # Public API re-exports
│       ├── config.py            # Hyperparameters, feature groups, palette
│       ├── features.py          # Encoder builders, feature engineering
│       ├── pipeline.py          # StockPipeline, windowing, train/test split
│       ├── model_proposed.py    # CNN-BiLSTM v7 architecture
│       ├── model_patchtst.py    # PatchTST benchmark
│       ├── model_informer.py    # Informer with distilling attention
│       ├── model_autoformer.py  # Autoformer with series decomposition
│       ├── model_timesnet.py    # TimesNet with 2D temporal modeling
│       ├── model_statistical.py # ARIMA + GARCH + Prophet ensemble
│       ├── evaluation.py        # Metrics, inference, horizon evaluation
│       ├── backtesting.py       # Long-only backtest engine
│       ├── monte_carlo.py       # GBM + Jump-Diffusion + GARCH-MC fan charts
│       ├── predictor.py         # V7Predictor, save/load bundle
│       └── visualization.py    # All plotting (fig1–fig6, dashboards)
├── notebooks/
│   └── research_benchmark.ipynb  # Full reproducible research notebook
├── docs/                         # Extended documentation
├── pyproject.toml
├── .gitignore
└── README.md
```

---

## Quickstart

### Installation

```bash
git clone https://github.com/yourusername/stock-forecasting-v7.git
cd stock-forecasting-v7

# Create virtual environment
python -m venv .venv
source .venv/bin/activate      # Linux/macOS
# .venv\Scripts\activate       # Windows

# Install package + dependencies
pip install -e ".[dev]"

# GPU (optional)
pip install -e ".[gpu]"
```

### Run the Research Notebook

```bash
jupyter notebook notebooks/research_benchmark.ipynb
```

Make sure `DATA_PATH` in **§1 · Configuration** points to your Parquet dataset.

---

## Configuration

All hyperparameters live in `src/stock_forecaster/config.py`:

```python
# Key settings
LOOKBACK    = 40        # Sequence length (trading days)
HORIZONS    = [1, 3, 5, 10, 21]  # Forecast horizons
N_ENSEMBLE  = 3         # Number of ensemble members
BATCH_SIZE  = 256
EPOCHS      = 120
LR          = 3e-4

PRICE_FEATURES  = [...]  # 15 OHLCV + technical features
MARKET_FEATURES = [...]  # 8 macro/sector features
VOLUME_FEATURES = [...]  # 6 volume microstructure features
```

---

## Evaluation Metrics

| Metric | Description | Target |
|---|---|---|
| **MAPE** | Mean Absolute Percentage Error | Lower is better |
| **DirAcc** | Directional Accuracy (regression) | > 55% meaningful |
| **DirAcc_cls** | Directional Accuracy (classifier head) | > 55% meaningful |
| **IC** | Information Coefficient (Pearson ρ) | > 0.05 useful |
| **Sharpe** | Annualised Sharpe Ratio | > 1.0 good |
| **MaxDD** | Maximum Drawdown | Closer to 0% |
| **WinRate** | Fraction of profitable trades | > 50% baseline |
| **Calmar** | Return / MaxDD | Higher is better |

---

## Monte Carlo Confidence Engine

For any prediction, three stochastic processes are simulated:

1. **Geometric Brownian Motion (GBM)** — log-normal diffusion baseline
2. **Jump-Diffusion (Merton)** — GBM + Poisson jump events for tail risk
3. **GARCH-MC** — volatility clustering via GARCH(1,1) innovations

Fan charts show the **5th/25th/75th/95th percentile paths** across 1,000 simulations, giving a calibrated confidence band around each forecast.

```python
from stock_forecaster import V7Predictor

predictor = V7Predictor.from_bundle("v7_bundle/")
result = predictor.predict("AAPL", df_recent, horizon=21)
result.plot_fan_chart()
```

---

## Dataset Format

The pipeline expects a **Parquet file** with the following columns (minimum):

| Column | Description |
|---|---|
| `date` | Trading date (datetime or string) |
| `ticker` | Ticker symbol string |
| `Open`, `High`, `Low`, `Close`, `Volume` | OHLCV |
| `sector` | Sector label (string) |
| + technical indicators | As specified in `PRICE_FEATURES` |

---

## Saving & Loading a Bundle

```python
from stock_forecaster import save_v7_bundle, load_v7_bundle, V7Predictor

# After training
save_v7_bundle(ensemble_models, pipeline, ticker_encoder, sector_encoder,
               save_dir="v7_bundle/")

# Fresh kernel — no retraining required
bundle = load_v7_bundle("v7_bundle/")
predictor = V7Predictor(**bundle)

# Predict
pred = predictor.predict("MSFT", df_last_60_days, horizon=5)
print(pred)
```

---

## Reproducing Results

The notebook is fully self-contained and walk-forward safe:

1. **Train/test split** is chronological — no lookahead bias
2. **Walk-forward evaluation** — models never see future data
3. **Backtesting** — long-only, end-of-day execution, 10 bps transaction cost
4. All random seeds are fixed via `config.SEED = 42`

---

## Requirements

- Python ≥ 3.10
- TensorFlow ≥ 2.15
- See `pyproject.toml` for the full dependency list

---

## License

MIT — see [LICENSE](LICENSE) for details.

---

## Citation

If you use this codebase in research, please cite:

```bibtex
@software{stock_forecaster_v7,
  title   = {Stock Forecasting v7: CNN-BiLSTM Ensemble vs Transformer Benchmarks},
  year    = {2025},
  url     = {https://github.com/yourusername/stock-forecasting-v7}
}
```
