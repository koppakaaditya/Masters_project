"""
model_autoformer.py
===================
Autoformer benchmark model for stock return forecasting.

Reference
---------
Wu et al., "Autoformer: Decomposition Transformers with Auto-Correlation
for Long-Term Series Forecasting", NeurIPS 2021.
https://arxiv.org/abs/2106.13008

Architecture
------------
  The key novelty is series *decomposition*: at each encoder layer the
  input is split into trend and seasonal components via a moving-average
  filter.  Only the de-trended seasonal component is passed to the next
  layer, preventing the trend from interfering with attention learning.

  Flow: Proj + Dropout → N × Autoformer block → Cat(AvgPool, MaxPool)
        → Dense head → Dual output
"""

import tensorflow as tf
from tensorflow.keras import Model, Input, layers
from tensorflow.keras.optimizers import Adam

from .config import (
    HORIZONS, LOOKBACK, N_FEATURES,
    AUTOFORMER_DIM, AUTOFORMER_HEADS, MOVING_AVG,
    DROPOUT_RATE, LEARNING_RATE,
)


# ── Series decomposition layer ────────────────────────────────────────────────

class SeriesDecomp(layers.Layer):
    """
    Trend / seasonal decomposition via a centred moving-average filter.

    Returns (seasonal, trend) where seasonal = input - trend.
    The moving average uses symmetric padding to avoid boundary artefacts.
    """

    def __init__(self, k: int = MOVING_AVG, **kw):
        super().__init__(**kw)
        self.k  = k
        self.pl = k // 2          # left padding
        self.pr = k - k // 2 - 1  # right padding

    def call(self, x):
        # Symmetric-pad along the time axis
        x_pad = tf.concat([
            tf.tile(x[:, :1, :],  (1, self.pl, 1)),
            x,
            tf.tile(x[:, -1:, :], (1, self.pr, 1)),
        ], axis=1)
        trend    = tf.nn.avg_pool1d(x_pad, self.k, 1, 'VALID')
        seasonal = x - trend
        return seasonal, trend

    def get_config(self):
        return dict(**super().get_config(), k=self.k)


# ── Autoformer encoder block ──────────────────────────────────────────────────

def autoformer_block(x, d: int, heads: int, name: str, dropout: float = DROPOUT_RATE):
    """
    One Autoformer encoder layer with two decomposition steps.

    After the MHSA residual: decompose → pass seasonal to FFN.
    After the FFN residual:  decompose → pass seasonal to next layer.
    """
    decomp1 = SeriesDecomp(name=f'{name}_dec1')
    ln1     = layers.LayerNormalization(epsilon=1e-6, name=f'{name}_ln1')(x)
    attn    = layers.MultiHeadAttention(heads, d // heads, dropout=dropout,
                                        name=f'{name}_mha')(ln1, ln1)
    x1_s, _ = decomp1(x + layers.Dropout(dropout, name=f'{name}_ado')(attn))

    decomp2  = SeriesDecomp(name=f'{name}_dec2')
    ln2      = layers.LayerNormalization(epsilon=1e-6, name=f'{name}_ln2')(x1_s)
    ff       = layers.Dense(d, name=f'{name}_ff2')(
               layers.Dropout(dropout, name=f'{name}_fdo')(
               layers.Dense(d * 2, activation='gelu', name=f'{name}_ff1')(ln2)))
    x2_s, _ = decomp2(x1_s + ff)
    return x2_s


# ── Model builder ─────────────────────────────────────────────────────────────

def build_autoformer(
    seq:      int   = LOOKBACK,
    nf:       int   = N_FEATURES,
    d:        int   = AUTOFORMER_DIM,
    heads:    int   = AUTOFORMER_HEADS,
    n_layers: int   = 2,
    n_out:    int   = len(HORIZONS),
    dropout:  float = DROPOUT_RATE,
    lr:       float = LEARNING_RATE,
) -> Model:
    """
    Build and compile the Autoformer benchmark model.

    Returns
    -------
    Compiled Keras Model with outputs:
      reg_out : (batch, n_out) — log-return estimates
      cls_out : (batch, n_out) — P(return > 0)
    """
    inp = Input((seq, nf), name='af_in')

    x = layers.Dropout(dropout, name='af_do')(
        layers.Dense(d, name='af_proj')(inp))

    for i in range(n_layers):
        x = autoformer_block(x, d, heads, f'af{i}', dropout)

    # Concatenate average and max pooling for richer global representation
    x = layers.Dropout(dropout, name='af_hdo')(
        layers.Dense(d, activation='gelu', name='af_h')(
        layers.Concatenate(name='af_cat')([
            layers.GlobalAveragePooling1D(name='af_avg')(x),
            layers.GlobalMaxPooling1D(   name='af_max')(x),
        ])))

    # Dual head
    out_reg = layers.Dense(n_out, dtype='float32', name='reg_out')(x)
    out_cls = layers.Activation('sigmoid', dtype='float32', name='cls_out')(
              layers.Dense(n_out, dtype='float32', name='cls_logit')(x))

    m = Model(inp, [out_reg, out_cls], name='Autoformer')
    m.compile(
        Adam(lr, clipnorm=1.0),
        loss         = {'reg_out': 'huber', 'cls_out': 'binary_crossentropy'},
        loss_weights = {'reg_out': 0.85,    'cls_out': 0.15},
        metrics      = {'reg_out': ['mae'],  'cls_out': ['accuracy']},
    )
    return m
