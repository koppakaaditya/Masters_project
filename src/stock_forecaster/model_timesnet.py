"""
model_timesnet.py
=================
TimesNet benchmark model for stock return forecasting.

Reference
---------
Wu et al., "TimesNet: Temporal 2D-Variation Modeling for General Time
Series Analysis", ICLR 2023.  https://arxiv.org/abs/2210.02186

Architecture
------------
  TimesNet reshapes the 1-D time series into a 2-D (period × length)
  representation by folding along the dominant frequency period.
  A 2-D Inception-style Conv block then captures intra-period (column)
  and inter-period (row) patterns simultaneously.

  Key insight: financial time-series exhibit multiple overlapping
  periodicities (daily, weekly, monthly). Treating the sequence as a
  2-D "image" lets standard Conv2D kernels model both simultaneously.

  Flow: Linear proj → N × TimesBlock → Flatten → Dense → Dual head
"""

import tensorflow as tf
from tensorflow.keras import Model, Input, layers
from tensorflow.keras.optimizers import Adam

from .config import (
    HORIZONS, LOOKBACK, N_FEATURES,
    TIMESNET_DIM, TIMESNET_FILTS, TOP_K_FREQ,
    DROPOUT_RATE, LEARNING_RATE,
)


# ── TimesBlock ────────────────────────────────────────────────────────────────

class TimesBlock(layers.Layer):
    """
    Core TimesNet building block.

    1. Determine a dominant period from the sequence length.
    2. Fold the 1-D sequence into (n_rows × period) 2-D tiles.
    3. Apply a pair of Conv2D kernels (3×3 and 5×5) — Inception style.
    4. Project back to *d* channels and unfold to 1-D.
    5. Residual add + LayerNorm.

    Parameters
    ----------
    d        : model dimension (number of channels)
    n_filters: Conv2D output filters before final 1×1 projection
    top_k    : number of dominant frequencies used to determine the period
    """

    def __init__(self, d: int, n_filters: int, top_k: int = TOP_K_FREQ, **kw):
        super().__init__(**kw)
        self.d     = d
        self.top_k = top_k
        self.c3    = layers.Conv2D(n_filters, (3, 3), padding='same', activation='gelu')
        self.c5    = layers.Conv2D(n_filters, (5, 5), padding='same', activation='gelu')
        self.proj  = layers.Conv2D(d, (1, 1), padding='same')
        self.ln    = layers.LayerNormalization(epsilon=1e-6)

    def call(self, x):
        B      = tf.shape(x)[0]
        T      = tf.shape(x)[1]
        D      = self.d

        # Determine fold period
        period  = tf.maximum(2, T // self.top_k)
        pad_len = (period - T % period) % period

        # Pad to make T divisible by period
        padding = tf.zeros((B, pad_len, D), dtype=x.dtype)
        x_p     = tf.concat([x, padding], axis=1)
        T2      = T + pad_len
        n_rows  = T2 // period

        # Reshape to 2-D
        x2 = tf.reshape(x_p, (B, n_rows, period, D))

        # 2-D Inception-style conv
        x2_f = tf.cast(x2, tf.float32)
        f    = self.c3(x2_f) + self.c5(x2_f)
        f    = self.proj(f)
        f    = tf.cast(f, x.dtype)

        # Unfold back to 1-D
        out = tf.reshape(f, (B, T2, D))[:, :T, :]
        return self.ln(tf.cast(x, tf.float32) + tf.cast(out, tf.float32))

    def get_config(self):
        return dict(**super().get_config(), d=self.d, top_k=self.top_k)


# ── Model builder ─────────────────────────────────────────────────────────────

def build_timesnet(
    seq:      int   = LOOKBACK,
    nf:       int   = N_FEATURES,
    d:        int   = TIMESNET_DIM,
    n_filt:   int   = TIMESNET_FILTS,
    n_layers: int   = 2,
    n_out:    int   = len(HORIZONS),
    dropout:  float = DROPOUT_RATE,
    lr:       float = LEARNING_RATE,
) -> Model:
    """
    Build and compile the TimesNet benchmark model.

    Returns
    -------
    Compiled Keras Model with outputs:
      reg_out : (batch, n_out) — log-return estimates
      cls_out : (batch, n_out) — P(return > 0)
    """
    inp = Input((seq, nf), name='tn_in')

    x = layers.Dense(d, name='tn_proj')(inp)
    for i in range(n_layers):
        x = TimesBlock(d, n_filt, name=f'tn{i}')(x)

    x = layers.Dropout(dropout, name='tn_hdo')(
        layers.Dense(d, activation='gelu', name='tn_h')(
        layers.Flatten(name='tn_flat')(x)))

    # Dual head
    out_reg = layers.Dense(n_out, dtype='float32', name='reg_out')(x)
    out_cls = layers.Activation('sigmoid', dtype='float32', name='cls_out')(
              layers.Dense(n_out, dtype='float32', name='cls_logit')(x))

    m = Model(inp, [out_reg, out_cls], name='TimesNet')
    m.compile(
        Adam(lr, clipnorm=1.0),
        loss         = {'reg_out': 'huber', 'cls_out': 'binary_crossentropy'},
        loss_weights = {'reg_out': 0.85,    'cls_out': 0.15},
        metrics      = {'reg_out': ['mae'],  'cls_out': ['accuracy']},
    )
    return m
