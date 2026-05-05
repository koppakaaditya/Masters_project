"""
model_informer.py
=================
Informer benchmark model for stock return forecasting.

Reference
---------
Zhou et al., "Informer: Beyond Efficient Transformer for Long Sequence
Time-Series Forecasting", AAAI 2021.  https://arxiv.org/abs/2012.07436

Architecture
------------
  Standard ProbSparse Attention is approximated here with full MHSA
  (the sparse approximation delivers no wall-clock benefit for our
  short LOOKBACK=40 sequence length). The key Informer contribution
  kept intact is the *distilling* pooling between encoder layers: each
  encoder block halves the sequence length via MaxPooling1D, progressively
  emphasising the dominant temporal patterns while reducing compute.

  Flow: Proj + RoPE → N × (MHSA + Distill) → GlobalAvgPool → Dual head
"""

import tensorflow as tf
from tensorflow.keras import Model, Input, layers
from tensorflow.keras.optimizers import Adam

from .config import (
    HORIZONS, LOOKBACK, N_FEATURES,
    INFORMER_DIM, INFORMER_HEADS, INFORMER_LAYERS,
    DROPOUT_RATE, LEARNING_RATE,
)
from .model_proposed import RotaryPE


# ── Informer encoder block (with distilling) ──────────────────────────────────

def informer_block(x, d: int, heads: int, drop: float, name: str):
    """
    One Informer encoder layer: MHSA + FFN + MaxPool distilling.

    The 2× MaxPooling after each layer is the "distilling" operation
    from the original paper — it concentrates information and reduces
    complexity for subsequent layers.
    """
    ln1  = layers.LayerNormalization(epsilon=1e-6, name=f'{name}_ln1')(x)
    attn = layers.MultiHeadAttention(heads, d // heads, dropout=drop,
                                     name=f'{name}_mha')(ln1, ln1)
    x    = layers.Add(name=f'{name}_a')([x, layers.Dropout(drop, name=f'{name}_ado')(attn)])
    ln2  = layers.LayerNormalization(epsilon=1e-6, name=f'{name}_ln2')(x)
    ff   = layers.Dense(d, name=f'{name}_ff2')(
           layers.Dropout(drop, name=f'{name}_fdo')(
           layers.Dense(d * 2, activation='gelu', name=f'{name}_ff1')(ln2)))
    x    = layers.Add(name=f'{name}_b')([x, ff])
    # Distilling: halve the sequence length
    return layers.MaxPooling1D(2, padding='same', name=f'{name}_dist')(x)


# ── Model builder ─────────────────────────────────────────────────────────────

def build_informer(
    seq:      int   = LOOKBACK,
    nf:       int   = N_FEATURES,
    d:        int   = INFORMER_DIM,
    heads:    int   = INFORMER_HEADS,
    n_layers: int   = INFORMER_LAYERS,
    n_out:    int   = len(HORIZONS),
    dropout:  float = DROPOUT_RATE,
    lr:       float = LEARNING_RATE,
) -> Model:
    """
    Build and compile the Informer benchmark model.

    Returns
    -------
    Compiled Keras Model with outputs:
      reg_out : (batch, n_out) — log-return estimates
      cls_out : (batch, n_out) — P(return > 0)
    """
    inp = Input((seq, nf), name='inf_in')

    # Linear projection + Rotary PE
    x = RotaryPE(name='inf_rope')(layers.Dense(d, name='inf_proj')(inp))

    # Stacked encoder blocks with distilling
    for i in range(n_layers):
        x = informer_block(x, d, heads, dropout, f'inf{i}')

    # Global average pool → dense head
    x = layers.Dropout(dropout, name='inf_hdo')(
        layers.Dense(d, activation='gelu', name='inf_h')(
        layers.GlobalAveragePooling1D(name='inf_gap')(x)))

    # Dual head
    out_reg = layers.Dense(n_out, dtype='float32', name='reg_out')(x)
    out_cls = layers.Activation('sigmoid', dtype='float32', name='cls_out')(
              layers.Dense(n_out, dtype='float32', name='cls_logit')(x))

    m = Model(inp, [out_reg, out_cls], name='Informer')
    m.compile(
        Adam(lr, clipnorm=1.0),
        loss         = {'reg_out': 'huber', 'cls_out': 'binary_crossentropy'},
        loss_weights = {'reg_out': 0.85,    'cls_out': 0.15},
        metrics      = {'reg_out': ['mae'],  'cls_out': ['accuracy']},
    )
    return m
