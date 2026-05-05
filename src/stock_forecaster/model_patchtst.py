"""
model_patchtst.py
=================
PatchTST benchmark model for stock return forecasting.

Reference
---------
Nie et al., "A Time Series is Worth 64 Words: Long-term Forecasting with
Transformers", ICLR 2023.  https://arxiv.org/abs/2211.14730

Architecture
------------
  1. Input series is divided into overlapping patches of length *patch_len*
     with stride *patch_stride* → each patch treated as a "token".
  2. Patch tokens are linearly projected into a *d_model*-dimensional space
     and combined with learnable positional embeddings.
  3. A stack of *n_layers* vanilla Transformer encoder blocks refines the
     patch representations.
  4. The flattened patch sequence feeds a dual head (regression + direction).
"""

import tensorflow as tf
from tensorflow.keras import Model, Input, layers
from tensorflow.keras.optimizers import Adam

from .config import (
    HORIZONS, LOOKBACK, N_FEATURES,
    PATCH_LEN, PATCH_STRIDE, PATCHTST_DIM, PATCHTST_HEADS, PATCHTST_LAYERS,
    DROPOUT_RATE, LEARNING_RATE,
)


# ── Shared Transformer block (pre-LN) ─────────────────────────────────────────

def _transformer_block(x, d: int, heads: int, drop: float, name: str):
    """Pre-LayerNorm Transformer encoder block (MHSA + FFN)."""
    ln1  = layers.LayerNormalization(epsilon=1e-6, name=f'{name}_ln1')(x)
    attn = layers.MultiHeadAttention(num_heads=heads, key_dim=d // heads,
                                     dropout=drop, name=f'{name}_mha')(ln1, ln1)
    x    = layers.Add(name=f'{name}_a')([x, layers.Dropout(drop, name=f'{name}_ado')(attn)])
    ln2  = layers.LayerNormalization(epsilon=1e-6, name=f'{name}_ln2')(x)
    ff   = layers.Dense(d, name=f'{name}_ff2')(
           layers.Dropout(drop, name=f'{name}_fdo')(
           layers.Dense(d * 2, activation='gelu', name=f'{name}_ff1')(ln2)))
    return layers.Add(name=f'{name}_b')([x, ff])


# ── Patch embedding layer ─────────────────────────────────────────────────────

class PatchEmbedding(layers.Layer):
    """
    Slice the input time-series into overlapping patches and linearly
    project each patch into a *d_model*-dimensional token.

    Parameters
    ----------
    patch_len : length of each patch window
    stride    : step between consecutive patches
    d_model   : output embedding dimension
    """

    def __init__(self, patch_len: int, stride: int, d_model: int, **kw):
        super().__init__(**kw)
        self.pl   = patch_len
        self.st   = stride
        self.proj = layers.Dense(d_model)

    def call(self, x):
        B       = tf.shape(x)[0]
        patches = tf.signal.frame(x, self.pl, self.st, axis=1)
        np_     = tf.shape(patches)[1]
        patches = tf.reshape(patches, (B, np_, self.pl * x.shape[-1]))
        return self.proj(patches)

    def get_config(self):
        return dict(**super().get_config(), pl=self.pl, st=self.st)


# ── Model builder ─────────────────────────────────────────────────────────────

def build_patchtst(
    seq:      int   = LOOKBACK,
    nf:       int   = N_FEATURES,
    pl:       int   = PATCH_LEN,
    st:       int   = PATCH_STRIDE,
    d:        int   = PATCHTST_DIM,
    heads:    int   = PATCHTST_HEADS,
    n_layers: int   = PATCHTST_LAYERS,
    n_out:    int   = len(HORIZONS),
    dropout:  float = DROPOUT_RATE,
    lr:       float = LEARNING_RATE,
) -> Model:
    """
    Build and compile the PatchTST benchmark model.

    Returns
    -------
    Compiled Keras Model with outputs:
      reg_out : (batch, n_out) — log-return estimates
      cls_out : (batch, n_out) — P(return > 0)
    """
    n_patches = (seq - pl) // st + 1
    inp = Input((seq, nf), name='ptst_in')

    # Patch embedding + positional embedding
    x   = PatchEmbedding(pl, st, d, name='patch_emb')(inp)
    pos = layers.Embedding(n_patches, d, name='pos_emb')(
          tf.range(n_patches)[tf.newaxis, :])
    x   = layers.Dropout(dropout, name='patch_do')(
          layers.Add(name='pos_add')([x, pos]))

    # Transformer stack
    for i in range(n_layers):
        x = _transformer_block(x, d, heads, dropout, f'ptst{i}')

    # Flatten → projection head
    x = layers.Dropout(dropout, name='ptst_hdo')(
        layers.Dense(d, activation='gelu', name='ptst_h1')(
        layers.Flatten(name='ptst_flat')(x)))

    # Dual head
    out_reg = layers.Dense(n_out, dtype='float32', name='reg_out')(x)
    out_cls = layers.Activation('sigmoid', dtype='float32', name='cls_out')(
              layers.Dense(n_out, dtype='float32', name='cls_logit')(x))

    m = Model(inp, [out_reg, out_cls], name='PatchTST')
    m.compile(
        Adam(lr, clipnorm=1.0),
        loss         = {'reg_out': 'huber', 'cls_out': 'binary_crossentropy'},
        loss_weights = {'reg_out': 0.85,    'cls_out': 0.15},
        metrics      = {'reg_out': ['mae'],  'cls_out': ['accuracy']},
    )
    return m
