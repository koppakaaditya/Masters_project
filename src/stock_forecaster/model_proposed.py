"""
model_proposed.py
=================
Proposed CNN-BiLSTM v7 architecture for multi-horizon stock return forecasting.

Architecture summary
--------------------
  Input streams  : Price (23 features) | Market (13 features) | Volume (3 features)
                   + Ticker embedding + Sector embedding
  Price branch   : Multi-Scale CNN [k=3,5,10,21] + Squeeze-Excite + MaxPool
  Market branch  : Multi-Scale CNN [k=3,5,10,21] + Squeeze-Excite + MaxPool
  Volume branch  : Single causal Conv1D + MaxPool
  Fusion         : Concat → Linear projection → Rotary PE → Transformer encoder
  Temporal       : Bidirectional LSTM → LSTM
  Supplementary  : Global mean + max statistics dense layer
  Embedding      : Ticker + Sector dense embeddings concatenated
  Dual head      : regression_out (Huber) + classification_out (BCE)
  Ensemble       : 3 independently seeded models, predictions averaged

References
----------
  Rotary PE (RoPE)  : Su et al., 2021
  Squeeze-Excite    : Hu et al., 2018
  Causal Conv1D     : van den Oord et al., 2016 (WaveNet)
  Bidirectional LSTM: Schuster & Paliwal, 1997
"""

import tensorflow as tf
from tensorflow.keras import Model, Input, layers, regularizers
from tensorflow.keras.optimizers import Adam

from .config import (
    PRICE_FEATURES, MARKET_FEATURES, VOLUME_FEATURES, HORIZONS,
    LOOKBACK, CNN_KERNELS, CNN_FILTERS, TRANSFORMER_DIM, ATTN_HEADS,
    LSTM_UNITS, TICKER_EMBED_DIM, SECTOR_EMBED_DIM, SE_RATIO,
    DROPOUT_RATE, L2_REG, LEARNING_RATE, HORIZON_WEIGHTS,
)


# ── Rotary Positional Encoding ────────────────────────────────────────────────

class RotaryPE(layers.Layer):
    """
    Rotary Position Embedding (RoPE) — Su et al., 2021.

    Encodes absolute position by rotating query/key pairs in the
    complex-number plane. Unlike additive sinusoidal PE, RoPE naturally
    expresses relative distance in the attention scores.
    """

    def call(self, x):
        shape = tf.shape(x)
        T = shape[1]
        D = x.shape[-1]
        if D is None:
            return x
        half = D // 2
        pos  = tf.cast(tf.range(T), tf.float32)[:, tf.newaxis]
        dim  = tf.cast(tf.range(half), tf.float32)[tf.newaxis, :]
        freq = 1.0 / (10000.0 ** (2.0 * dim / float(D)))
        angle = pos * freq
        sin = tf.cast(tf.sin(angle), x.dtype)
        cos = tf.cast(tf.cos(angle), x.dtype)
        x1  = x[..., :half]
        x2  = x[..., half:D]
        return tf.concat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)

    def get_config(self):
        return super().get_config()


# ── Squeeze-and-Excite block ──────────────────────────────────────────────────

def squeeze_excite_block(x, ratio: int = SE_RATIO, name: str = 'se'):
    """
    Channel-wise feature recalibration — Hu et al., 2018.

    Globally pools along the time axis, squeezes into a bottleneck,
    then excites each channel with a learned sigmoid gate.
    """
    C  = x.shape[-1]
    se = layers.GlobalAveragePooling1D(name=f'{name}_gap')(x)
    se = layers.Dense(max(C // ratio, 1), activation='relu',  name=f'{name}_sq')(se)
    se = layers.Dense(C, activation='sigmoid',                 name=f'{name}_ex')(se)
    se = layers.Reshape((1, C),                                name=f'{name}_reshape')(se)
    return layers.Multiply(name=f'{name}_scale')([x, se])


# ── Multi-scale CNN block ─────────────────────────────────────────────────────

def multi_scale_cnn_block(
    x,
    filters:  int,
    kernels:  list,
    l2:       float,
    dropout:  float,
    name:     str,
):
    """
    Parallel causal Conv1D branches at multiple kernel sizes, concatenated
    and recalibrated with Squeeze-Excite.

    Each branch:  CausalConv1D → BatchNorm → GELU
    Merged:       Concat → SE-block → Dropout
    Residual:     1×1 Conv projection with 10% stochastic depth
    """
    reg   = regularizers.l2(l2)
    total = filters * len(kernels)
    branches = []
    for k in kernels:
        b = layers.Conv1D(filters, k, padding='causal', activation=None,
                          kernel_regularizer=reg, name=f'{name}_k{k}')(x)
        b = layers.BatchNormalization(name=f'{name}_bn_k{k}')(b)
        b = layers.Activation('gelu', name=f'{name}_act_k{k}')(b)
        branches.append(b)

    merged   = layers.Concatenate(axis=-1, name=f'{name}_concat')(branches)
    residual = layers.Conv1D(total, 1, padding='same', use_bias=False,
                             kernel_regularizer=reg, name=f'{name}_res_proj')(x)
    residual = layers.BatchNormalization(name=f'{name}_res_bn')(residual)
    residual = layers.Dropout(0.10, name=f'{name}_stoch_depth')(residual)

    out = layers.Add(name=f'{name}_add')([merged, residual])
    out = squeeze_excite_block(out, ratio=SE_RATIO, name=f'{name}_se')
    out = layers.Dropout(dropout, name=f'{name}_drop')(out)
    return out


# ── Transformer encoder block ─────────────────────────────────────────────────

def transformer_encoder_block(
    x,
    embed_dim: int,
    num_heads: int,
    ff_dim:    int,
    dropout:   float,
    name:      str,
):
    """
    Standard post-LN Transformer encoder block (MHSA + FFN).
    Uses GELU activations inside the feed-forward network.
    """
    attn_out = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=embed_dim // num_heads,
        dropout=dropout,
        name=f'{name}_mha',
    )(x, x)
    attn_out = layers.Dropout(dropout, name=f'{name}_attn_drop')(attn_out)
    x1 = layers.LayerNormalization(epsilon=1e-6, name=f'{name}_ln1')(x + attn_out)

    ff = layers.Dense(ff_dim, activation='gelu', name=f'{name}_ff1')(x1)
    ff = layers.Dropout(dropout, name=f'{name}_ff_drop')(ff)
    ff = layers.Dense(embed_dim, name=f'{name}_ff2')(ff)
    ff = layers.Dropout(dropout, name=f'{name}_ff_drop2')(ff)
    x2 = layers.LayerNormalization(epsilon=1e-6, name=f'{name}_ln2')(x1 + ff)
    return x2


# ── Main model builder ────────────────────────────────────────────────────────

def build_model(
    n_tickers:   int,
    n_sectors:   int,
    n_horizons:  int   = len(HORIZONS),
    lookback:    int   = LOOKBACK,
    n_price:     int   = len(PRICE_FEATURES),
    n_market:    int   = len(MARKET_FEATURES),
    n_volume:    int   = len(VOLUME_FEATURES),
    cnn_filters: int   = CNN_FILTERS,
    kernels:     list  = CNN_KERNELS,
    t_dim:       int   = TRANSFORMER_DIM,
    attn_heads:  int   = ATTN_HEADS,
    lstm_units:  list  = LSTM_UNITS,
    emb_dim:     int   = TICKER_EMBED_DIM,
    sec_dim:     int   = SECTOR_EMBED_DIM,
    dropout:     float = DROPOUT_RATE,
    l2:          float = L2_REG,
    lr                 = LEARNING_RATE,
) -> Model:
    """
    Build and compile the CNN-BiLSTM v7 dual-head model.

    Parameters
    ----------
    n_tickers   : total number of unique tickers (for embedding layer size)
    n_sectors   : total number of unique sectors
    lr          : float or Keras LearningRateSchedule

    Returns
    -------
    Compiled Keras Model with two outputs:
      regression_out     : (batch, n_horizons) — log-return point estimates
      classification_out : (batch, n_horizons) — P(return > 0) in [0, 1]
    """
    reg = regularizers.l2(l2)

    # ── Inputs ───────────────────────────────────────────────────────────────
    inp_price  = Input((lookback, n_price),  name='price_input')
    inp_market = Input((lookback, n_market), name='market_input')
    inp_volume = Input((lookback, n_volume), name='volume_input')
    inp_ticker = Input((1,), dtype='int32',  name='ticker_input')
    inp_sector = Input((1,), dtype='int32',  name='sector_input')

    # ── Embeddings ───────────────────────────────────────────────────────────
    ticker_emb = layers.Embedding(n_tickers, emb_dim, name='ticker_embedding')(inp_ticker)
    ticker_emb = layers.Flatten(name='ticker_flatten')(ticker_emb)

    sector_emb = layers.Embedding(n_sectors, sec_dim, name='sector_embedding')(inp_sector)
    sector_emb = layers.Flatten(name='sector_flatten')(sector_emb)

    # ── Multi-scale CNN per branch ────────────────────────────────────────────
    p = multi_scale_cnn_block(inp_price,  cnn_filters, kernels, l2, dropout, 'price')
    p = layers.MaxPooling1D(2, name='price_pool')(p)

    m = multi_scale_cnn_block(inp_market, cnn_filters, kernels, l2, dropout, 'market')
    m = layers.MaxPooling1D(2, name='market_pool')(m)

    v = layers.Conv1D(cnn_filters, 3, padding='causal', activation=None,
                      kernel_regularizer=reg, name='volume_conv')(inp_volume)
    v = layers.BatchNormalization(name='volume_bn')(v)
    v = layers.Activation('gelu',   name='volume_act')(v)
    v = layers.MaxPooling1D(2,      name='volume_pool')(v)
    v = layers.Dropout(dropout,     name='volume_drop')(v)

    # ── Merge → project → Rotary PE → Transformer ─────────────────────────────
    x = layers.Concatenate(axis=-1, name='branch_concat')([p, m, v])
    x = layers.Conv1D(t_dim, 1, name='proj_conv')(x)
    x = layers.LayerNormalization(epsilon=1e-6, name='proj_ln')(x)
    x = RotaryPE(name='rope')(x)
    x = transformer_encoder_block(
        x, embed_dim=t_dim, num_heads=attn_heads,
        ff_dim=t_dim * 2, dropout=dropout, name='trf',
    )

    # ── Bidirectional LSTM → LSTM ─────────────────────────────────────────────
    x = layers.Bidirectional(
        layers.LSTM(lstm_units[0], return_sequences=True,
                    kernel_regularizer=reg, recurrent_regularizer=reg),
        name='bilstm',
    )(x)
    x = layers.Dropout(dropout, name='bilstm_drop')(x)
    x = layers.LSTM(lstm_units[1], return_sequences=False,
                    kernel_regularizer=reg, recurrent_regularizer=reg,
                    name='lstm')(x)
    x = layers.Dropout(dropout, name='lstm_drop')(x)

    # ── Global statistics stream ──────────────────────────────────────────────
    all_inp = layers.Concatenate(axis=-1, name='all_inputs_concat')(
        [inp_price, inp_market, inp_volume])
    s_mean  = layers.GlobalAveragePooling1D(name='stats_mean')(all_inp)
    s_max   = layers.GlobalMaxPooling1D(    name='stats_max' )(all_inp)
    stats   = layers.Concatenate(           name='stats_concat')([s_mean, s_max])
    stats   = layers.Dense(64, activation='gelu', kernel_regularizer=reg,
                            name='stats_dense')(stats)
    stats   = layers.LayerNormalization(epsilon=1e-6, name='stats_ln')(stats)

    # ── Combine all streams ───────────────────────────────────────────────────
    combined = layers.Concatenate(name='final_concat')(
        [x, stats, ticker_emb, sector_emb])

    # ── Shared dense trunk ────────────────────────────────────────────────────
    h = layers.Dense(128, activation='gelu', kernel_regularizer=reg, name='head_d1')(combined)
    h = layers.LayerNormalization(epsilon=1e-6, name='head_ln1')(h)
    h = layers.Dropout(dropout,                name='head_drop1')(h)
    h = layers.Dense(64,  activation='gelu', kernel_regularizer=reg, name='head_d2')(h)
    h = layers.LayerNormalization(epsilon=1e-6, name='head_ln2')(h)
    h = layers.Dropout(dropout / 2,            name='head_drop2')(h)

    # ── Dual output heads ─────────────────────────────────────────────────────
    out_reg = layers.Dense(n_horizons, dtype='float32', name='regression_out')(h)
    h_cls   = layers.Dense(n_horizons, dtype='float32', name='cls_logits')(h)
    out_cls = layers.Activation('sigmoid', dtype='float32', name='classification_out')(h_cls)

    model = Model(
        inputs  = [inp_price, inp_market, inp_volume, inp_ticker, inp_sector],
        outputs = [out_reg, out_cls],
        name    = 'CNN_BiLSTM_Transformer_v7',
    )

    # ── Horizon-weighted custom losses ────────────────────────────────────────
    hw = tf.constant(HORIZON_WEIGHTS, dtype=tf.float32)

    def regression_loss(y_true, y_pred):
        abs_err = tf.abs(y_true - y_pred)
        huber_h = tf.where(abs_err <= 0.01,
                           0.5 * tf.square(abs_err),
                           0.01 * (abs_err - 0.005))
        return tf.reduce_mean(huber_h * hw)

    def classification_loss(y_true, y_pred):
        bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
        return tf.reduce_mean(bce)

    model.compile(
        optimizer    = Adam(learning_rate=lr, clipnorm=1.0),
        loss         = {
            'regression_out'    : regression_loss,
            'classification_out': classification_loss,
        },
        loss_weights = {
            'regression_out'    : 0.99,
            'classification_out': 0.01,
        },
        metrics      = {
            'regression_out'    : ['mae'],
            'classification_out': ['accuracy'],
        },
    )
    return model
