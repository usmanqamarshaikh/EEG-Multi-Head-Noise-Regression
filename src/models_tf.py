"""Keras/TensorFlow model builders for multi-head NSR regression."""

from __future__ import annotations
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as L


def build_feature_mlp(D: int) -> keras.Model:
    inp = L.Input(shape=(D,), name='feat')
    x = L.Dense(128, activation='gelu')(inp)
    x = L.Dropout(0.2)(x)
    x = L.Dense(128, activation='gelu')(x)
    oc  = L.Dense(1, name='oc_out')(x)
    emg = L.Dense(1, name='emg_out')(x)
    return keras.Model(inp, {'oc_out': oc, 'emg_out': emg}, name='FeatMLP')


def build_conv1d(T: int) -> keras.Model:
    inp = L.Input(shape=(T,1), name='eeg')
    x = L.Conv1D(16, 11, padding='same', activation='gelu')(inp)
    x = L.Conv1D(32, 5, strides=2, padding='same', activation='gelu')(x)
    x = L.Conv1D(32, 5, padding='same', activation='gelu')(x)
    x = L.GlobalAveragePooling1D()(x)
    h = L.Dense(96, activation='gelu')(x)
    h = L.Dropout(0.2)(h)
    oc  = L.Dense(1, name='oc_out')(h)
    emg = L.Dense(1, name='emg_out')(h)
    return keras.Model(inp, {'oc_out': oc, 'emg_out': emg}, name='Conv1D')


def build_stft(T: int, frame_length: int = 64, frame_step: int = 16, fft_length: int = 64) -> keras.Model:
    inp = L.Input(shape=(T,1), name='eeg')

    # time branch
    t = L.Conv1D(16, 11, padding='same', activation='gelu')(inp)
    t = L.Conv1D(32, 5, strides=2, padding='same', activation='gelu')(t)
    t = L.Conv1D(32, 5, padding='same', activation='gelu')(t)
    t = L.GlobalAveragePooling1D()(t)

    def stft_logmag(x):
        x = tf.squeeze(x, axis=-1)
        spec = tf.signal.stft(
            x,
            frame_length=frame_length,
            frame_step=frame_step,
            fft_length=fft_length,
            window_fn=tf.signal.hann_window,
            pad_end=True,
        )
        return tf.math.log1p(tf.abs(spec))

    S = L.Lambda(stft_logmag, name='stft_logmag')(inp)
    S = L.Lambda(lambda u: tf.expand_dims(u, -1), name='stft_expand')(S)

    s = L.Conv2D(16, (3,3), padding='same', activation='gelu')(S)
    s = L.Conv2D(16, (3,3), strides=(2,2), padding='same', activation='gelu')(s)
    s = L.LayerNormalization(axis=-1)(s)
    s = L.GlobalAveragePooling2D()(s)

    f = L.Concatenate()([t, s])
    f = L.Dense(96, activation='gelu')(f)
    f = L.Dropout(0.2)(f)
    oc  = L.Dense(1, name='oc_out')(f)
    emg = L.Dense(1, name='emg_out')(f)
    return keras.Model(inp, {'oc_out': oc, 'emg_out': emg}, name='STFT')


def build_bigru(T: int) -> keras.Model:
    inp = L.Input(shape=(T,1), name='eeg')
    x = L.Conv1D(16, 11, padding='same', activation='gelu')(inp)
    x = L.Conv1D(32, 5, padding='same', activation='gelu')(x)
    x = L.Dropout(0.1)(x)
    x = L.Bidirectional(L.GRU(32, return_sequences=False))(x)
    h = L.Dense(64, activation='gelu')(x)
    h = L.Dropout(0.2)(h)
    oc  = L.Dense(1, name='oc_out')(h)
    emg = L.Dense(1, name='emg_out')(h)
    return keras.Model(inp, {'oc_out': oc, 'emg_out': emg}, name='BiGRU')


def _tcn_block(x, filters: int, kernel: int, dilation: int, name: str):
    y = L.Conv1D(filters, kernel, padding='same', dilation_rate=dilation, activation=None, name=f'{name}_conv')(x)
    y = L.LayerNormalization(name=f'{name}_ln')(y)
    y = L.Activation('gelu', name=f'{name}_act')(y)
    y = L.SpatialDropout1D(0.1, name=f'{name}_drop')(y)
    if x.shape[-1] != filters:
        x = L.Conv1D(filters, 1, padding='same', name=f'{name}_proj')(x)
    return L.Add(name=f'{name}_add')([x, y])


def build_tcn(T: int, dilations=(1,2,4,8,16,32), kernel: int = 5) -> keras.Model:
    inp = L.Input(shape=(T,1), name='eeg')
    x = L.Conv1D(32, kernel, padding='same', activation='gelu', name='stem')(inp)
    for d in dilations:
        x = _tcn_block(x, 32, kernel, d, name=f'tcn_d{d}')
    x = L.Conv1D(64, 3, padding='same', activation='gelu')(x)
    x = L.GlobalAveragePooling1D()(x)
    h = L.Dense(96, activation='gelu')(x)
    h = L.Dropout(0.2)(h)
    oc  = L.Dense(1, name='oc_out')(h)
    emg = L.Dense(1, name='emg_out')(h)
    return keras.Model(inp, {'oc_out': oc, 'emg_out': emg}, name='TCN')
