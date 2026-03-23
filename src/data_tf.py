"""Data loading + tf.data pipelines for MATLAB v7.3 NSR dataset."""

from __future__ import annotations
import h5py
import numpy as np
import tensorflow as tf


def _read(group, name: str) -> np.ndarray:
    arr = np.array(group[name])
    if arr.ndim == 2 and arr.shape[0] < arr.shape[1]:
        arr = arr.T
    return arr


def load_mat_dataset(mat_path: str):
    with h5py.File(mat_path, 'r') as f:
        zmin     = float(np.array(f['zmin']))
        zmax     = float(np.array(f['zmax']))
        floor_db = float(np.array(f['floor_dB']))
        Fs_ref   = float(np.array(f['Fs_ref'])) if 'Fs_ref' in f else 125.0

        gtr, gva, gte = f['train'], f['val'], f['test']
        Y_tr, Z_tr = _read(gtr,'Y'), _read(gtr,'Z')
        Y_va, Z_va = _read(gva,'Y'), _read(gva,'Z')
        Y_te, Z_te = _read(gte,'Y'), _read(gte,'Z')

        F_tr = _read(gtr,'F') if 'F' in gtr.keys() else None
        F_va = _read(gva,'F') if 'F' in gva.keys() else None
        F_te = _read(gte,'F') if 'F' in gte.keys() else None

    meta = dict(zmin=zmin, zmax=zmax, floor_db=floor_db, Fs_ref=Fs_ref)
    return (Y_tr, Z_tr, F_tr), (Y_va, Z_va, F_va), (Y_te, Z_te, F_te), meta


def make_wave_ds(Y: np.ndarray, Z: np.ndarray, *, batch_size: int, shuffle: bool,
                 center_input: bool, w_absent: float, floor_db: float):
    floor_tf = tf.constant(float(floor_db), tf.float32)

    def _pp_wave(y, z):
        y = tf.cast(y, tf.float32)
        z = tf.cast(z, tf.float32)
        if center_input:
            y = y - tf.reduce_mean(y)
        y = y / (tf.math.reduce_std(y) + 1e-6)
        y = tf.expand_dims(y, -1)

        present_oc  = tf.cast(z[0] > floor_tf + 1e-6, tf.float32)
        present_emg = tf.cast(z[1] > floor_tf + 1e-6, tf.float32)
        w_oc  = present_oc  + w_absent*(1.0 - present_oc)
        w_emg = present_emg + w_absent*(1.0 - present_emg)
        return y, {'oc_out': z[0], 'emg_out': z[1]}, {'oc_out': w_oc, 'emg_out': w_emg}

    ds = tf.data.Dataset.from_tensor_slices((Y, Z))
    if shuffle:
        ds = ds.shuffle(20000, reshuffle_each_iteration=True)
    ds = ds.map(_pp_wave, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def standardize_features(F_tr: np.ndarray, F_va: np.ndarray, F_te: np.ndarray):
    mu = F_tr.mean(axis=0)
    sig = F_tr.std(axis=0) + 1e-9
    return (F_tr - mu)/sig, (F_va - mu)/sig, (F_te - mu)/sig, mu, sig


def make_feat_ds(F: np.ndarray, Z: np.ndarray, *, batch_size: int, shuffle: bool,
                 w_absent: float, floor_db: float):
    floor_tf = tf.constant(float(floor_db), tf.float32)

    def _pp_feat(f, z):
        f = tf.cast(f, tf.float32)
        z = tf.cast(z, tf.float32)
        present_oc  = tf.cast(z[0] > floor_tf + 1e-6, tf.float32)
        present_emg = tf.cast(z[1] > floor_tf + 1e-6, tf.float32)
        w_oc  = present_oc  + w_absent*(1.0 - present_oc)
        w_emg = present_emg + w_absent*(1.0 - present_emg)
        return f, {'oc_out': z[0], 'emg_out': z[1]}, {'oc_out': w_oc, 'emg_out': w_emg}

    ds = tf.data.Dataset.from_tensor_slices((F, Z))
    if shuffle:
        ds = ds.shuffle(20000, reshuffle_each_iteration=True)
    ds = ds.map(_pp_feat, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds
