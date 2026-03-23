"""Small NumPy helpers (MAE/R2/calibration/latency)."""

from __future__ import annotations
import numpy as np
import time


def r2_np(y_true, y_pred) -> float:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2) + 1e-12
    return float(1.0 - ss_res/ss_tot)


def mae_np(y_true, y_pred) -> float:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    return float(np.mean(np.abs(y_true - y_pred)))


def linear_calibrate(y_true: np.ndarray, y_pred: np.ndarray):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    A = np.vstack([y_pred, np.ones_like(y_pred)]).T
    w, b = np.linalg.lstsq(A, y_true, rcond=None)[0]
    return float(w), float(b)


def measure_latency_ms_per_sample(predict_fn, sample: np.ndarray, batch_size: int, reps: int = 50) -> float:
    predict_fn(sample, batch_size=batch_size, verbose=0)
    t0 = time.perf_counter()
    for _ in range(reps):
        predict_fn(sample, batch_size=batch_size, verbose=0)
    t1 = time.perf_counter()
    tot = (t1 - t0)
    B = sample.shape[0]
    return 1000.0 * tot / (reps * B)
