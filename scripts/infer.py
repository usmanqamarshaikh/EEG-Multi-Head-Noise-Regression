"""
Inference CLI for the multi-head TCN noise regressor.

Predicts EOG and EMG NSR (dB) for 2-second EEG windows.

Supported inputs:
- .mat (MATLAB v7.3 / HDF5): expects dataset 'Y' shaped [Nwin x T] or [T x Nwin]
- .npy/.npz/.csv: expects array shaped [Nwin x T] (or in .npz under key 'Y')

Outputs:
- .npz (default) with oc_db, emg_db (+ optional metadata)
- Optional .mat (v7.3 HDF5) if --out_mat is provided
"""

from __future__ import annotations
import argparse, os
import numpy as np
import h5py
from scipy import io as sio
from tensorflow import keras


def _transpose_if_matlab(A: np.ndarray) -> np.ndarray:
    if A.ndim == 2 and A.shape[0] < A.shape[1]:
        return A.T
    return A


def load_windows(path: str, key: str = "Y") -> tuple[np.ndarray, dict]:
    meta: dict = {}
    ext = os.path.splitext(path)[1].lower()

    if ext == ".mat":
        # Try MATLAB v7.3 (HDF5)
        try:
            with h5py.File(path, "r") as f:
                Y = _transpose_if_matlab(np.array(f[key]))
                for k in ["ch_idx", "t_center_s", "fs_ref", "win_s", "hop_s"]:
                    if k in f:
                        meta[k] = np.array(f[k]).squeeze()
            return Y.astype(np.float32), meta
        except OSError:
            d = sio.loadmat(path)
            if key not in d:
                raise KeyError(f"Key '{key}' not found. Keys: {list(d.keys())[:20]}")
            Y = np.asarray(d[key])
            Y = Y.T if (Y.ndim == 2 and Y.shape[0] < Y.shape[1]) else Y
            return Y.astype(np.float32), meta

    if ext == ".npy":
        return np.load(path).astype(np.float32), meta

    if ext == ".npz":
        d = np.load(path)
        if key not in d:
            raise KeyError(f"Key '{key}' not found. Keys: {list(d.keys())}")
        return d[key].astype(np.float32), meta

    if ext == ".csv":
        return np.loadtxt(path, delimiter=",").astype(np.float32), meta

    raise ValueError(f"Unsupported extension: {ext}")


def preprocess(Y: np.ndarray) -> np.ndarray:
    if Y.ndim != 2:
        raise ValueError(f"Expected Y [N x T], got {Y.shape}")
    mu = Y.mean(axis=1, keepdims=True)
    sd = Y.std(axis=1, keepdims=True) + 1e-6
    X = (Y - mu) / sd
    return np.expand_dims(X, -1).astype(np.float32)


def save_npz(out_path: str, oc_db: np.ndarray, emg_db: np.ndarray, meta: dict):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = dict(oc_db=oc_db.astype(np.float32), emg_db=emg_db.astype(np.float32))
    for k, v in meta.items():
        payload[k] = np.asarray(v)
    np.savez_compressed(out_path, **payload)


def save_mat_hdf5(out_path: str, oc_db: np.ndarray, emg_db: np.ndarray, meta: dict):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with h5py.File(out_path, "w") as f:
        f.create_dataset("oc_db", data=oc_db.astype(np.float32))
        f.create_dataset("emg_db", data=emg_db.astype(np.float32))
        for k, v in meta.items():
            f.create_dataset(k, data=np.asarray(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Input windows file (.mat/.npy/.npz/.csv)")
    ap.add_argument("--key", default="Y", help="Key/dataset name for .mat/.npz (default: Y)")
    ap.add_argument("--model", default="weights/best_tcn_run9.keras", help="Path to .keras model")
    ap.add_argument("--batch", type=int, default=1024, help="Batch size")
    ap.add_argument("--out", default="outputs/preds.npz", help="Output .npz path")
    ap.add_argument("--out_mat", default=None, help="Optional output .mat (HDF5) path")
    args = ap.parse_args()

    Y, meta = load_windows(args.input, key=args.key)
    X = preprocess(Y)

    model = keras.models.load_model(args.model, compile=False)
    preds = model.predict(X, batch_size=args.batch, verbose=1)
    oc_db = np.asarray(preds["oc_out"]).ravel()
    emg_db = np.asarray(preds["emg_out"]).ravel()

    save_npz(args.out, oc_db, emg_db, meta)
    print(f"Saved predictions → {args.out}")
    if args.out_mat:
        save_mat_hdf5(args.out_mat, oc_db, emg_db, meta)
        print(f"Saved predictions → {args.out_mat}")


if __name__ == "__main__":
    main()
