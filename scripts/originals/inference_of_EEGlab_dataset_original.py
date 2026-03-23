# run_tcn_on_eeglab_windows.py
import numpy as np, h5py, tensorflow as tf
from tensorflow import keras

MAT_IN   = "eeglab_windows_for_tcn.mat"   # from MATLAB step
MODEL    = "best_tcn_run9.keras"               # your trained Dilated TCN
MAT_OUT  = "tcn_preds_eeglab.mat"

def read_mat(path):
    with h5py.File(path,'r') as f:
        def arr(name):
            A = np.array(f[name])
            # MATLAB saves row-major NxT; h5py reads T x N → transpose if so
            return A.T if A.ndim==2 else A
        Y            = arr('Y').astype('float32')          # [Nwin x T]
        ch_idx       = np.array(f['ch_idx']).squeeze().astype(np.int32)
        t_center_s   = np.array(f['t_center_s']).squeeze().astype('float32')
        fs_ref       = float(np.array(f['fs_ref']))
        win_s        = float(np.array(f['win_s']))
        hop_s        = float(np.array(f['hop_s']))
    return Y, ch_idx, t_center_s, fs_ref, win_s, hop_s

Y, ch_idx, t_center_s, fs_ref, win_s, hop_s = read_mat(MAT_IN)

# Per-window normalization (same as training): center + zscore
X = Y - Y.mean(axis=1, keepdims=True)
X = X / (Y.std(axis=1, keepdims=True) + 1e-6)
X = np.expand_dims(X, -1)   # [Nwin, T, 1]

print(f"Windows: {X.shape}, fs_ref={fs_ref} Hz")
model = keras.models.load_model(MODEL, compile=False)
preds = model.predict(X, batch_size=1024, verbose=1)
# Model returns dict with 'oc_out' and 'emg_out'
oc_db  = preds['oc_out'].ravel().astype('float32')
emg_db = preds['emg_out'].ravel().astype('float32')

# Save as .mat (via h5py, no SciPy required)
with h5py.File(MAT_OUT, 'w') as f:
    f.create_dataset('oc_db', data=oc_db)
    f.create_dataset('emg_db', data=emg_db)
    f.create_dataset('ch_idx', data=ch_idx)
    f.create_dataset('t_center_s', data=t_center_s)
    f.create_dataset('fs_ref', data=np.array(fs_ref))
    f.create_dataset('win_s', data=np.array(win_s))
    f.create_dataset('hop_s', data=np.array(hop_s))
print(f"Saved predictions → {MAT_OUT}")
# ===== Save as NPZ (compact, NumPy-native) =====
NPZ_OUT = "tcn_preds_on_clean_eeglab.npz"
np.savez_compressed(
    NPZ_OUT,
    oc_db=oc_db.astype(np.float32),
    emg_db=emg_db.astype(np.float32),
    ch_idx=ch_idx.astype(np.int32),
    t_center_s=t_center_s.astype(np.float32),
    fs_ref=np.float32(fs_ref),
    win_s=np.float32(win_s),
    hop_s=np.float32(hop_s),
    model="Dilated TCN",
    model_path=MODEL
)
print(f"Saved predictions → {NPZ_OUT}")
