"""
Experiment Runner — Multihead Noise Load (OC & EMG) across 5 model families

Families:
  1) Feature MLP (18-D features from extractFeatures2, Fs_ref=125 Hz)
  2) Conv1D (waveform)
  3) Conv1D + STFT (log-magnitude, 64/16)
  4) Conv1D + BiGRU
  5) Dilated TCN (d=[1,2,4,8,16,32], k=5)

Design:
  • Same dataset (125 Hz, 2 s), same loss (Huber), same presence-aware weights.
  • N_RUNS independent seeds; each run saves predictions + metrics per model.
  • Optional val-based linear calibration per head; both raw and calibrated saved.
  • Records params and a simple inference latency (ms/sample) on test.

Outputs (created in ./exp_runs/<stamp>/):
  - preds_<model>_run<r>.npz         (raw+cal preds, truths, config)
  - summary_runs.csv                 (per-run metrics table)
  - summary_agg.csv                  (mean ± std per model)

Usage:
  python ExperimentRunner_NoiseLoad_AllModels.py
(edit CONFIG below to change paths or N_RUNS)
"""

import os, time, json, csv, math, itertools
import h5py, numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as L

# ===================== CONFIG =====================
MAT_PATH     = "noise_regression_dataset.mat"  # built by MATLAB 125 Hz script
OUT_ROOT     = "exp_runs"
N_RUNS       = 10
EPOCHS       = 60
BATCH_SIZE   = 256
LR           = 1e-3
DELTA_HUBER  = 1.0
CENTER_INPUT = True
W_ABSENT     = 0.10                              # weight for absent-artifact samples
HEAD_WEIGHTS = {"oc_out": 1.2, "emg_out": 1.0}
STFT_PARAMS  = dict(frame_length=64, frame_step=16, fft_length=64)
MODELS       = ["feature_mlp", "conv1d", "stft", "bigru", "tcn"]
SEEDS        = [101,202,303,404,505,606,707,808,909,1001]

# ===================== GPU (safe memory growth) =====================
for g in tf.config.list_physical_devices('GPU'):
    try:
        tf.config.experimental.set_memory_growth(g, True)
    except Exception:
        pass

# ===================== IO utils =====================
STAMP = time.strftime("%Y%m%d_%H%M%S")
RUN_DIR = os.path.join(OUT_ROOT, STAMP)
os.makedirs(RUN_DIR, exist_ok=True)

# ===================== Load MATLAB v7.3 =====================

def _read(group, name):
    arr = np.array(group[name])
    if arr.ndim == 2 and arr.shape[0] < arr.shape[1]:
        arr = arr.T
    return arr

with h5py.File(MAT_PATH, 'r') as f:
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

print(f"Loaded: train Y{Y_tr.shape} Z{Z_tr.shape}; val Y{Y_va.shape}; test Y{Y_te.shape}")
print(f"Features present? {'yes' if F_tr is not None else 'no'}; Fs_ref={Fs_ref} Hz, range=[{zmin},{zmax}] dB")
T = Y_tr.shape[1]

# ===================== tf.data builders =====================
FLOOR_DB_TF = tf.constant(float(floor_db), tf.float32)

# waveform pipeline

def _pp_wave(y, z):
    y = tf.cast(y, tf.float32)
    z = tf.cast(z, tf.float32)  # (2,)
    if CENTER_INPUT:
        y = y - tf.reduce_mean(y)
    y = y / (tf.math.reduce_std(y) + 1e-6)
    y = tf.expand_dims(y, -1)  # (T,1)

    present_oc  = tf.cast(z[0] > FLOOR_DB_TF + 1e-6, tf.float32)
    present_emg = tf.cast(z[1] > FLOOR_DB_TF + 1e-6, tf.float32)
    w_oc  = present_oc  + W_ABSENT*(1. - present_oc)
    w_emg = present_emg + W_ABSENT*(1. - present_emg)
    return y, {"oc_out": z[0], "emg_out": z[1]}, {"oc_out": w_oc, "emg_out": w_emg}


def make_wave_ds(Y, Z, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((Y, Z))
    if shuffle:
        ds = ds.shuffle(20000, reshuffle_each_iteration=True)
    ds = ds.map(_pp_wave, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds

# feature pipeline (standardize with train stats)
if F_tr is not None:
    MU = F_tr.mean(axis=0)
    SIG= F_tr.std(axis=0) + 1e-9
    F_tr_z = (F_tr - MU) / SIG
    F_va_z = (F_va - MU) / SIG
    F_te_z = (F_te - MU) / SIG

    def _pp_feat(f, z):
        f = tf.cast(f, tf.float32)
        z = tf.cast(z, tf.float32)
        present_oc  = tf.cast(z[0] > FLOOR_DB_TF + 1e-6, tf.float32)
        present_emg = tf.cast(z[1] > FLOOR_DB_TF + 1e-6, tf.float32)
        w_oc  = present_oc  + W_ABSENT*(1. - present_oc)
        w_emg = present_emg + W_ABSENT*(1. - present_emg)
        return f, {"oc_out": z[0], "emg_out": z[1]}, {"oc_out": w_oc, "emg_out": w_emg}

    def make_feat_ds(F, Z, shuffle=False):
        ds = tf.data.Dataset.from_tensor_slices((F, Z))
        if shuffle:
            ds = ds.shuffle(20000, reshuffle_each_iteration=True)
        ds = ds.map(_pp_feat, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
        return ds
else:
    MU = SIG = None

train_wave = make_wave_ds(Y_tr, Z_tr, shuffle=True)
val_wave   = make_wave_ds(Y_va, Z_va)
test_wave  = make_wave_ds(Y_te, Z_te)

if F_tr is not None:
    train_feat = make_feat_ds(F_tr_z, Z_tr, shuffle=True)
    val_feat   = make_feat_ds(F_va_z, Z_va)
    test_feat  = make_feat_ds(F_te_z, Z_te)

# ===================== Model builders =====================

def build_feature_mlp(D):
    inp = L.Input(shape=(D,), name='feat')
    x = L.Dense(128, activation='gelu')(inp)
    x = L.Dropout(0.2)(x)
    x = L.Dense(128, activation='gelu')(x)
    oc  = L.Dense(1, name='oc_out')(x)
    emg = L.Dense(1, name='emg_out')(x)
    return keras.Model(inp, {"oc_out": oc, "emg_out": emg}, name='FeatMLP')


def build_conv1d(T):
    inp = L.Input(shape=(T,1), name='eeg')
    x = L.Conv1D(16, 11, padding='same', activation='gelu')(inp)
    x = L.Conv1D(32, 5,  strides=2,  padding='same', activation='gelu')(x)
    x = L.Conv1D(32, 5,  padding='same', activation='gelu')(x)
    x = L.GlobalAveragePooling1D()(x)
    h = L.Dense(96, activation='gelu')(x)
    h = L.Dropout(0.2)(h)
    oc  = L.Dense(1, name='oc_out')(h)
    emg = L.Dense(1, name='emg_out')(h)
    return keras.Model(inp, {"oc_out": oc, "emg_out": emg}, name='Conv1D')


def build_stft(T):
    inp = L.Input(shape=(T,1), name='eeg')
    # time branch
    t = L.Conv1D(16, 11, padding='same', activation='gelu')(inp)
    t = L.Conv1D(32, 5,  strides=2,  padding='same', activation='gelu')(t)
    t = L.Conv1D(32, 5,  padding='same', activation='gelu')(t)
    t = L.GlobalAveragePooling1D()(t)
    # spectral branch (log-mag)
    def stft_logmag(x):
        x = tf.squeeze(x, axis=-1)
        spec = tf.signal.stft(x, **STFT_PARAMS, window_fn=tf.signal.hann_window, pad_end=True)
        return tf.math.log1p(tf.abs(spec))
    S = L.Lambda(stft_logmag)(inp)
    S = L.Lambda(lambda u: tf.expand_dims(u, -1))(S)
    s = L.Conv2D(16, (3,3), padding='same', activation='gelu')(S)
    s = L.Conv2D(16, (3,3), strides=(2,2), padding='same', activation='gelu')(s)
    s = L.LayerNormalization(axis=-1)(s)
    s = L.GlobalAveragePooling2D()(s)
    # fuse
    f = L.Concatenate()([t, s])
    f = L.Dense(96, activation='gelu')(f)
    f = L.Dropout(0.2)(f)
    oc  = L.Dense(1, name='oc_out')(f)
    emg = L.Dense(1, name='emg_out')(f)
    return keras.Model(inp, {"oc_out": oc, "emg_out": emg}, name='STFT')


def build_bigru(T):
    inp = L.Input(shape=(T,1), name='eeg')
    x = L.Conv1D(16, 11, padding='same', activation='gelu')(inp)
    x = L.Conv1D(32, 5,  padding='same', activation='gelu')(x)
    x = L.Dropout(0.1)(x)
    x = L.Bidirectional(L.GRU(32, return_sequences=False))(x)
    h = L.Dense(64, activation='gelu')(x)
    h = L.Dropout(0.2)(h)
    oc  = L.Dense(1, name='oc_out')(h)
    emg = L.Dense(1, name='emg_out')(h)
    return keras.Model(inp, {"oc_out": oc, "emg_out": emg}, name='BiGRU')


def tcn_block(x, filters, kernel, dilation, name):
    y = L.Conv1D(filters, kernel, padding='same', dilation_rate=dilation,
                 activation=None, name=f'{name}_conv')(x)
    y = L.LayerNormalization(name=f'{name}_ln')(y)
    y = L.Activation('gelu', name=f'{name}_act')(y)
    y = L.SpatialDropout1D(0.1, name=f'{name}_drop')(y)
    if x.shape[-1] != filters:
        x = L.Conv1D(filters, 1, padding='same', name=f'{name}_proj')(x)
    return L.Add(name=f'{name}_add')([x, y])


def build_tcn(T):
    inp = L.Input(shape=(T,1), name='eeg')
    x = L.Conv1D(32, 5, padding='same', activation='gelu', name='stem')(inp)
    for d in [1,2,4,8,16,32]:
        x = tcn_block(x, 32, 5, d, name=f'tcn_d{d}')
    x = L.Conv1D(64, 3, padding='same', activation='gelu')(x)
    x = L.GlobalAveragePooling1D()(x)
    h = L.Dense(96, activation='gelu')(x)
    h = L.Dropout(0.2)(h)
    oc  = L.Dense(1, name='oc_out')(h)
    emg = L.Dense(1, name='emg_out')(h)
    return keras.Model(inp, {"oc_out": oc, "emg_out": emg}, name='TCN')

# registry
BUILDERS = {
    "feature_mlp": lambda: build_feature_mlp(F_tr.shape[1]) if F_tr is not None else None,
    "conv1d":      lambda: build_conv1d(T),
    "stft":        lambda: build_stft(T),
    "bigru":       lambda: build_bigru(T),
    "tcn":         lambda: build_tcn(T),
}

# ===================== Training / Eval helpers =====================

def compile_model(m):
    losses = {"oc_out": keras.losses.Huber(delta=DELTA_HUBER),
              "emg_out": keras.losses.Huber(delta=DELTA_HUBER)}
    metrics= {"oc_out": [keras.metrics.MeanAbsoluteError(name='mae')],
              "emg_out": [keras.metrics.MeanAbsoluteError(name='mae')]}
    opt = keras.optimizers.Adam(LR)
    m.compile(optimizer=opt, loss=losses, loss_weights=HEAD_WEIGHTS, metrics=metrics)


def linear_calibrate(y_true, y_pred):
    A = np.vstack([y_pred, np.ones_like(y_pred)]).T
    w, b = np.linalg.lstsq(A, y_true, rcond=None)[0]
    return float(w), float(b)


def r2_np(a,b):
    a, b = np.asarray(a), np.asarray(b)
    ss_res = np.sum((a-b)**2)
    ss_tot = np.sum((a-np.mean(a))**2) + 1e-12
    return float(1 - ss_res/ss_tot)


def mae_np(a,b):
    return float(np.mean(np.abs(np.asarray(a)-np.asarray(b))))


def present_mask(Z, head):
    idx = 0 if head == 'oc' else 1
    return Z[:,idx] > (floor_db + 1e-6)


def measure_latency(model, sample_shape, reps=50):
    # Create a dummy batch of size BATCH_SIZE
    x = np.random.randn(BATCH_SIZE, *sample_shape).astype('float32')
    # Warmup
    model.predict(x, verbose=0)
    t0 = time.perf_counter()
    for _ in range(reps):
        model.predict(x, verbose=0)
    t1 = time.perf_counter()
    tot = (t1 - t0)
    ms_per_sample = 1000.0 * tot / (reps * BATCH_SIZE)
    return ms_per_sample

# ===================== Run experiments =====================
rows = []

for run_idx in range(N_RUNS):
    seed = SEEDS[run_idx % len(SEEDS)]
    np.random.seed(seed)
    tf.random.set_seed(seed)

    for model_key in MODELS:
        if model_key == 'feature_mlp' and F_tr is None:
            print("[SKIP] Features not found in .mat, skipping Feature MLP")
            continue

        print(f"\n==== Run {run_idx+1}/{N_RUNS} — {model_key} (seed={seed}) ====")

        # Build datasets per family
        if model_key == 'feature_mlp':
            train_ds, val_ds, test_ds = train_feat, val_feat, test_feat
            sample_shape = (F_tr_z.shape[1],)
        else:
            train_ds, val_ds, test_ds = train_wave, val_wave, test_wave
            sample_shape = (T,1)

        # Build and compile model
        model = BUILDERS[model_key]()
        if model is None:
            print(f"[SKIP] Builder returned None for {model_key}")
            continue
        compile_model(model)

        # Train
        ckpt_path = os.path.join(RUN_DIR, f"best_{model_key}_run{run_idx}.keras")
        ckpt = keras.callbacks.ModelCheckpoint(
            ckpt_path, monitor='val_loss', save_best_only=True, verbose=1
        )
        es   = keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=10, restore_best_weights=True, verbose=1
        )
        rlr  = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6, verbose=1
        )
        hist = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=EPOCHS,
            callbacks=[ckpt, es, rlr],
            verbose=1
        )

        # Evaluate
        res = model.evaluate(test_ds, return_dict=True, verbose=0)

        # Predict on VAL/TEST for calibration and metrics
        preds_va = model.predict(val_ds, verbose=0)
        preds_te = model.predict(test_ds, verbose=0)
        pred_oc_va, pred_emg_va = preds_va['oc_out'].ravel(), preds_va['emg_out'].ravel()
        pred_oc_te, pred_emg_te = preds_te['oc_out'].ravel(), preds_te['emg_out'].ravel()

        # Linear calibration from VAL
        w_oc, b_oc   = linear_calibrate(Z_va[:,0], pred_oc_va)
        w_emg, b_emg = linear_calibrate(Z_va[:,1], pred_emg_va)
        pred_oc_te_cal  = w_oc*pred_oc_te  + b_oc
        pred_emg_te_cal = w_emg*pred_emg_te + b_emg

        # Metrics (raw & calibrated)
        m_row = {
            'run': run_idx,
            'model': model_key,
            'seed': seed,
            'params': int(model.count_params()),
            'ms_per_sample': measure_latency(model, sample_shape),
            'test_loss': float(res['loss']),
            'oc_mae_raw': mae_np(Z_te[:,0], pred_oc_te),
            'emg_mae_raw': mae_np(Z_te[:,1], pred_emg_te),
            'oc_r2_raw': r2_np(Z_te[:,0], pred_oc_te),
            'emg_r2_raw': r2_np(Z_te[:,1], pred_emg_te),
            'oc_mae_cal': mae_np(Z_te[:,0], pred_oc_te_cal),
            'emg_mae_cal': mae_np(Z_te[:,1], pred_emg_te_cal),
            'oc_r2_cal': r2_np(Z_te[:,0], pred_oc_te_cal),
            'emg_r2_cal': r2_np(Z_te[:,1], pred_emg_te_cal),
            # dataset metadata for bookkeeping
            'zmin': zmin,
            'zmax': zmax,
            'floor_db': floor_db,
            'Fs_ref': Fs_ref,
            'mat_path': MAT_PATH,
        }

        # present-only metrics
        pm_oc  = present_mask(Z_te, 'oc')
        pm_emg = present_mask(Z_te, 'emg')
        if pm_oc.any():
            m_row['oc_mae_present_raw'] = mae_np(Z_te[pm_oc,0],  pred_oc_te[pm_oc])
            m_row['oc_mae_present_cal'] = mae_np(Z_te[pm_oc,0],  pred_oc_te_cal[pm_oc])
        if pm_emg.any():
            m_row['emg_mae_present_raw'] = mae_np(Z_te[pm_emg,1], pred_emg_te[pm_emg])
            m_row['emg_mae_present_cal'] = mae_np(Z_te[pm_emg,1], pred_emg_te_cal[pm_emg])

        rows.append(m_row)

        # Save predictions for later analysis
        np.savez_compressed(
            os.path.join(RUN_DIR, f"preds_{model_key}_run{run_idx}.npz"),
            pred_oc_raw=pred_oc_te,
            pred_emg_raw=pred_emg_te,
            pred_oc_cal=pred_oc_te_cal,
            pred_emg_cal=pred_emg_te_cal,
            true_oc=Z_te[:,0],
            true_emg=Z_te[:,1],
            zmin=zmin,
            zmax=zmax,
            floor_db=floor_db,
            Fs_ref=Fs_ref,
            w_oc=w_oc,
            b_oc=b_oc,
            w_emg=w_emg,
            b_emg=b_emg,
            seed=seed,
            model=model_key,
            params=int(model.count_params())
        )

# ===================== Save summaries =====================

# Per-run table (union of all keys so nothing is dropped)
summary_path = os.path.join(RUN_DIR, 'summary_runs.csv')
all_fields = sorted({k for r in rows for k in r.keys()})
with open(summary_path, 'w', newline='') as fp:
    writer = csv.DictWriter(fp, fieldnames=all_fields)
    writer.writeheader()
    writer.writerows(rows)
print(f"Saved per-run summary: {summary_path}")

# Aggregated by model (mean ± std)
agg_rows = []
for model_key in MODELS:
    r = [x for x in rows if x['model'] == model_key]
    if not r:
        continue

    m = {'model': model_key, 'n_runs': len(r)}

    def mean_std_from_vals(vals):
        vals = np.array(vals, dtype=float)
        if vals.size == 0:
            return None, None
        mu = float(vals.mean())
        sd = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
        return mu, sd

    metric_keys = [
        'params',
        'ms_per_sample',
        'test_loss',
        'oc_mae_raw', 'emg_mae_raw',
        'oc_r2_raw',  'emg_r2_raw',
        'oc_mae_cal', 'emg_mae_cal',
        'oc_r2_cal',  'emg_r2_cal',
        'oc_mae_present_raw', 'emg_mae_present_raw',
        'oc_mae_present_cal', 'emg_mae_present_cal',
    ]

    for k in metric_keys:
        vals = [x[k] for x in r if k in x]
        mu, sd = mean_std_from_vals(vals)
        if mu is None:
            continue
        m[f'{k}_mean'] = mu
        m[f'{k}_std']  = sd

    agg_rows.append(m)

agg_path = os.path.join(RUN_DIR, 'summary_agg.csv')
with open(agg_path, 'w', newline='') as fp:
    all_fields_agg = sorted(set(itertools.chain.from_iterable([x.keys() for x in agg_rows])))
    writer = csv.DictWriter(fp, fieldnames=all_fields_agg)
    writer.writeheader()
    writer.writerows(agg_rows)
print(f"Saved aggregate summary: {agg_path}")

# Also save JSON for convenience
with open(os.path.join(RUN_DIR, 'summary_runs.jsonl'), 'w') as fp:
    for r in rows:
        fp.write(json.dumps(r) + "\n")

with open(os.path.join(RUN_DIR, 'summary_agg.json'), 'w') as fp:
    json.dump(agg_rows, fp, indent=2)

print("Done.")
