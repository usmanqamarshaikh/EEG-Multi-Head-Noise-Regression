"""Train + evaluate multiple model families on the MATLAB NSR dataset."""

from __future__ import annotations
import argparse, os, time, json, csv
import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.data_tf import load_mat_dataset, make_wave_ds, make_feat_ds, standardize_features
from src.models_tf import build_feature_mlp, build_conv1d, build_stft, build_bigru, build_tcn
from src.utils_tf import r2_np, mae_np, linear_calibrate, measure_latency_ms_per_sample


def compile_model(model: keras.Model, lr: float, delta_huber: float, head_weights: dict):
    losses = {
        'oc_out': keras.losses.Huber(delta=delta_huber),
        'emg_out': keras.losses.Huber(delta=delta_huber),
    }
    metrics = {
        'oc_out': [keras.metrics.MeanAbsoluteError(name='mae')],
        'emg_out': [keras.metrics.MeanAbsoluteError(name='mae')],
    }
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss=losses,
        loss_weights=head_weights,
        metrics=metrics,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mat', required=True, help='Path to MATLAB v7.3 dataset .mat')
    ap.add_argument('--out_root', default='exp_runs', help='Output directory root')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--delta_huber', type=float, default=1.0)
    ap.add_argument('--center_input', action='store_true')
    ap.add_argument('--w_absent', type=float, default=0.10)
    ap.add_argument('--oc_weight', type=float, default=1.2)
    ap.add_argument('--emg_weight', type=float, default=1.0)
    ap.add_argument('--models', default='feature_mlp,conv1d,stft,bigru,tcn')
    ap.add_argument('--seeds', default='101,202,303,404,505,606,707,808,909,1001')
    args = ap.parse_args()

    for g in tf.config.list_physical_devices('GPU'):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass

    (Y_tr, Z_tr, F_tr), (Y_va, Z_va, F_va), (Y_te, Z_te, F_te), meta = load_mat_dataset(args.mat)
    T = Y_tr.shape[1]
    floor_db = meta['floor_db']

    stamp = time.strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join(args.out_root, stamp)
    os.makedirs(run_dir, exist_ok=True)

    train_wave = make_wave_ds(Y_tr, Z_tr, batch_size=args.batch, shuffle=True,
                              center_input=args.center_input, w_absent=args.w_absent, floor_db=floor_db)
    val_wave   = make_wave_ds(Y_va, Z_va, batch_size=args.batch, shuffle=False,
                              center_input=args.center_input, w_absent=args.w_absent, floor_db=floor_db)
    test_wave  = make_wave_ds(Y_te, Z_te, batch_size=args.batch, shuffle=False,
                              center_input=args.center_input, w_absent=args.w_absent, floor_db=floor_db)

    feat_available = (F_tr is not None)
    if feat_available:
        F_tr_z, F_va_z, F_te_z, mu, sig = standardize_features(F_tr, F_va, F_te)
        train_feat = make_feat_ds(F_tr_z, Z_tr, batch_size=args.batch, shuffle=True,
                                  w_absent=args.w_absent, floor_db=floor_db)
        val_feat   = make_feat_ds(F_va_z, Z_va, batch_size=args.batch, shuffle=False,
                                  w_absent=args.w_absent, floor_db=floor_db)
        test_feat  = make_feat_ds(F_te_z, Z_te, batch_size=args.batch, shuffle=False,
                                  w_absent=args.w_absent, floor_db=floor_db)

    model_keys = [m.strip() for m in args.models.split(',') if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
    head_weights = {'oc_out': float(args.oc_weight), 'emg_out': float(args.emg_weight)}

    def build_model(key: str):
        if key == 'feature_mlp':
            return build_feature_mlp(F_tr.shape[1]) if feat_available else None
        if key == 'conv1d':
            return build_conv1d(T)
        if key == 'stft':
            return build_stft(T)
        if key == 'bigru':
            return build_bigru(T)
        if key == 'tcn':
            return build_tcn(T)
        raise ValueError(f'Unknown model: {key}')

    rows = []

    for run_idx, seed in enumerate(seeds):
        np.random.seed(seed)
        tf.random.set_seed(seed)

        for key in model_keys:
            model = build_model(key)
            if model is None:
                print(f'[SKIP] {key} (features not present)')
                continue

            if key == 'feature_mlp':
                train_ds, val_ds, test_ds = train_feat, val_feat, test_feat
                sample = np.random.randn(args.batch, F_tr.shape[1]).astype('float32')
            else:
                train_ds, val_ds, test_ds = train_wave, val_wave, test_wave
                sample = np.random.randn(args.batch, T, 1).astype('float32')

            compile_model(model, lr=args.lr, delta_huber=args.delta_huber, head_weights=head_weights)

            ckpt_path = os.path.join(run_dir, f'best_{key}_run{run_idx}.keras')
            callbacks = [
                keras.callbacks.ModelCheckpoint(ckpt_path, monitor='val_loss', save_best_only=True, verbose=0),
                keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=0),
                keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6, verbose=0),
            ]

            model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks, verbose=1)

            res = model.evaluate(test_ds, return_dict=True, verbose=0)
            preds_va = model.predict(val_ds, verbose=0)
            preds_te = model.predict(test_ds, verbose=0)

            pred_oc_va, pred_emg_va = preds_va['oc_out'].ravel(), preds_va['emg_out'].ravel()
            pred_oc_te, pred_emg_te = preds_te['oc_out'].ravel(), preds_te['emg_out'].ravel()

            w_oc, b_oc = linear_calibrate(Z_va[:,0], pred_oc_va)
            w_emg, b_emg = linear_calibrate(Z_va[:,1], pred_emg_va)
            pred_oc_te_cal = w_oc*pred_oc_te + b_oc
            pred_emg_te_cal = w_emg*pred_emg_te + b_emg

            ms_per_sample = measure_latency_ms_per_sample(model.predict, sample, batch_size=args.batch, reps=50)

            row = dict(
                run=run_idx,
                seed=seed,
                model=key,
                params=int(model.count_params()),
                ms_per_sample=float(ms_per_sample),
                test_loss=float(res['loss']),
                oc_mae_raw=mae_np(Z_te[:,0], pred_oc_te),
                emg_mae_raw=mae_np(Z_te[:,1], pred_emg_te),
                oc_r2_raw=r2_np(Z_te[:,0], pred_oc_te),
                emg_r2_raw=r2_np(Z_te[:,1], pred_emg_te),
                oc_mae_cal=mae_np(Z_te[:,0], pred_oc_te_cal),
                emg_mae_cal=mae_np(Z_te[:,1], pred_emg_te_cal),
                oc_r2_cal=r2_np(Z_te[:,0], pred_oc_te_cal),
                emg_r2_cal=r2_np(Z_te[:,1], pred_emg_te_cal),
                **meta,
            )
            rows.append(row)

            np.savez_compressed(
                os.path.join(run_dir, f'preds_{key}_run{run_idx}.npz'),
                pred_oc_raw=pred_oc_te,
                pred_emg_raw=pred_emg_te,
                pred_oc_cal=pred_oc_te_cal,
                pred_emg_cal=pred_emg_te_cal,
                true_oc=Z_te[:,0],
                true_emg=Z_te[:,1],
                w_oc=w_oc, b_oc=b_oc, w_emg=w_emg, b_emg=b_emg,
                seed=seed, model=key, params=int(model.count_params()),
                **meta,
            )

    # Save run table
    summary_csv = os.path.join(run_dir, 'summary_runs.csv')
    fields = sorted({k for r in rows for k in r.keys()})
    with open(summary_csv, 'w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print('Done. Outputs in:', run_dir)


if __name__ == '__main__':
    main()
