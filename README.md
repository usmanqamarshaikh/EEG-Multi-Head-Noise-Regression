# Multi-head noise regression for single-channel EEG

Code + weights for:

**Multi-head noise regression for single-channel EEG: estimating ocular and muscle contamination to guide artifact removal**

The model predicts **EOG** and **EMG** noise-to-signal ratio (**NSR**, in **dB**) from **2 s** single-channel EEG windows.

## Contents
- `scripts/infer.py`: inference CLI (predict NSR for an input matrix of windows)
- `scripts/train_all_models.py`: training runner (multiple model families)
- `weights/best_tcn_run9.keras`: trained dilated TCN checkpoint (Keras)

## Install
```bash
pip install -r requirements.txt
```

## Quickstart (inference)
Prepare `Y` with shape **[Nwin x 250]** (2 s @ 125 Hz). Supported:
- `.mat` (MATLAB v7.3 / HDF5) with dataset `Y`
- `.npy`, `.npz` (key `Y`), `.csv`

Run:
```bash
python scripts/infer.py --input path/to/windows.mat --key Y --out outputs/preds.npz
```

Outputs:
- `oc_db` (EOG NSR, dB)
- `emg_db` (EMG NSR, dB)
- plus any available metadata from the input `.mat` (e.g., `ch_idx`, `t_center_s`)

## Training
Training expects a MATLAB v7.3 `.mat` dataset with groups `train/val/test`:
- `Y`: windows [N x T]
- `Z`: targets [N x 2] in dB (`[oc_db, emg_db]`)
- optional `F`: features [N x D] for Feature-MLP

Example:
```bash
python scripts/train_all_models.py --mat noise_regression_dataset.mat --epochs 60 --batch 256 --center_input
```

Outputs go to `exp_runs/<timestamp>/`.

## License
MIT (see `LICENSE`).
