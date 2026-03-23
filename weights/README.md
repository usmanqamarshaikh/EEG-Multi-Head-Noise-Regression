# Weights

- `best_tcn_run9.keras`: best-performing dilated TCN checkpoint (Keras).
- Input: 2 s @ 125 Hz, per-window mean-center + z-score, shape `(N, 250, 1)`.
- Output keys: `oc_out`, `emg_out` (NSR in dB).

Recommended: store weights via Git LFS or attach as a GitHub Release asset.
