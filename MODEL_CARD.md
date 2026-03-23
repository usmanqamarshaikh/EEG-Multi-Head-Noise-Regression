# Model Card — Multi-head Dilated TCN (EOG/EMG NSR)

## What it does
Predicts **ocular (EOG)** and **muscle (EMG)** noise-to-signal ratio (**NSR**, **dB**) from a **single-channel** EEG window.

## Intended use
Use the predicted NSR values as a **noise detector / control signal** to gate or scale downstream artifact reduction.

## Input
- 2 s windows at **125 Hz** (T=250 samples)
- Shape `(N, 250, 1)` float32 after preprocessing
- Preprocessing (as in training): per-window **mean-center** + **z-score**

## Output
- `oc_out`: predicted EOG NSR (dB)
- `emg_out`: predicted EMG NSR (dB)

## Training data (summary)
Semi-simulated mixtures derived from EEGdenoiseNet clean EEG and artifact exemplars.
Target NSR range: **−10..+10 dB**.

## Limitations
Performance can degrade under domain shifts (hardware, montage, filtering, populations).
