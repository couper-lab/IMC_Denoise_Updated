# Runtime migration and relationship to upstream

This repository is a compatibility fork of
[PENGLU-WashU/IMC_Denoise](https://github.com/PENGLU-WashU/IMC_Denoise).
The original project defines and documents the DIMR and DeepSNiF scientific
methods. Please cite the original publication when using these methods.

The purpose of this fork is to maintain a reproducible runtime that can be used
by SpatialBiologyToolkit (SBT) on a Linux HPC system. It is not intended to
change the denoising algorithms or their defaults.

## Runtime lineage

| Generation | Python | TensorFlow/Keras | Purpose |
| --- | --- | --- | --- |
| Original upstream environment | 3.6 | TensorFlow 2.2, Keras 2.3 | Published reference implementation |
| Initial compatibility fork | 3.8 | TensorFlow/Keras 2.6 | Replace older standalone-Keras APIs |
| Current compatibility target | 3.10-3.11 | TensorFlow 2.15.1 and `tensorflow.keras` | Share a maintainable TensorFlow imaging runtime with other workflows |

Upstream now also contains standalone Keras 3 compatibility work. This fork
does not claim to supersede that work. It deliberately uses `tensorflow.keras`
from TensorFlow 2.15.1 because that is the TensorFlow generation selected for
the planned shared SBT imaging environment.

## Changes maintained by this fork

- Core and maintained script imports use `tensorflow.keras` consistently.
- Deprecated `Convolution2D`, `fit_generator`, `lr=`, mutable callback defaults,
  and TensorFlow 1 session configuration have been replaced.
- Python packaging is defined in `pyproject.toml`, including an explicit Python
  range and tested dependency generation.
- The Anscombe `.mat` resource is declared as package data so wheel and normal
  installations retain it.
- pandas, Matplotlib, and Jupyter are optional example/notebook dependencies;
  they are not imported by the core library.
- Current `tifffile` writing uses `tifffile.imwrite`.
- Focused tests cover checkpoint naming, package data, Anscombe transforms,
  DIMR shape/finite-value behaviour, network construction, and weight
  save/load round trips.

## Checkpoint format

New DeepSNiF training runs must write weight-only checkpoints named:

```text
weights_<channel>.weights.h5
weights_<channel>_range_val.npz
```

This matches the Keras distinction between a complete `.keras` model and an
HDF5 weight-only `.weights.h5` file. The DeepSNiF implementation rebuilds the
network and calls `load_weights()`, so weight-only checkpoints are the correct
format.

Legacy `.hdf5` and `.h5` weight-only files remain accepted when loading. A
`.keras` path is not treated as a weight file because it may represent a whole
model or, in older TensorFlow versions, a SavedModel directory. Existing
`.keras` artifacts from the TensorFlow 2.6 fork therefore require explicit
conversion or retraining before reuse. They must not simply be renamed.

## Dependency policy

The package metadata records the compatibility range used for development:

- Python 3.10-3.11
- TensorFlow 2.15.1
- NumPy 1.x
- SciPy 1.10-1.11
- scikit-learn 1.2-1.4
