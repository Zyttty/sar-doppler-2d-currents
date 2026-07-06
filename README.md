# Physics-Guided Uncertainty-Aware 2-D Ocean Current Inversion from SAR Doppler

This repository provides code and compact examples for a physics-guided,
uncertainty-aware inversion framework that reconstructs two-dimensional ocean
surface currents from quality-controlled SAR Doppler radial-current observations.

The upstream radial-current construction from Sentinel-1 ocean products is not
included. In the paper, that upstream step includes non-geophysical Doppler-bias
correction, sea-state Doppler correction, masking, and smoothing. Those
correction modules rely on independent Doppler correction models and
preprocessing code, so this repository starts from the corrected radial-current
field.

## What Is Included

- PyTorch model code for residual two-dimensional current inversion.
- Loss terms for HF supervision, SAR radial consistency, reliability weighting,
  residual regularization, and physics-guided constraints.
- Weighted evaluation metrics for vector and radial-current assessment.
- A synthetic demo that exercises the model and losses without using research data.
- Fig. 7 speed-regime visualization data and plotting script.
- Selected gridded strong-current case examples for visualization only.

## What Is Not Included

- Raw Sentinel-1 OCN/RVL files.
- OCN/RVL to CDOP-corrected radial-current preprocessing code.
- Full SAR/HF collocation tables.
- Full evaluation source tables.
- Aggregate metric CSV files.
- Trained research checkpoints.

See `MANIFEST.md` for the full release boundary.

## Installation

```bash
git clone https://github.com/Zyttty/sar-doppler-2d-currents.git
cd sar-doppler-2d-currents
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Quick Demo

Generate a synthetic example:

```bash
python scripts/make_synthetic_demo.py
```

Run one forward/loss pass:

```bash
python scripts/run_synthetic_demo.py
```

Reproduce the included visualization examples:

```bash
python scripts/plot_fig7_speed_regime.py
python scripts/plot_strong_current_cases.py
```

Outputs are written under `examples/*/figures/`.

## Model Weights

Trained checkpoints are not included in this source release. If a checkpoint is
released later, publish it as a separate release asset or archived artifact with
a short model card that states the training data sources, intended use, known
limitations, and redistribution terms.

## Input Tensor Convention

The model assumes that a corrected SAR Doppler radial-current field and its
radar-viewing geometry are already available. A minimal input sample contains:

- corrected radial current: `u_sar_radial`
- unit radial geometry: `range_x`, `range_y`
- optional background current: `u0`, `v0`
- optional reliability or uncertainty maps
- valid-ocean and quality masks
- optional HF-radar reference maps for training

See `docs/input_data_format.md` for the full suggested schema.

## Citation

If this repository is useful for your research, please cite the accompanying
manuscript.

```bibtex
@article{zhu2026_sar_doppler_2d_current,
  title = {Physics-Guided Uncertainty-Aware Inversion of Two-Dimensional Ocean Surface Currents from SAR Doppler Observations},
  author = {Zhu, Yuting and Wang, Yishan and Fan, Shengren and Hao, Tianxiang and Dong, Runmin and Li, Xiaofeng and Fu, Haohuan},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year = {2026}
}
```

## Data Notice

The included example gridded cases are reduced visualization examples intended
for reproducing qualitative figures and testing plotting utilities. Users should
observe the terms of the upstream data providers when adapting the examples.
