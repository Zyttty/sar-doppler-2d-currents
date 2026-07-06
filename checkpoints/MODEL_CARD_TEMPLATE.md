# Model Card Template

Use this template if a trained checkpoint is released later.

## Checkpoint

- File name:
- Code commit:
- Model family:
- Input channels:
- Output variables:

## Training Data

- SAR product period:
- Study regions:
- HF-radar source:
- Numerical-current products used:
- Upstream radial-current correction method:
- Train/validation/test split policy:

## Intended Use

This model is intended for research on SAR Doppler-based reconstruction of
two-dimensional ocean surface currents from corrected radial-current
observations and radar geometry.

## Limitations

- The checkpoint depends on the upstream corrected radial-current quality.
- The checkpoint should not be interpreted as a replacement for operational
  ocean-current products without independent validation.
- Performance outside the training regions, sea states, and acquisition
  geometries should be reassessed before use.

## Redistribution

Confirm that the checkpoint does not expose restricted data and that release is
consistent with coauthor, data-provider, and institutional requirements.
