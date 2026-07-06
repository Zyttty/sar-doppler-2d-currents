# Release Manifest

This package is intended for a public GitHub release accompanying the SAR
Doppler 2-D ocean-current inversion paper.

## Included

- `src/sar_doppler_2d/`: model, loss, and metric code for the inversion method.
- `scripts/make_synthetic_demo.py`: creates a synthetic SAR-radial/HF-supervision case.
- `scripts/run_synthetic_demo.py`: checks that model and loss terms run end to end.
- `scripts/plot_fig7_speed_regime.py`: regenerates the speed-regime summary figure
  from included display statistics.
- `scripts/plot_strong_current_cases.py`: regenerates selected strong-current
  visualization examples from gridded demo cases.
- `examples/synthetic_demo/`: generated synthetic example output.
- `examples/fig7_speed_regime/`: speed-regime display statistics.
- `examples/strong_current_cases/`: selected gridded visualization examples.
- `docs/`: data-format, upstream preprocessing boundary, and data-use notes.
- `checkpoints/MODEL_CARD_TEMPLATE.md`: documentation template for a later
  optional checkpoint release.

## Excluded

- Raw Sentinel-1 ocean product files.
- Upstream radial-current correction code from raw OCN/RVL to corrected SAR
  radial current.
- Full SAR/HF collocation tables.
- Full prediction tables.
- Aggregate metric CSV files.
- Full evaluation source tables.
- Trained research checkpoints.
- Local server, VPN, cluster, or private path information.

## Optional Extensions

1. Add final DOI or arXiv/preprint information once available.
2. Release trained checkpoints separately, with a model-card note describing
   training data, intended use, and limitations.
3. Add larger derived datasets through an external archive if redistribution
   terms permit.
