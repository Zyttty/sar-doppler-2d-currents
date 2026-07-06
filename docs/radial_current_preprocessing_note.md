# Radial-Current Preprocessing Boundary

The inversion framework in this repository assumes that a corrected SAR Doppler
radial-current field has already been constructed.

In the accompanying paper, the upstream radial-current construction follows the
general form:

```text
corrected radial current
  = Doppler-derived radial velocity
  - non-geophysical Doppler-bias term
  - sea-state Doppler term
```

followed by quality masking and analysis-scale smoothing. The exact upstream
implementation is not released here because it depends on independent Doppler
correction models and preprocessing code outside the main contribution of this
repository.

The public code therefore focuses on the downstream scientific contribution:

1. treating the corrected radial current as an uncertain observation;
2. projecting predicted two-dimensional currents back to radar radial space;
3. weighting radial consistency by reliability indicators;
4. learning a residual two-dimensional current correction;
5. applying physics-guided radial-transverse constraints.

Users may provide corrected radial currents from their own preprocessing chain,
including CDOP-type, DPDop-type, KaDOP-type, wave-augmented, or other validated
SAR Doppler correction models.
