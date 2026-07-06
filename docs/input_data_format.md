# Input Data Format

This repository starts from a quality-controlled SAR Doppler radial-current
observation. It does not implement the upstream correction from raw OCN/RVL to
corrected radial current.

## Minimal Gridded Variables

For one SAR product or one analysis tile, the following fields are recommended:

| Name | Shape | Unit | Description |
|---|---:|---|---|
| `lon` | `H, W` | degree | Longitude grid. |
| `lat` | `H, W` | degree | Latitude grid. |
| `u_sar_radial` | `H, W` | m s^-1 | Corrected SAR Doppler radial current. |
| `range_x` | `H, W` | unitless | Eastward component of radar radial unit vector. |
| `range_y` | `H, W` | unitless | Northward component of radar radial unit vector. |
| `valid_mask` | `H, W` | 0/1 | Valid SAR/ocean mask. |
| `land_mask` | `H, W` | 0/1 | Land mask, where 1 means land. |
| `radial_reliability` | `H, W` | 0-1 | Optional radial-observation reliability proxy. |
| `u0` | `H, W` | m s^-1 | Optional background eastward current. |
| `v0` | `H, W` | m s^-1 | Optional background northward current. |

For supervised training with HF radar, include sparse reference maps:

| Name | Shape | Unit | Description |
|---|---:|---|---|
| `hf_u` | `H, W` | m s^-1 | HF-radar eastward current at collocated pixels. |
| `hf_v` | `H, W` | m s^-1 | HF-radar northward current at collocated pixels. |
| `hf_radial` | `H, W` | m s^-1 | HF radar projected onto the SAR radial direction. |
| `hf_mask` | `H, W` | 0/1 | Sparse mask for valid HF collocations. |
| `hf_weight` | `H, W` | nonnegative | Optional quality/reliability weight. |

## Radial Projection

Given a current vector `(u, v)` and SAR radial unit vector `(range_x, range_y)`,
the radar-radial component is

```text
u_radial = range_x * u + range_y * v
```

The radial-consistency loss compares this projection with `u_sar_radial` only
where `valid_mask` and radial-quality masks indicate reliable observations.

## Recommended Split Policy

For paper-quality evaluation, split by SAR acquisition group or product rather
than by individual collocation point. This avoids leakage from nearby pixels or
adjacent products in the same acquisition group.

## Not Included

The following upstream details are intentionally out of scope for this
repository:

- raw Sentinel-1 OCN/RVL reading;
- land-referenced non-geophysical Doppler-bias correction;
- CDOP/DPDop/KaDOP sea-state Doppler correction implementations;
- complete SAR/HF collocation production.
