from __future__ import annotations

from pathlib import Path

import numpy as np


def main() -> None:
    out_dir = Path("examples/synthetic_demo")
    out_dir.mkdir(parents=True, exist_ok=True)

    h, w = 96, 96
    y, x = np.mgrid[-1:1:complex(h), -1:1:complex(w)]

    u_true = 0.45 * np.exp(-((x + 0.25) ** 2 + (y - 0.10) ** 2) / 0.18) - 0.15 * y
    v_true = -0.35 * np.exp(-((x - 0.20) ** 2 + (y + 0.15) ** 2) / 0.20) + 0.12 * x

    theta = np.deg2rad(35.0 + 10.0 * x)
    range_x = np.cos(theta).astype(np.float32)
    range_y = np.sin(theta).astype(np.float32)
    u_sar_radial = range_x * u_true + range_y * v_true
    rng = np.random.default_rng(42)
    u_sar_radial = u_sar_radial + rng.normal(0.0, 0.035, size=(h, w))

    u0 = 0.65 * u_true + 0.08 * np.sin(np.pi * y)
    v0 = 0.65 * v_true + 0.08 * np.cos(np.pi * x)
    valid_mask = np.ones((h, w), dtype=np.float32)
    land_mask = np.zeros((h, w), dtype=np.float32)
    land_mask[:, :8] = 1.0
    valid_mask[land_mask > 0] = 0.0
    radial_reliability = np.clip(0.85 - 0.25 * np.abs(y), 0.1, 1.0).astype(np.float32)

    hf_mask = np.zeros((h, w), dtype=np.float32)
    hf_mask[12::8, 16::8] = 1.0
    hf_mask *= valid_mask
    hf_weight = hf_mask * radial_reliability
    hf_u = np.where(hf_mask > 0, u_true + rng.normal(0.0, 0.025, size=(h, w)), 0.0)
    hf_v = np.where(hf_mask > 0, v_true + rng.normal(0.0, 0.025, size=(h, w)), 0.0)
    hf_radial = range_x * hf_u + range_y * hf_v

    x_tensor = np.stack(
        [
            u_sar_radial,
            range_x,
            range_y,
            u0,
            v0,
            valid_mask,
            land_mask,
            radial_reliability,
        ],
        axis=0,
    ).astype(np.float32)

    np.savez_compressed(
        out_dir / "synthetic_case.npz",
        x=x_tensor,
        lon=x,
        lat=y,
        u_true=u_true.astype(np.float32),
        v_true=v_true.astype(np.float32),
        u_sar_radial=u_sar_radial.astype(np.float32),
        range_x=range_x,
        range_y=range_y,
        u0=u0.astype(np.float32),
        v0=v0.astype(np.float32),
        valid_mask=valid_mask,
        land_mask=land_mask,
        radial_reliability=radial_reliability,
        hf_u=hf_u.astype(np.float32),
        hf_v=hf_v.astype(np.float32),
        hf_radial=hf_radial.astype(np.float32),
        hf_mask=hf_mask,
        hf_weight=hf_weight.astype(np.float32),
    )
    print(f"Wrote {out_dir / 'synthetic_case.npz'}")


if __name__ == "__main__":
    main()
