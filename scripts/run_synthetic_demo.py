from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from sar_doppler_2d.losses import CompositeLoss
from sar_doppler_2d.model import build_model


CHANNEL_INDEX = {
    "u_sar_radial": 0,
    "range_x": 1,
    "range_y": 2,
    "u0": 3,
    "v0": 4,
    "valid_mask": 5,
    "land_mask": 6,
    "radial_reliability": 7,
}


def main() -> None:
    demo_path = Path("examples/synthetic_demo/synthetic_case.npz")
    if not demo_path.exists():
        raise FileNotFoundError(
            f"{demo_path} does not exist. Run `python scripts/make_synthetic_demo.py` first."
        )

    sample = np.load(demo_path)
    x = torch.from_numpy(sample["x"][None]).float()
    range_xy = x[:, [CHANNEL_INDEX["range_x"], CHANNEL_INDEX["range_y"]]]
    u0 = x[:, CHANNEL_INDEX["u0"] : CHANNEL_INDEX["u0"] + 1]
    v0 = x[:, CHANNEL_INDEX["v0"] : CHANNEL_INDEX["v0"] + 1]

    model = build_model(
        "uncertainty_residual_unet",
        in_channels=x.shape[1],
        base_dim=16,
        dropout=0.05,
        norm_type="groupnorm",
        groupnorm_groups=4,
        sar_indices=list(range(x.shape[1])),
        env_indices=[],
    )
    model.eval()

    target_uv = np.stack([sample["hf_u"], sample["hf_v"]], axis=0)[None].astype(np.float32)
    target_mask = sample["hf_mask"][None, None].astype(np.float32)
    target_weight = sample["hf_weight"][None, None].astype(np.float32)
    target_radial = sample["hf_radial"][None, None].astype(np.float32)

    batch = {
        "raw_x": x,
        "target_uv_map": torch.from_numpy(target_uv),
        "target_radial_map": torch.from_numpy(target_radial),
        "target_mask": torch.from_numpy(target_mask),
        "target_weight": torch.from_numpy(target_weight),
        "sar_radial_valid_mask": x[:, CHANNEL_INDEX["valid_mask"] : CHANNEL_INDEX["valid_mask"] + 1],
    }
    loss_fn = CompositeLoss(
        sar_target_channel="u_sar_radial",
        hf_supervision_weight=1.0,
        radial_weight=0.2,
        smoothness_weight=0.01,
        divergence_weight=0.01,
        prior_weight=0.001,
        uncertainty_weight=0.05,
    )

    with torch.no_grad():
        output = model(x, range_xy, u0, v0)
        result = loss_fn(output, batch, channel_index=CHANNEL_INDEX)

    print("Synthetic forward/loss pass completed.")
    print(f"  output u/v shape: {tuple(output.u.shape)} / {tuple(output.v.shape)}")
    print(f"  total loss: {float(result.loss):.6f}")
    for name, value in sorted(result.terms.items()):
        print(f"  {name}: {float(value):.6f}")


if __name__ == "__main__":
    main()
