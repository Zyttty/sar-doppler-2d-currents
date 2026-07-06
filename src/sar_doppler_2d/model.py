from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn


def _resolve_group_count(channels: int, requested_groups: int) -> int:
    groups = max(1, min(int(requested_groups), int(channels)))
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return groups


def _make_norm(channels: int, norm_type: str, groupnorm_groups: int) -> nn.Module:
    norm_key = str(norm_type).strip().lower()
    if norm_key in {"batch", "batchnorm", "batchnorm2d"}:
        return nn.BatchNorm2d(channels)
    if norm_key in {"group", "groupnorm"}:
        return nn.GroupNorm(_resolve_group_count(channels, groupnorm_groups), channels)
    if norm_key in {"instance", "instancenorm", "instancenorm2d"}:
        return nn.InstanceNorm2d(channels, affine=True)
    if norm_key in {"identity", "none"}:
        return nn.Identity()
    raise ValueError(f"Unsupported norm_type: {norm_type}")


class DoubleConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.0,
        *,
        norm_type: str = "batchnorm",
        groupnorm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            _make_norm(out_channels, norm_type, groupnorm_groups),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            _make_norm(out_channels, norm_type, groupnorm_groups),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.0,
        *,
        norm_type: str = "batchnorm",
        groupnorm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(
                in_channels,
                out_channels,
                dropout=dropout,
                norm_type=norm_type,
                groupnorm_groups=groupnorm_groups,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Up(nn.Module):
    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        dropout: float = 0.0,
        *,
        norm_type: str = "batchnorm",
        groupnorm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(
            in_channels // 2 + skip_channels,
            out_channels,
            dropout=dropout,
            norm_type=norm_type,
            groupnorm_groups=groupnorm_groups,
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)
        x = nn.functional.pad(x, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class ConditionEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        context_dim: int,
        dropout: float = 0.0,
        *,
        norm_type: str = "batchnorm",
        groupnorm_groups: int = 8,
    ) -> None:
        super().__init__()
        hidden = max(16, context_dim // 2)
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1, bias=False),
            _make_norm(hidden, norm_type, groupnorm_groups),
            nn.GELU(),
            nn.Conv2d(hidden, context_dim, kernel_size=3, padding=1, bias=False),
            _make_norm(context_dim, norm_type, groupnorm_groups),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x).flatten(1)


class FiLMModulation(nn.Module):
    def __init__(self, context_dim: int, channels: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(context_dim, context_dim),
            nn.GELU(),
            nn.Linear(context_dim, channels * 2),
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor | None) -> torch.Tensor:
        if context is None:
            return x
        gamma_beta = self.proj(context)
        gamma, beta = torch.chunk(gamma_beta, 2, dim=1)
        gamma = gamma[:, :, None, None]
        beta = beta[:, :, None, None]
        return x * (1.0 + gamma) + beta


class ConditionedUNetBackbone(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        base_dim: int = 32,
        dropout: float = 0.1,
        sar_indices: Sequence[int] | None = None,
        env_indices: Sequence[int] | None = None,
        context_dim: int = 128,
        extra_depth: int = 0,
        norm_type: str = "batchnorm",
        groupnorm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.sar_indices = list(sar_indices or range(in_channels))
        self.env_indices = list(env_indices or [])
        self.extra_depth = int(extra_depth)
        sar_in_channels = len(self.sar_indices)
        env_in_channels = len(self.env_indices)

        self.inc = DoubleConv(sar_in_channels, base_dim, dropout=dropout, norm_type=norm_type, groupnorm_groups=groupnorm_groups)
        self.down1 = Down(base_dim, base_dim * 2, dropout=dropout, norm_type=norm_type, groupnorm_groups=groupnorm_groups)
        self.down2 = Down(base_dim * 2, base_dim * 4, dropout=dropout, norm_type=norm_type, groupnorm_groups=groupnorm_groups)
        self.down3 = Down(base_dim * 4, base_dim * 8, dropout=dropout, norm_type=norm_type, groupnorm_groups=groupnorm_groups)
        self.bottleneck = Down(base_dim * 8, base_dim * 16, dropout=dropout, norm_type=norm_type, groupnorm_groups=groupnorm_groups)
        self.down4 = (
            Down(base_dim * 16, base_dim * 32, dropout=dropout, norm_type=norm_type, groupnorm_groups=groupnorm_groups)
            if self.extra_depth > 0
            else None
        )
        self.up0 = (
            Up(base_dim * 32, base_dim * 16, base_dim * 16, dropout=dropout, norm_type=norm_type, groupnorm_groups=groupnorm_groups)
            if self.extra_depth > 0
            else None
        )
        self.up1 = Up(base_dim * 16, base_dim * 8, base_dim * 8, dropout=dropout, norm_type=norm_type, groupnorm_groups=groupnorm_groups)
        self.up2 = Up(base_dim * 8, base_dim * 4, base_dim * 4, dropout=dropout, norm_type=norm_type, groupnorm_groups=groupnorm_groups)
        self.up3 = Up(base_dim * 4, base_dim * 2, base_dim * 2, dropout=dropout, norm_type=norm_type, groupnorm_groups=groupnorm_groups)
        self.up4 = Up(base_dim * 2, base_dim, base_dim, dropout=dropout, norm_type=norm_type, groupnorm_groups=groupnorm_groups)
        self.outc = nn.Conv2d(base_dim, out_channels, kernel_size=1)

        self.condition_encoder = (
            ConditionEncoder(
                env_in_channels,
                context_dim,
                dropout=dropout,
                norm_type=norm_type,
                groupnorm_groups=groupnorm_groups,
            )
            if env_in_channels > 0
            else None
        )
        self.mod1 = FiLMModulation(context_dim, base_dim)
        self.mod2 = FiLMModulation(context_dim, base_dim * 2)
        self.mod3 = FiLMModulation(context_dim, base_dim * 4)
        self.mod4 = FiLMModulation(context_dim, base_dim * 8)
        self.mod5 = FiLMModulation(context_dim, base_dim * 16)
        self.mod6 = FiLMModulation(context_dim, base_dim * 32) if self.extra_depth > 0 else None

    def zero_init_output_channels(self, channel_indices: Sequence[int]) -> None:
        with torch.no_grad():
            for idx in channel_indices:
                if 0 <= int(idx) < self.outc.weight.shape[0]:
                    self.outc.weight[int(idx)].zero_()
                    if self.outc.bias is not None:
                        self.outc.bias[int(idx)].zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sar_x = x[:, self.sar_indices]
        env_x = x[:, self.env_indices] if self.condition_encoder is not None else None
        context = self.condition_encoder(env_x) if env_x is not None else None

        x1 = self.mod1(self.inc(sar_x), context)
        x2 = self.mod2(self.down1(x1), context)
        x3 = self.mod3(self.down2(x2), context)
        x4 = self.mod4(self.down3(x3), context)
        x5 = self.mod5(self.bottleneck(x4), context)
        if self.extra_depth > 0 and self.down4 is not None and self.up0 is not None and self.mod6 is not None:
            x6 = self.mod6(self.down4(x5), context)
            y = self.up0(x6, x5)
        else:
            y = x5
        y = self.up1(y, x4)
        y = self.up2(y, x3)
        y = self.up3(y, x2)
        y = self.up4(y, x1)
        return self.outc(y)


@dataclass(frozen=True)
class ModelOutput:
    u: torch.Tensor
    v: torch.Tensor
    radial: torch.Tensor
    delta_u: torch.Tensor | None = None
    delta_v: torch.Tensor | None = None
    sigma_u: torch.Tensor | None = None
    sigma_v: torch.Tensor | None = None


class PureUNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        *,
        base_dim: int = 32,
        dropout: float = 0.1,
        sar_indices: Sequence[int] | None = None,
        env_indices: Sequence[int] | None = None,
        context_dim: int = 128,
        extra_depth: int = 0,
        norm_type: str = "batchnorm",
        groupnorm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.backbone = ConditionedUNetBackbone(
            in_channels,
            out_channels=2,
            base_dim=base_dim,
            dropout=dropout,
            sar_indices=sar_indices,
            env_indices=env_indices,
            context_dim=context_dim,
            extra_depth=extra_depth,
            norm_type=norm_type,
            groupnorm_groups=groupnorm_groups,
        )

    def forward(self, x: torch.Tensor, range_xy: torch.Tensor) -> ModelOutput:
        field = self.backbone(x)
        u = field[:, 0:1]
        v = field[:, 1:2]
        radial = range_xy[:, 0:1] * u + range_xy[:, 1:2] * v
        return ModelOutput(u=u, v=v, radial=radial)


class ResidualUNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        *,
        base_dim: int = 32,
        dropout: float = 0.1,
        sar_indices: Sequence[int] | None = None,
        env_indices: Sequence[int] | None = None,
        context_dim: int = 128,
        extra_depth: int = 0,
        norm_type: str = "batchnorm",
        groupnorm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.backbone = ConditionedUNetBackbone(
            in_channels,
            out_channels=2,
            base_dim=base_dim,
            dropout=dropout,
            sar_indices=sar_indices,
            env_indices=env_indices,
            context_dim=context_dim,
            extra_depth=extra_depth,
            norm_type=norm_type,
            groupnorm_groups=groupnorm_groups,
        )
        # Start from the prior field exactly: delta_u = delta_v = 0 at initialization.
        self.backbone.zero_init_output_channels([0, 1])

    def forward(self, x: torch.Tensor, range_xy: torch.Tensor, u0: torch.Tensor, v0: torch.Tensor) -> ModelOutput:
        delta = self.backbone(x)
        delta_u = delta[:, 0:1]
        delta_v = delta[:, 1:2]
        u = u0 + delta_u
        v = v0 + delta_v
        radial = range_xy[:, 0:1] * u + range_xy[:, 1:2] * v
        return ModelOutput(u=u, v=v, radial=radial, delta_u=delta_u, delta_v=delta_v)


class UncertaintyResidualUNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        *,
        base_dim: int = 32,
        dropout: float = 0.1,
        sar_indices: Sequence[int] | None = None,
        env_indices: Sequence[int] | None = None,
        context_dim: int = 128,
        extra_depth: int = 0,
        norm_type: str = "batchnorm",
        groupnorm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.backbone = ConditionedUNetBackbone(
            in_channels,
            out_channels=4,
            base_dim=base_dim,
            dropout=dropout,
            sar_indices=sar_indices,
            env_indices=env_indices,
            context_dim=context_dim,
            extra_depth=extra_depth,
            norm_type=norm_type,
            groupnorm_groups=groupnorm_groups,
        )
        # Initialize residual outputs to zero so the model starts from the prior field.
        self.backbone.zero_init_output_channels([0, 1])
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor, range_xy: torch.Tensor, u0: torch.Tensor, v0: torch.Tensor) -> ModelOutput:
        field = self.backbone(x)
        delta_u = field[:, 0:1]
        delta_v = field[:, 1:2]
        sigma_u = self.softplus(field[:, 2:3]) + 1.0e-4
        sigma_v = self.softplus(field[:, 3:4]) + 1.0e-4
        u = u0 + delta_u
        v = v0 + delta_v
        radial = range_xy[:, 0:1] * u + range_xy[:, 1:2] * v
        return ModelOutput(
            u=u,
            v=v,
            radial=radial,
            delta_u=delta_u,
            delta_v=delta_v,
            sigma_u=sigma_u,
            sigma_v=sigma_v,
        )


def build_model(
    model_family: str,
    in_channels: int,
    *,
    sar_indices: Sequence[int] | None = None,
    env_indices: Sequence[int] | None = None,
    base_dim: int = 32,
    dropout: float = 0.1,
    context_dim: int = 128,
    extra_depth: int = 0,
    norm_type: str = "batchnorm",
    groupnorm_groups: int = 8,
) -> nn.Module:
    kwargs = {
        "base_dim": base_dim,
        "dropout": dropout,
        "sar_indices": sar_indices,
        "env_indices": env_indices,
        "context_dim": context_dim,
        "extra_depth": extra_depth,
        "norm_type": norm_type,
        "groupnorm_groups": groupnorm_groups,
    }
    if model_family == "pure_unet":
        return PureUNet(in_channels, **kwargs)
    if model_family == "residual_unet":
        return ResidualUNet(in_channels, **kwargs)
    if model_family == "uncertainty_residual_unet":
        return UncertaintyResidualUNet(in_channels, **kwargs)
    raise ValueError(f"Unsupported model_family: {model_family}")
