from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .model import ModelOutput


def charbonnier(x: torch.Tensor, eps: float = 1.0e-3) -> torch.Tensor:
    return torch.sqrt(x * x + eps * eps)


def gradient_x(x: torch.Tensor) -> torch.Tensor:
    return x[..., :, 1:] - x[..., :, :-1]


def gradient_y(x: torch.Tensor) -> torch.Tensor:
    return x[..., 1:, :] - x[..., :-1, :]


@dataclass(frozen=True)
class LossResult:
    loss: torch.Tensor
    terms: dict[str, torch.Tensor]


class CompositeLoss(nn.Module):
    def __init__(
        self,
        *,
        label_mode: str = "sparse_map",
        hf_loss_type: str = "huber",
        hf_supervision_weight: float = 1.0,
        sar_target_channel: str = "u_sar_cdop",
        radial_weight: float = 0.0,
        corr_u_weight: float = 0.0,
        corr_v_weight: float = 0.0,
        corr_radial_weight: float = 0.0,
        smoothness_weight: float = 0.0,
        divergence_weight: float = 0.0,
        vorticity_weight: float = 0.0,
        prior_weight: float = 0.0,
        boundary_weight: float = 0.0,
        uncertainty_weight: float = 0.0,
        hf_uncertainty_power: float = 1.0,
        open_boundary_weight: float = 1.0,
        coast_boundary_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.label_mode = label_mode
        self.hf_loss_type = hf_loss_type
        self.hf_supervision_weight = hf_supervision_weight
        self.sar_target_channel = sar_target_channel
        self.radial_weight = radial_weight
        self.corr_u_weight = corr_u_weight
        self.corr_v_weight = corr_v_weight
        self.corr_radial_weight = corr_radial_weight
        self.smoothness_weight = smoothness_weight
        self.divergence_weight = divergence_weight
        self.vorticity_weight = vorticity_weight
        self.prior_weight = prior_weight
        self.boundary_weight = boundary_weight
        self.uncertainty_weight = uncertainty_weight
        self.hf_uncertainty_power = hf_uncertainty_power
        self.open_boundary_weight = open_boundary_weight
        self.coast_boundary_weight = coast_boundary_weight
        self.base_loss = nn.SmoothL1Loss(reduction="none") if hf_loss_type == "huber" else nn.MSELoss(reduction="none")

    def forward(
        self,
        output: ModelOutput,
        batch: dict[str, torch.Tensor],
        *,
        channel_index: dict[str, int],
    ) -> LossResult:
        raw_x = batch["raw_x"]
        raw_x_valid = batch.get("raw_x_valid")
        land_mask = raw_x[:, channel_index["land_mask"] : channel_index["land_mask"] + 1] if "land_mask" in channel_index else None
        ocean_mask = (land_mask <= 0.5).float() if land_mask is not None else torch.ones_like(output.u)
        valid_mask = raw_x[:, channel_index["valid_mask"] : channel_index["valid_mask"] + 1] if "valid_mask" in channel_index else None
        spatial_mask = ocean_mask * (valid_mask > 0.5).float() if valid_mask is not None else ocean_mask
        range_xy = torch.stack(
            [raw_x[:, channel_index["range_x"]], raw_x[:, channel_index["range_y"]]],
            dim=1,
        )
        sar_channel = self.sar_target_channel if self.sar_target_channel in channel_index else "u_sar_cdop"
        sar_obs = raw_x[:, channel_index[sar_channel] : channel_index[sar_channel] + 1]
        if "sar_radial_valid_mask" in batch:
            sar_quality_mask = (batch["sar_radial_valid_mask"] > 0.5).float()
        elif raw_x_valid is not None:
            sar_quality_mask = raw_x_valid[:, channel_index[sar_channel] : channel_index[sar_channel] + 1]
        else:
            sar_quality_mask = torch.isfinite(sar_obs).float()
        sar_mask = sar_quality_mask * spatial_mask
        sar_obs = torch.nan_to_num(sar_obs, nan=0.0, posinf=0.0, neginf=0.0)

        terms: dict[str, torch.Tensor] = {}
        total = torch.tensor(0.0, device=raw_x.device)

        hf_loss = self._hf_loss(output, batch, spatial_mask=spatial_mask)
        terms["hf_loss"] = hf_loss
        total = total + hf_loss

        if self.radial_weight > 0:
            radial_term = (charbonnier(output.radial - sar_obs) * sar_mask).sum() / sar_mask.sum().clamp_min(1.0)
            terms["radial_loss"] = radial_term
            total = total + self.radial_weight * radial_term
        else:
            terms["radial_loss"] = torch.tensor(0.0, device=raw_x.device)

        corr_u_term, corr_v_term, corr_radial_term = self._hf_correlation_losses(output, batch, spatial_mask=spatial_mask)
        terms["corr_u_loss"] = corr_u_term
        terms["corr_v_loss"] = corr_v_term
        terms["corr_radial_loss"] = corr_radial_term
        if self.corr_u_weight > 0:
            total = total + self.corr_u_weight * corr_u_term
        if self.corr_v_weight > 0:
            total = total + self.corr_v_weight * corr_v_term
        if self.corr_radial_weight > 0:
            total = total + self.corr_radial_weight * corr_radial_term

        if self.smoothness_weight > 0:
            smooth_term = self._smoothness_loss(output, ocean_mask=spatial_mask)
            terms["smoothness_loss"] = smooth_term
            total = total + self.smoothness_weight * smooth_term
        else:
            terms["smoothness_loss"] = torch.tensor(0.0, device=raw_x.device)

        if self.divergence_weight > 0:
            div = gradient_x(output.u)[..., :-1, :] + gradient_y(output.v)[..., :, :-1]
            div_mask = spatial_mask[..., 1:, 1:] * spatial_mask[..., 1:, :-1] * spatial_mask[..., :-1, 1:] * spatial_mask[..., :-1, :-1]
            div_term = (charbonnier(div) * div_mask).sum() / div_mask.sum().clamp_min(1.0)
            terms["divergence_loss"] = div_term
            total = total + self.divergence_weight * div_term
        else:
            terms["divergence_loss"] = torch.tensor(0.0, device=raw_x.device)

        if self.vorticity_weight > 0:
            vort = gradient_x(output.v)[..., :-1, :] - gradient_y(output.u)[..., :, :-1]
            vort_x = gradient_x(vort)
            vort_y = gradient_y(vort)
            vort_x_mask = spatial_mask[..., :-1, 2:] * spatial_mask[..., :-1, 1:-1] * spatial_mask[..., :-1, :-2] * spatial_mask[..., 1:, 2:] * spatial_mask[..., 1:, 1:-1] * spatial_mask[..., 1:, :-2]
            vort_y_mask = spatial_mask[..., 2:, :-1] * spatial_mask[..., 1:-1, :-1] * spatial_mask[..., :-2, :-1] * spatial_mask[..., 2:, 1:] * spatial_mask[..., 1:-1, 1:] * spatial_mask[..., :-2, 1:]
            vort_term = (
                (charbonnier(vort_x) * vort_x_mask).sum() / vort_x_mask.sum().clamp_min(1.0)
                + (charbonnier(vort_y) * vort_y_mask).sum() / vort_y_mask.sum().clamp_min(1.0)
            )
            terms["vorticity_loss"] = vort_term
            total = total + self.vorticity_weight * vort_term
        else:
            terms["vorticity_loss"] = torch.tensor(0.0, device=raw_x.device)

        if self.prior_weight > 0 and output.delta_u is not None and output.delta_v is not None:
            prior_term = (
                (charbonnier(output.delta_u) * spatial_mask).sum() / spatial_mask.sum().clamp_min(1.0)
                + (charbonnier(output.delta_v) * spatial_mask).sum() / spatial_mask.sum().clamp_min(1.0)
            )
            terms["prior_loss"] = prior_term
            total = total + self.prior_weight * prior_term
        else:
            terms["prior_loss"] = torch.tensor(0.0, device=raw_x.device)

        if self.boundary_weight > 0 and "distance_to_coast" in channel_index:
            distance_map = raw_x[:, channel_index["distance_to_coast"] : channel_index["distance_to_coast"] + 1]
            u0 = raw_x[:, channel_index["u0"] : channel_index["u0"] + 1] if "u0" in channel_index else None
            v0 = raw_x[:, channel_index["v0"] : channel_index["v0"] + 1] if "v0" in channel_index else None
            boundary_term = self._boundary_loss(output, distance_map, land_mask=land_mask, u0=u0, v0=v0)
            terms["boundary_loss"] = boundary_term
            total = total + self.boundary_weight * boundary_term
        else:
            terms["boundary_loss"] = torch.tensor(0.0, device=raw_x.device)

        terms["loss"] = total
        return LossResult(loss=total, terms=terms)

    def _hf_loss(self, output: ModelOutput, batch: dict[str, torch.Tensor], *, spatial_mask: torch.Tensor) -> torch.Tensor:
        if self.label_mode == "center_point":
            cy = output.u.shape[-2] // 2
            cx = output.u.shape[-1] // 2
            pred_center = torch.cat([output.u[:, :, cy, cx], output.v[:, :, cy, cx]], dim=1)
            target_center = batch["target_center"][:, :2]
            weights = batch["target_weight"][:, :, cy, cx].mean(dim=1).clamp_min(0.05) * spatial_mask[:, :, cy, cx].mean(dim=1)
            if output.sigma_u is not None and output.sigma_v is not None and self.uncertainty_weight > 0:
                sigma_u = output.sigma_u[:, :, cy, cx]
                sigma_v = output.sigma_v[:, :, cy, cx]
                err_u = ((pred_center[:, 0:1] - target_center[:, 0:1]) ** 2) / (sigma_u**2) + torch.log(sigma_u**2)
                err_v = ((pred_center[:, 1:2] - target_center[:, 1:2]) ** 2) / (sigma_v**2) + torch.log(sigma_v**2)
                return self.hf_supervision_weight * (((err_u + err_v).squeeze(1) * weights).mean())
            return self.hf_supervision_weight * ((self.base_loss(pred_center, target_center).mean(dim=1) * weights).mean())

        target_uv = batch["target_uv_map"]
        target_mask = batch["target_mask"] * spatial_mask
        target_weight = batch["target_weight"].clamp_min(0.0)
        quality_weight = batch.get("hf_quality_weight_center")
        hdop = batch.get("hf_hdop")
        if quality_weight is not None:
            sample_conf = torch.clamp(quality_weight.to(target_weight.device).view(-1, 1, 1, 1), min=0.05, max=1.0)
            if hdop is not None:
                hdop_conf = 1.0 / (1.0 + torch.clamp(hdop.to(target_weight.device).view(-1, 1, 1, 1), min=0.0))
                sample_conf = sample_conf * hdop_conf
            sample_conf = torch.pow(sample_conf, self.hf_uncertainty_power)
            target_weight = target_weight * sample_conf
        pred_uv = torch.cat([output.u, output.v], dim=1)
        if output.sigma_u is not None and output.sigma_v is not None and self.uncertainty_weight > 0:
            err_u = ((output.u - target_uv[:, 0:1]) ** 2) / (output.sigma_u**2) + torch.log(output.sigma_u**2)
            err_v = ((output.v - target_uv[:, 1:2]) ** 2) / (output.sigma_v**2) + torch.log(output.sigma_v**2)
            loss_map = (err_u + err_v) * target_mask * target_weight
            return self.hf_supervision_weight * (loss_map.sum() / (target_mask * target_weight).sum().clamp_min(1.0))

        hf_term = self.base_loss(pred_uv, target_uv)
        weighted = hf_term * target_mask * target_weight
        return self.hf_supervision_weight * (weighted.sum() / (target_mask * target_weight).sum().clamp_min(1.0))

    def _hf_correlation_losses(
        self,
        output: ModelOutput,
        batch: dict[str, torch.Tensor],
        *,
        spatial_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target_uv = batch["target_uv_map"]
        target_radial = batch["target_radial_map"]
        target_mask = batch["target_mask"] * spatial_mask
        target_weight = batch["target_weight"].clamp_min(0.0)
        quality_weight = batch.get("hf_quality_weight_center")
        hdop = batch.get("hf_hdop")
        if quality_weight is not None:
            sample_conf = torch.clamp(quality_weight.to(target_weight.device).view(-1, 1, 1, 1), min=0.05, max=1.0)
            if hdop is not None:
                hdop_conf = 1.0 / (1.0 + torch.clamp(hdop.to(target_weight.device).view(-1, 1, 1, 1), min=0.0))
                sample_conf = sample_conf * hdop_conf
            sample_conf = torch.pow(sample_conf, self.hf_uncertainty_power)
            target_weight = target_weight * sample_conf
        weight_map = target_mask * target_weight
        corr_u = self._masked_weighted_corr_loss(output.u, target_uv[:, 0:1], weight_map)
        corr_v = self._masked_weighted_corr_loss(output.v, target_uv[:, 1:2], weight_map)
        corr_radial = self._masked_weighted_corr_loss(output.radial, target_radial[:, 0:1], weight_map)
        return corr_u, corr_v, corr_radial

    def _masked_weighted_corr_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        weight_map: torch.Tensor,
    ) -> torch.Tensor:
        losses: list[torch.Tensor] = []
        batch_size = pred.shape[0]
        for idx in range(batch_size):
            w = weight_map[idx].reshape(-1)
            x = pred[idx].reshape(-1)
            y = target[idx].reshape(-1)
            valid = torch.isfinite(x) & torch.isfinite(y) & torch.isfinite(w) & (w > 0)
            if int(valid.sum().item()) < 2:
                continue
            w = w[valid]
            x = x[valid]
            y = y[valid]
            w_sum = w.sum().clamp_min(1.0e-6)
            wx = (w * x).sum() / w_sum
            wy = (w * y).sum() / w_sum
            xc = x - wx
            yc = y - wy
            cov = (w * xc * yc).sum()
            var_x = (w * xc * xc).sum()
            var_y = (w * yc * yc).sum()
            denom = torch.sqrt(var_x * var_y + 1.0e-8)
            corr = cov / denom
            corr = torch.clamp(corr, -1.0, 1.0)
            losses.append(1.0 - corr)
        if not losses:
            return torch.tensor(0.0, device=pred.device)
        return torch.stack(losses).mean()

    def _smoothness_loss(self, output: ModelOutput, *, ocean_mask: torch.Tensor) -> torch.Tensor:
        target_u = output.delta_u if output.delta_u is not None else output.u
        target_v = output.delta_v if output.delta_v is not None else output.v
        mask_x = ocean_mask[..., :, 1:] * ocean_mask[..., :, :-1]
        mask_y = ocean_mask[..., 1:, :] * ocean_mask[..., :-1, :]
        return (
            (charbonnier(gradient_x(target_u)) * mask_x).sum() / mask_x.sum().clamp_min(1.0)
            + (charbonnier(gradient_y(target_u)) * mask_y).sum() / mask_y.sum().clamp_min(1.0)
            + (charbonnier(gradient_x(target_v)) * mask_x).sum() / mask_x.sum().clamp_min(1.0)
            + (charbonnier(gradient_y(target_v)) * mask_y).sum() / mask_y.sum().clamp_min(1.0)
        )

    def _boundary_loss(
        self,
        output: ModelOutput,
        distance_map: torch.Tensor,
        *,
        land_mask: torch.Tensor | None,
        u0: torch.Tensor | None,
        v0: torch.Tensor | None,
    ) -> torch.Tensor:
        coast_term = self._coast_boundary_loss(output, distance_map, land_mask=land_mask)
        open_term = self._open_boundary_loss(output, u0=u0, v0=v0, land_mask=land_mask)
        total_weight = self.coast_boundary_weight + self.open_boundary_weight
        if total_weight <= 0:
            return torch.tensor(0.0, device=output.u.device)
        return (self.coast_boundary_weight * coast_term + self.open_boundary_weight * open_term) / total_weight

    def _coast_boundary_loss(
        self,
        output: ModelOutput,
        distance_map: torch.Tensor,
        *,
        land_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        near_coast = (distance_map <= 5_000.0).float()
        if land_mask is not None:
            near_coast = near_coast * (land_mask <= 0.5).float()
        grad_dx = gradient_x(distance_map)
        grad_dy = gradient_y(distance_map)
        grad_dx = nn.functional.pad(grad_dx, (0, 1, 0, 0))
        grad_dy = nn.functional.pad(grad_dy, (0, 0, 0, 1))
        norm = torch.sqrt(grad_dx**2 + grad_dy**2 + 1.0e-6)
        nx = grad_dx / norm
        ny = grad_dy / norm
        normal_flow = nx * output.u + ny * output.v
        return (charbonnier(normal_flow) * near_coast).sum() / near_coast.sum().clamp_min(1.0)

    def _open_boundary_loss(
        self,
        output: ModelOutput,
        *,
        u0: torch.Tensor | None,
        v0: torch.Tensor | None,
        land_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if v0 is None:
            return torch.tensor(0.0, device=output.u.device)
        pred_v = output.v
        top_mask = torch.ones_like(pred_v[:, :, 0:1, :])
        bottom_mask = torch.ones_like(pred_v[:, :, -1:, :])
        if land_mask is not None:
            top_mask = top_mask * (land_mask[:, :, 0:1, :] <= 0.5).float()
            bottom_mask = bottom_mask * (land_mask[:, :, -1:, :] <= 0.5).float()
        top_slice = v0[:, :, 0:1, :]
        bottom_slice = v0[:, :, -1:, :]
        top_valid = torch.isfinite(top_slice).float()
        bottom_valid = torch.isfinite(bottom_slice).float()
        top_target = torch.nan_to_num(top_slice, nan=0.0).sum(dim=3, keepdim=True) / top_valid.sum(dim=3, keepdim=True).clamp_min(1.0)
        bottom_target = torch.nan_to_num(bottom_slice, nan=0.0).sum(dim=3, keepdim=True) / bottom_valid.sum(dim=3, keepdim=True).clamp_min(1.0)
        top_mask = top_mask * (top_valid.sum(dim=3, keepdim=True) > 0).float()
        bottom_mask = bottom_mask * (bottom_valid.sum(dim=3, keepdim=True) > 0).float()
        top_term = (charbonnier(pred_v[:, :, 0:1, :] - top_target) * top_mask).sum() / top_mask.sum().clamp_min(1.0)
        bottom_term = (charbonnier(pred_v[:, :, -1:, :] - bottom_target) * bottom_mask).sum() / bottom_mask.sum().clamp_min(1.0)
        return 0.5 * (top_term + bottom_term)
