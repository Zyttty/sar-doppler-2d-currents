from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _as_plot_array(arr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    out = np.asarray(arr, dtype=float).copy()
    if mask is not None:
        out = np.where(mask > 0.5, out, np.nan)
    out[~np.isfinite(out)] = np.nan
    return out


def _first_available(data: np.lib.npyio.NpzFile, keys: list[str]) -> np.ndarray | None:
    for key in keys:
        if key in data.files:
            return data[key]
    return None


def _plot_scalar(
    ax: plt.Axes,
    lon: np.ndarray,
    lat: np.ndarray,
    values: np.ndarray,
    *,
    cmap: str,
    vmin: float | None,
    vmax: float | None,
) -> plt.cm.ScalarMappable:
    mesh = ax.pcolormesh(lon, lat, values, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color("#555555")
    return mesh


def _quiver(ax: plt.Axes, lon: np.ndarray, lat: np.ndarray, u: np.ndarray, v: np.ndarray, mask: np.ndarray | None) -> None:
    valid = np.isfinite(u) & np.isfinite(v)
    if mask is not None:
        valid &= mask > 0.5
    step_y = max(1, lon.shape[0] // 12)
    step_x = max(1, lon.shape[1] // 12)
    sl = (slice(step_y // 2, None, step_y), slice(step_x // 2, None, step_x))
    q_lon, q_lat = lon[sl], lat[sl]
    q_u, q_v = u[sl], v[sl]
    q_valid = valid[sl]
    norm = np.hypot(q_u, q_v)
    q_u = np.where(q_valid & (norm > 1.0e-6), q_u / norm, np.nan)
    q_v = np.where(q_valid & (norm > 1.0e-6), q_v / norm, np.nan)
    ax.quiver(
        q_lon,
        q_lat,
        q_u,
        q_v,
        color="#151515",
        angles="xy",
        scale_units="xy",
        scale=14.0,
        width=0.004,
        headwidth=4.0,
        headlength=5.0,
        headaxislength=4.2,
        alpha=0.82,
    )


def main() -> None:
    data_dir = Path("examples/strong_current_cases/data")
    out_dir = Path("examples/strong_current_cases/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    case_files = sorted(data_dir.glob("*.npz"))
    if not case_files:
        raise FileNotFoundError(f"No .npz files found in {data_dir}")

    rows: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for path in case_files:
        data = np.load(path, allow_pickle=True)
        scene = str(data["scene"][0]) if "scene" in data.files else path.stem[:8]
        best_prefix = None
        best_score = -np.inf
        for prefix in sorted({key.rsplit("_", 1)[0] for key in data.files if key.endswith("_longitude")}):
            if f"{prefix}_speed_pred" not in data.files:
                continue
            speed = np.asarray(data[f"{prefix}_speed_pred"], dtype=float)
            score = float(np.nanpercentile(speed, 98))
            if score > best_score:
                best_score = score
                best_prefix = prefix
        if best_prefix is None:
            continue

        prefix = best_prefix
        lon = data[f"{prefix}_longitude"]
        lat = data[f"{prefix}_latitude"]
        mask = _first_available(data, [f"{prefix}_valid_mask_input", f"{prefix}_sar_radial_valid_mask"])
        nrcs = _as_plot_array(data[f"{prefix}_nrcs"], None)
        sar = _as_plot_array(_first_available(data, [f"{prefix}_u_sar_cdop_input", f"{prefix}_u_sar_cdop"]), mask)
        cmems_speed = _as_plot_array(data[f"{prefix}_speed_cmems"], mask)
        pred_speed = _as_plot_array(data[f"{prefix}_speed_pred"], mask)
        pred_u = _as_plot_array(data[f"{prefix}_pred_u"], mask)
        pred_v = _as_plot_array(data[f"{prefix}_pred_v"], mask)

        # Some visualization arrays are one row shorter than model-input arrays.
        h = min(lon.shape[0], nrcs.shape[0], sar.shape[0], cmems_speed.shape[0], pred_speed.shape[0])
        w = min(lon.shape[1], nrcs.shape[1], sar.shape[1], cmems_speed.shape[1], pred_speed.shape[1])
        rows.append(
            (
                scene,
                lon[:h, :w],
                lat[:h, :w],
                nrcs[:h, :w],
                sar[:h, :w],
                cmems_speed[:h, :w],
                pred_speed[:h, :w],
                pred_u[:h, :w],
                pred_v[:h, :w],
            )
        )

    nrows = len(rows)
    if nrows == 0:
        raise RuntimeError("No plottable strong-current case was found.")

    fig, axes = plt.subplots(nrows, 4, figsize=(7.4, 2.05 * nrows), constrained_layout=False)
    if nrows == 1:
        axes = axes[None, :]

    mappables = [None, None, None, None]
    for row_idx, (scene, lon, lat, nrcs, sar, cmems_speed, pred_speed, pred_u, pred_v) in enumerate(rows):
        axes[row_idx, 0].text(
            0.02,
            0.05,
            scene,
            transform=axes[row_idx, 0].transAxes,
            fontsize=8,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.45, "pad": 1.5, "edgecolor": "none"},
        )
        mappables[0] = _plot_scalar(axes[row_idx, 0], lon, lat, 10.0 * np.log10(np.clip(nrcs, 1.0e-4, None)), cmap="gray", vmin=-25, vmax=5)
        mappables[1] = _plot_scalar(axes[row_idx, 1], lon, lat, sar, cmap="RdBu_r", vmin=-2.0, vmax=2.0)
        mappables[2] = _plot_scalar(axes[row_idx, 2], lon, lat, cmems_speed, cmap="turbo", vmin=0.0, vmax=2.5)
        mappables[3] = _plot_scalar(axes[row_idx, 3], lon, lat, pred_speed, cmap="turbo", vmin=0.0, vmax=2.5)
        _quiver(axes[row_idx, 3], lon, lat, pred_u, pred_v, np.isfinite(pred_speed).astype(float))

    labels = ["NRCS (dB)", "SAR radial (m s$^{-1}$)", "Background speed (m s$^{-1}$)", "Retrieved speed (m s$^{-1}$)"]
    fig.subplots_adjust(left=0.03, right=0.99, top=0.985, bottom=0.11, wspace=0.035, hspace=0.035)
    for col_idx, (mappable, label) in enumerate(zip(mappables, labels)):
        cax = fig.add_axes([0.045 + col_idx * 0.24, 0.045, 0.17, 0.018])
        cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
        cbar.ax.tick_params(labelsize=7, length=2)
        cbar.set_label(label, fontsize=7.5, labelpad=1)

    fig.savefig(out_dir / "strong_current_cases.png", dpi=300)
    fig.savefig(out_dir / "strong_current_cases.pdf")
    print(f"Wrote {out_dir / 'strong_current_cases.png'}")
    print(f"Wrote {out_dir / 'strong_current_cases.pdf'}")


if __name__ == "__main__":
    main()
