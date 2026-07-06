from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping

import numpy as np


def summarize_vector_metrics(u_pred: np.ndarray, v_pred: np.ndarray, u_true: np.ndarray, v_true: np.ndarray) -> dict[str, float]:
    mask = np.isfinite(u_pred) & np.isfinite(v_pred) & np.isfinite(u_true) & np.isfinite(v_true)
    if mask.sum() == 0:
        return {key: np.nan for key in ["n", "rmse_u", "rmse_v", "rmse_vector", "bias_u", "bias_v", "pearson_r_u", "pearson_r_v"]}
    du = u_pred[mask] - u_true[mask]
    dv = v_pred[mask] - v_true[mask]
    out = {
        "n": float(mask.sum()),
        "rmse_u": float(np.sqrt(np.mean(du * du))),
        "rmse_v": float(np.sqrt(np.mean(dv * dv))),
        "rmse_vector": float(np.sqrt(np.mean(du * du + dv * dv))),
        "bias_u": float(np.mean(du)),
        "bias_v": float(np.mean(dv)),
        "pearson_r_u": _corr(u_pred[mask], u_true[mask]),
        "pearson_r_v": _corr(v_pred[mask], v_true[mask]),
    }
    return out


def summarize_radial_metrics(u_pred_radial: np.ndarray, u_true_radial: np.ndarray) -> dict[str, float]:
    mask = np.isfinite(u_pred_radial) & np.isfinite(u_true_radial)
    if mask.sum() == 0:
        return {key: np.nan for key in ["n", "rmse_radial", "bias_radial", "pearson_r_radial", "valid_ratio", "outlier_ratio"]}
    diff = u_pred_radial[mask] - u_true_radial[mask]
    return {
        "n": float(mask.sum()),
        "rmse_radial": float(np.sqrt(np.mean(diff * diff))),
        "bias_radial": float(np.mean(diff)),
        "pearson_r_radial": _corr(u_pred_radial[mask], u_true_radial[mask]),
        "valid_ratio": float(mask.sum() / max(len(u_true_radial), 1)),
        "outlier_ratio": float(np.mean(np.abs(diff) > 1.0)),
    }


def aggregate_scene_metrics(rows: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        scene = str(row["scene"])
        for key in ("u_pred", "v_pred", "u_true", "v_true", "u_pred_radial", "u_true_radial"):
            grouped[scene][key].append(float(row[key]))
    out: list[dict[str, object]] = []
    for scene, bucket in sorted(grouped.items()):
        vec = summarize_vector_metrics(
            np.asarray(bucket["u_pred"], dtype=float),
            np.asarray(bucket["v_pred"], dtype=float),
            np.asarray(bucket["u_true"], dtype=float),
            np.asarray(bucket["v_true"], dtype=float),
        )
        rad = summarize_radial_metrics(
            np.asarray(bucket["u_pred_radial"], dtype=float),
            np.asarray(bucket["u_true_radial"], dtype=float),
        )
        out.append({"scene": scene, **vec, **rad})
    return out


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])
