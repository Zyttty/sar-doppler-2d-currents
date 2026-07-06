from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping

import numpy as np


def _weighted_corr(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b) & np.isfinite(w) & (w > 0)
    if int(mask.sum()) < 2:
        return np.nan
    a = a[mask]
    b = b[mask]
    w = w[mask]
    w_sum = float(w.sum())
    if w_sum <= 0:
        return np.nan
    wa = float(np.sum(w * a) / w_sum)
    wb = float(np.sum(w * b) / w_sum)
    ac = a - wa
    bc = b - wb
    cov = float(np.sum(w * ac * bc))
    var_a = float(np.sum(w * ac * ac))
    var_b = float(np.sum(w * bc * bc))
    if var_a <= 0 or var_b <= 0:
        return np.nan
    corr = cov / float(np.sqrt(var_a * var_b + 1.0e-8))
    return float(np.clip(corr, -1.0, 1.0))


def summarize_weighted_vector_metrics(
    u_pred: np.ndarray,
    v_pred: np.ndarray,
    u_true: np.ndarray,
    v_true: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float]:
    mask = np.isfinite(u_pred) & np.isfinite(v_pred) & np.isfinite(u_true) & np.isfinite(v_true) & np.isfinite(weights) & (weights > 0)
    if int(mask.sum()) == 0:
        return {
            key: np.nan
            for key in [
                "n",
                "weight_sum",
                "wrmse_u",
                "wrmse_v",
                "wrmse_vector",
                "wbias_u",
                "wbias_v",
                "wpearson_r_u",
                "wpearson_r_v",
            ]
        }
    u_pred = u_pred[mask]
    v_pred = v_pred[mask]
    u_true = u_true[mask]
    v_true = v_true[mask]
    weights = weights[mask]
    weight_sum = float(weights.sum())
    du = u_pred - u_true
    dv = v_pred - v_true
    return {
        "n": float(mask.sum()),
        "weight_sum": weight_sum,
        "wrmse_u": float(np.sqrt(np.sum(weights * du * du) / weight_sum)),
        "wrmse_v": float(np.sqrt(np.sum(weights * dv * dv) / weight_sum)),
        "wrmse_vector": float(np.sqrt(np.sum(weights * (du * du + dv * dv)) / weight_sum)),
        "wbias_u": float(np.sum(weights * du) / weight_sum),
        "wbias_v": float(np.sum(weights * dv) / weight_sum),
        "wpearson_r_u": _weighted_corr(u_pred, u_true, weights),
        "wpearson_r_v": _weighted_corr(v_pred, v_true, weights),
    }


def summarize_weighted_radial_metrics(
    u_pred_radial: np.ndarray,
    u_true_radial: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float]:
    mask = np.isfinite(u_pred_radial) & np.isfinite(u_true_radial) & np.isfinite(weights) & (weights > 0)
    if int(mask.sum()) == 0:
        return {
            key: np.nan
            for key in [
                "n",
                "weight_sum",
                "wrmse_radial",
                "wbias_radial",
                "wpearson_r_radial",
                "weighted_outlier_ratio",
            ]
        }
    u_pred_radial = u_pred_radial[mask]
    u_true_radial = u_true_radial[mask]
    weights = weights[mask]
    weight_sum = float(weights.sum())
    diff = u_pred_radial - u_true_radial
    return {
        "n": float(mask.sum()),
        "weight_sum": weight_sum,
        "wrmse_radial": float(np.sqrt(np.sum(weights * diff * diff) / weight_sum)),
        "wbias_radial": float(np.sum(weights * diff) / weight_sum),
        "wpearson_r_radial": _weighted_corr(u_pred_radial, u_true_radial, weights),
        "weighted_outlier_ratio": float(np.sum(weights * (np.abs(diff) > 1.0)) / weight_sum),
    }


def aggregate_weighted_scene_metrics(rows: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        scene = str(row["scene"])
        for key in ("u_pred", "v_pred", "u_true", "v_true", "u_pred_radial", "u_true_radial", "eval_weight"):
            grouped[scene][key].append(float(row[key]))
    out: list[dict[str, object]] = []
    for scene, bucket in sorted(grouped.items()):
        vec = summarize_weighted_vector_metrics(
            np.asarray(bucket["u_pred"], dtype=float),
            np.asarray(bucket["v_pred"], dtype=float),
            np.asarray(bucket["u_true"], dtype=float),
            np.asarray(bucket["v_true"], dtype=float),
            np.asarray(bucket["eval_weight"], dtype=float),
        )
        rad = summarize_weighted_radial_metrics(
            np.asarray(bucket["u_pred_radial"], dtype=float),
            np.asarray(bucket["u_true_radial"], dtype=float),
            np.asarray(bucket["eval_weight"], dtype=float),
        )
        out.append({"scene": scene, **vec, **rad})
    return out
