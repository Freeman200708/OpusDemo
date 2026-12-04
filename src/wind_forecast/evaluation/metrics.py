"""评估指标（均以装机容量归一化的标幺值计算）。

准确率采用国内电网考核常用口径：
    C_R = (1 - sqrt(mean(((P_M - P_P) / Cap)^2))) × 100%  ，即 (1 - nRMSE) × 100%
技巧评分 Skill = 1 - RMSE_model / RMSE_persistence（>0 表示优于持续法基线）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wind_forecast.data.schema import FARM


def point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ok = ~(np.isnan(y_true) | np.isnan(y_pred))
    if not ok.any():
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "bias": np.nan, "corr": np.nan, "accuracy_pct": np.nan}
    err = y_pred[ok] - y_true[ok]
    rmse = float(np.sqrt(np.mean(err**2)))
    corr = float(np.corrcoef(y_true[ok], y_pred[ok])[0, 1]) if ok.sum() > 2 and np.std(y_pred[ok]) > 0 else np.nan
    return {
        "n": int(ok.sum()),
        "mae": float(np.mean(np.abs(err))),
        "rmse": rmse,
        "bias": float(np.mean(err)),
        "corr": corr,
        "accuracy_pct": (1.0 - rmse) * 100.0,
    }


def _skill(model: dict[str, float], ref: dict[str, float]) -> float:
    if not ref["rmse"] or np.isnan(ref["rmse"]):
        return float("nan")
    return 1.0 - model["rmse"] / ref["rmse"]


def evaluate_predictions(pred: pd.DataFrame) -> dict:
    """pred 需含 y_true_pu / y_pred_pu / y_persist_pu / step / farm_id。"""
    model = point_metrics(pred["y_true_pu"], pred["y_pred_pu"])
    persist = point_metrics(pred["y_true_pu"], pred["y_persist_pu"])
    per_farm = {}
    for fid, g in pred.groupby(FARM):
        m = point_metrics(g["y_true_pu"], g["y_pred_pu"])
        m["skill_vs_persistence"] = _skill(m, point_metrics(g["y_true_pu"], g["y_persist_pu"]))
        per_farm[fid] = m
    return {
        "overall": {**model, "skill_vs_persistence": _skill(model, persist)},
        "persistence_baseline": persist,
        "per_farm": per_farm,
    }


def per_horizon_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for step, g in pred.groupby("step"):
        m = point_metrics(g["y_true_pu"], g["y_pred_pu"])
        p = point_metrics(g["y_true_pu"], g["y_persist_pu"])
        rows.append({"step": step, "lead_time": g["lead_time"].iloc[0], "n": m["n"], "mae": m["mae"],
                     "rmse": m["rmse"], "accuracy_pct": m["accuracy_pct"], "rmse_persistence": p["rmse"],
                     "skill_vs_persistence": _skill(m, p)})
    return pd.DataFrame(rows)
