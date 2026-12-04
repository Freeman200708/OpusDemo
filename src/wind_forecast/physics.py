"""风能物理公式（数据合成与特征工程共用）。"""

from __future__ import annotations

import numpy as np

R_DRY_AIR = 287.05  # J/(kg·K)
RHO_STD = 1.225  # kg/m³，标准空气密度


def wind_speed(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.hypot(u, v)


def wind_direction_from(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """气象风向（来向，0°=北风，顺时针），输入为风矢量 (u 东向, v 北向)。"""
    return np.mod(np.degrees(np.arctan2(-u, -v)), 360.0)


def air_density(sp_pa: np.ndarray, t_kelvin: np.ndarray) -> np.ndarray:
    return sp_pa / (R_DRY_AIR * t_kelvin)


def shear_exponent(ws_high: np.ndarray, ws_low: np.ndarray, z_high: float = 100.0, z_low: float = 10.0) -> np.ndarray:
    ratio = np.clip(ws_high, 0.1, None) / np.clip(ws_low, 0.1, None)
    return np.log(ratio) / np.log(z_high / z_low)


def power_curve(ws: np.ndarray, cut_in: float = 3.0, rated: float = 12.0, cut_out: float = 25.0) -> np.ndarray:
    """简化的风机功率曲线（标幺值 0~1）：切入-额定之间按立方律增长。"""
    ws = np.asarray(ws, dtype=float)
    p = (ws**3 - cut_in**3) / (rated**3 - cut_in**3)
    p = np.clip(p, 0.0, 1.0)
    p[(ws < cut_in) | (ws >= cut_out)] = 0.0
    return p
