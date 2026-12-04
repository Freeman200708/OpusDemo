from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wind_forecast.config import QCConfig, SyntheticConfig
from wind_forecast.data import synthetic
from wind_forecast.data.loader import build_base_frame
from wind_forecast.data.preprocess import attach_seas5, clean_scada, interpolate_short_gaps
from wind_forecast.data.schema import ERA5_COLUMNS, FARM, POWER, SCADA_COLUMNS, SEAS5_COLUMNS, TARGET, TIME
from wind_forecast.data.sources import FileDataSource, SyntheticDataSource, export_to_raw

START, END = pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-15")


@pytest.fixture(scope="module")
def farm():
    return synthetic.generate_farm_registry(100, seed=1).iloc[0]


def test_registry_has_100_farms():
    reg = synthetic.generate_farm_registry(100, seed=1)
    assert len(reg) == 100 and reg[FARM].is_unique
    assert reg["capacity_mw"].gt(0).all()


def test_synthetic_is_reproducible(farm):
    a = synthetic.generate_era5(farm, START, END, seed=7)
    b = synthetic.generate_era5(farm, START, END, seed=7)
    c = synthetic.generate_era5(farm, START, END, seed=8)
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a["u100"], c["u100"])


def test_synthetic_schema_and_physics(farm):
    era5 = synthetic.generate_era5(farm, START, END, seed=1)
    scada = synthetic.generate_scada(farm, era5, 1, SyntheticConfig(outlier_rate=0.0, missing_rate=0.0))
    seas5 = synthetic.generate_seas5(farm, era5, 1)
    assert list(era5.columns) == ERA5_COLUMNS
    assert list(scada.columns) == SCADA_COLUMNS
    assert list(seas5.columns) == SEAS5_COLUMNS
    assert scada[POWER].between(0, farm["capacity_mw"]).all()
    assert scada[POWER].corr(scada["wind_speed"]) > 0.6


def _scada_frame(values, cap=100.0):
    times = pd.date_range("2024-01-01", periods=len(values), freq="10min")
    return pd.DataFrame({TIME: times, FARM: "WF001", "wind_speed": 8.0, "wind_direction": 270.0,
                         POWER: values, "ambient_temp": 5.0, "curtailment_flag": 0}), times


def test_clean_scada_removes_outliers_and_stuck():
    values = [10, 20, -30, 40, 50, 50, 50, 50, 50, 50, 50, 60, 500, 70]
    df, times = _scada_frame(values)
    farms = pd.DataFrame({FARM: ["WF001"], "capacity_mw": [100.0]})
    out, stats = clean_scada(df, farms, QCConfig(stuck_steps=6), "10min", times[0], times[-1] + pd.Timedelta("10min"))
    p = out[POWER].to_numpy()
    assert np.isnan(p[2]) and np.isnan(p[12])          # 越限
    assert np.isnan(p[4:11]).all()                      # 死值
    assert p[0] == 10 and p[13] == 70
    assert stats["WF001"]["power_stuck"] == 7


def test_interpolate_only_short_gaps():
    s = [1.0, np.nan, 3.0, np.nan, np.nan, np.nan, np.nan, 8.0]
    df = pd.DataFrame({FARM: "A", "x": s})
    out = interpolate_short_gaps(df, ["x"], max_steps=2)
    assert out["x"].iloc[1] == pytest.approx(2.0)
    assert out["x"].iloc[3:7].isna().all()


def test_seas5_alignment_respects_publication_lag():
    seas5 = pd.DataFrame({FARM: "A", "issue_time": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-02-01"]),
                          "lead_month": [2, 1, 2], "ws100_anom": [0.1, 0.2, 0.3], "t2m_anom": 0.0,
                          "ws100_spread": 0.05})
    df = pd.DataFrame({FARM: "A", TIME: pd.to_datetime(["2024-02-03", "2024-02-10"])})
    out = attach_seas5(df, seas5, publication_lag_days=5)
    # 2/3 时 2 月起报的产品尚未发布，只能用 1 月起报 lead=2
    assert out["seas5_ws100_anom"].tolist() == [0.1, 0.2]


def test_base_frame_and_file_source_roundtrip(tiny_cfg):
    syn = SyntheticDataSource(tiny_cfg)
    base = build_base_frame(tiny_cfg, "1h", syn)
    df = base.frame
    assert set(df[FARM]) == set(tiny_cfg.data.farm_ids)
    assert df.groupby(FARM)[TIME].diff().dropna().eq(pd.Timedelta("1h")).all()
    assert df.loc[df["curtailment_flag"] == 1, TARGET].isna().all()

    export_to_raw(tiny_cfg, syn)
    base_file = build_base_frame(tiny_cfg, "1h", FileDataSource(tiny_cfg))
    pd.testing.assert_frame_equal(base.frame, base_file.frame, check_dtype=False)
