from __future__ import annotations

import numpy as np
import pandas as pd

from wind_forecast.config import SplitConfig
from wind_forecast.data.schema import FARM, TARGET, TIME
from wind_forecast.features.engineering import add_lag_features, future_target, lead_features
from wind_forecast.features.scaler import StandardScaler
from wind_forecast.features.split import TimeSplit
from wind_forecast.features.windowing import make_windows


def _frame(n=50, farms=("A", "B")):
    rows = []
    for k, f in enumerate(farms):
        t = pd.date_range("2024-01-01", periods=n, freq="1h")
        rows.append(pd.DataFrame({FARM: f, TIME: t, "x": np.arange(n) + 1000 * k, "nwp": np.arange(n) * 10.0,
                                  "cap": 50.0 + k, TARGET: np.arange(n) / n}))
    return pd.concat(rows, ignore_index=True)


def test_lags_do_not_cross_farms_or_leak():
    df, cols = add_lag_features(_frame(), ["x"], [1, 3])
    a = df[df[FARM] == "B"].reset_index(drop=True)
    assert np.isnan(a.loc[0, "x_lag1"])          # 不跨场站借值
    assert a.loc[5, "x_lag3"] == a.loc[2, "x"]    # lag 只看过去


def test_lead_and_target_alignment():
    df = _frame()
    assert lead_features(df, ["nwp"], 2)["nwp_lead"].iloc[0] == df["nwp"].iloc[2]
    assert future_target(df, 1).iloc[0] == df[TARGET].iloc[1]


def test_windows_shapes_and_alignment():
    df = _frame()
    ds = make_windows(df, ["x"], TARGET, lookback=5, horizon=3)
    assert ds.X.shape == (2 * (50 - 5 - 3 + 1), 5, 1)
    i = 0
    t0 = pd.Timestamp(ds.issue_times[i])
    a = df[df[FARM] == ds.farm_ids[i]].set_index(TIME)
    assert ds.X[i, -1, 0] == a.loc[t0, "x"]                                          # 窗口末端 = 起报时刻
    assert np.allclose(ds.y[i], a.loc[t0 + pd.Timedelta("1h"): t0 + pd.Timedelta("3h"), TARGET])


def test_fusion_windows_mask_future_observations():
    df = _frame()
    ds = make_windows(df, ["x"], TARGET, lookback=5, horizon=3, future_cols=["nwp"], static_cols=["cap"])
    assert ds.X.shape[1:] == (8, 4)                  # L+H, [x, nwp, cap, is_future]
    assert (ds.X[:, 5:, 0] == 0).all()               # 未来段观测量被屏蔽
    assert (ds.X[:, 5:, 3] == 1).all() and (ds.X[:, :5, 3] == 0).all()
    assert np.allclose(np.diff(ds.X[0, :, 1]), 10.0)  # NWP 覆盖历史+未来


def test_windows_filter_missing_and_issue_times():
    df = _frame()
    df.loc[10:20, "x"] = np.nan
    ds = make_windows(df, ["x"], TARGET, lookback=5, horizon=3, max_missing_ratio=0.0)
    assert not np.isin(pd.Timestamp("2024-01-01 12:00"), ds.issue_times[ds.farm_ids == "A"])
    one = make_windows(df, ["x"], TARGET, 5, 3, issue_times=[pd.Timestamp("2024-01-02 06:00")])
    assert len(one) == 2


def test_time_split_has_no_overlap():
    start, end = pd.Timestamp("2024-01-01"), pd.Timestamp("2024-02-01")
    sp = TimeSplit.from_config(start, end, SplitConfig(train_ratio=0.6, val_ratio=0.2), "1h")
    times = pd.date_range(start, end, freq="1h", inclusive="left")
    part = sp.assign(times, pd.Timedelta("6h"))
    t = pd.Series(times)
    assert (t[part == "train"] + pd.Timedelta("6h")).max() <= sp.train_end
    assert t[part == "val"].min() >= sp.train_end
    assert t[part == "test"].min() >= sp.val_end
    assert (part == "gap").sum() > 0


def test_scaler_roundtrip(tmp_path):
    df = _frame()
    sc = StandardScaler(["x", "cap"]).fit(df)
    sc.save(tmp_path / "s.json")
    sc2 = StandardScaler.load(tmp_path / "s.json")
    pd.testing.assert_frame_equal(sc.transform(df), sc2.transform(df))
    assert abs(sc.transform(df)["x"].mean()) < 1e-9
