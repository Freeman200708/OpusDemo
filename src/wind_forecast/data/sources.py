"""数据接入层：统一的 DataSource 接口，屏蔽"合成数据"与"真实文件"的差异。

上层（预处理/特征/模型）只依赖本接口返回的标准 Schema（见 schema.py），
接入真实数据时只需新增/修改一个 DataSource 实现，不影响下游代码。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from wind_forecast.config import AppConfig
from wind_forecast.data import synthetic
from wind_forecast.data.schema import (
    ERA5_COLUMNS,
    FARM,
    FARM_COLUMNS,
    SCADA_COLUMNS,
    SEAS5_COLUMNS,
    TIME,
    validate_columns,
)
from wind_forecast.logging_utils import get_logger
from wind_forecast.utils.io import TABLE_SUFFIX, find_table, read_table, write_table

logger = get_logger(__name__)


class DataSource(ABC):
    """所有数据源返回的时间均为北京时间（naive），区间为 [start, end)。"""

    @abstractmethod
    def load_farms(self) -> pd.DataFrame: ...

    @abstractmethod
    def load_scada(self, farm_ids: list[str], start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...

    @abstractmethod
    def load_era5(self, farm_ids: list[str], start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...

    @abstractmethod
    def load_seas5(self, farm_ids: list[str], start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...


def _clip_time(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return df[(df[TIME] >= start) & (df[TIME] < end)].reset_index(drop=True)


class SyntheticDataSource(DataSource):
    """按 Schema 合成数据，按 (场站, 类型, 区间, 种子) 落盘缓存。"""

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.seed = cfg.project.seed
        self.cache_dir = cfg.data.cache_dir
        self._farms = synthetic.generate_farm_registry(cfg.data.n_farms_universe, self.seed)

    def load_farms(self) -> pd.DataFrame:
        return self._farms.copy()

    def _farm(self, fid: str) -> pd.Series:
        row = self._farms.loc[self._farms[FARM] == fid]
        if row.empty:
            raise KeyError(f"场站 {fid} 不在台账中（共 {len(self._farms)} 个场站）")
        return row.iloc[0]

    def _cached(self, kind: str, fid: str, start: pd.Timestamp, end: pd.Timestamp,
                build: Callable[[], pd.DataFrame]) -> pd.DataFrame:
        stem = self.cache_dir / kind / f"{fid}_{start:%Y%m%d}_{end:%Y%m%d}_s{self.seed}"
        if self.cfg.data.use_cache and (path := find_table(stem)) is not None:
            return read_table(path)
        df = build()
        if self.cfg.data.use_cache:
            write_table(df, stem.with_suffix(TABLE_SUFFIX))
        return df

    def _era5_one(self, fid: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        return self._cached("era5", fid, start, end,
                            lambda: synthetic.generate_era5(self._farm(fid), start, end, self.seed))

    def load_era5(self, farm_ids, start, end):
        return pd.concat([self._era5_one(f, start, end) for f in farm_ids], ignore_index=True)

    def load_scada(self, farm_ids, start, end):
        frames = [
            self._cached("scada", f, start, end, lambda f=f: synthetic.generate_scada(
                self._farm(f), self._era5_one(f, start, end), self.seed,
                self.cfg.data.synthetic, self.cfg.data.scada_freq))
            for f in farm_ids
        ]
        return pd.concat(frames, ignore_index=True)

    def load_seas5(self, farm_ids, start, end):
        frames = [
            self._cached("seas5", f, start, end, lambda f=f: synthetic.generate_seas5(
                self._farm(f), self._era5_one(f, start, end), self.seed))
            for f in farm_ids
        ]
        return pd.concat(frames, ignore_index=True)


class FileDataSource(DataSource):
    """读取真实数据。目录约定（parquet 或 csv 均可）::

        raw_dir/farms.csv
        raw_dir/scada/<farm_id>.parquet   # 10min 场站级 SCADA
        raw_dir/era5/<farm_id>.parquet    # 已插值到场站点位的 ERA5 逐时序列
        raw_dir/seas5/<farm_id>.parquet   # 已插值到场站点位的 SEAS5 月距平
    """

    def __init__(self, cfg: AppConfig):
        self.raw_dir: Path = cfg.data.raw_dir

    def load_farms(self) -> pd.DataFrame:
        path = find_table(self.raw_dir / "farms")
        if path is None:
            raise FileNotFoundError(f"未找到场站台账 {self.raw_dir / 'farms.csv'}")
        df = read_table(path)
        validate_columns(df, FARM_COLUMNS, "farms")
        return df

    def _load(self, kind: str, columns: list[str], farm_ids: list[str]) -> pd.DataFrame:
        frames = []
        for fid in farm_ids:
            path = find_table(self.raw_dir / kind / fid)
            if path is None:
                raise FileNotFoundError(f"缺少 {kind} 数据文件: {self.raw_dir / kind / fid}.parquet|csv")
            df = read_table(path)
            validate_columns(df, columns, f"{kind}/{fid}")
            frames.append(df[columns])
        return pd.concat(frames, ignore_index=True)

    def load_scada(self, farm_ids, start, end):
        return _clip_time(self._load("scada", SCADA_COLUMNS, farm_ids), start, end)

    def load_era5(self, farm_ids, start, end):
        return _clip_time(self._load("era5", ERA5_COLUMNS, farm_ids), start, end)

    def load_seas5(self, farm_ids, start, end):
        df = self._load("seas5", SEAS5_COLUMNS, farm_ids)
        return df[(df["issue_time"] < end)].reset_index(drop=True)


def build_source(cfg: AppConfig) -> DataSource:
    if cfg.data.source == "synthetic":
        return SyntheticDataSource(cfg)
    return FileDataSource(cfg)


def export_to_raw(cfg: AppConfig, source: DataSource) -> Path:
    """把任一数据源导出为 FileDataSource 目录约定，用于演示/联调真实数据接入路径。"""
    raw = cfg.data.raw_dir
    d = cfg.data
    farms = source.load_farms()
    raw.mkdir(parents=True, exist_ok=True)
    farms.to_csv(raw / "farms.csv", index=False)
    for kind, loader in (("scada", source.load_scada), ("era5", source.load_era5), ("seas5", source.load_seas5)):
        df = loader(d.farm_ids, d.start_ts, d.end_ts)
        for fid, g in df.groupby(FARM):
            write_table(g, raw / kind / f"{fid}{TABLE_SUFFIX}")
    logger.info("已导出 %d 个场站的原始数据到 %s", len(d.farm_ids), raw)
    return raw
