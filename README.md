# 风电功率预测 Demo 工程（Wind Power Forecast Demo）

本工程假设可以访问 **北京天润新能全国 100 个风电场 2018—2025 年的 SCADA 真实数据**，以及 **ERA5 再分析**、**SEAS5 季节预报**全量数据。在此前提下，搭建了一套包含三条预测链路的风电功率预测 Demo：

| 链路 | 业务定位 | 模型 | 核心诉求 |
|---|---|---|---|
| 超短期 `ultra_short` | 0~4h，15min 滚动 | **LightGBM / XGBoost** | 高时效：训练快、推理毫秒级、实况信息利用充分 |
| 短期 `short_term` | 0~72h（D+1~D+3） | **LSTM / GRU / TCN** | 长序列依赖：从 7 天历史序列中学习天气过程演变 |
| 多特征融合 `fusion` | 0~48h（日前） | **CNN-LSTM / Transformer** | 多源融合：SCADA + ERA5(NWP) + SEAS5 + 静态属性 + 日历 |

> **关于数据**：真实数据无法随仓库分发，所以工程内置了一个**严格遵循真实数据 Schema 的合成数据源**（`SyntheticDataSource`），默认使用它跑通全流程。接入真实数据时，在配置里把 `data.source` 改为 `file`，再按约定目录放好数据即可，下游代码无需改动（见[第 9 节](#9-真实数据接入指南)）。

---

## 目录

1. [快速开始](#1-快速开始)
2. [项目目录结构](#2-项目目录结构)
3. [技术栈选型](#3-技术栈选型)
4. [各模块职责](#4-各模块职责)
5. [代码逻辑流](#5-代码逻辑流)
6. [数据流：从数据接入到结果输出](#6-数据流从数据接入到结果输出)
7. [三类模型的差异：数据窗口 / 特征输入 / 预测粒度](#7-三类模型的差异数据窗口--特征输入--预测粒度)
8. [配置、可复现性、日志与测试](#8-配置可复现性日志与测试)
9. [真实数据接入指南](#9-真实数据接入指南)
10. [评估指标与 Demo 实测结果](#10-评估指标与-demo-实测结果)
11. [扩展与生产化建议](#11-扩展与生产化建议)

---

## 1. 快速开始

环境要求：Python ≥ 3.10（已在 3.13 / Windows 上验证），默认使用 CPU；有 CUDA 时会自动启用 GPU。

```powershell
# 1) 创建虚拟环境并安装依赖（CPU 版 torch 体积更小）
python -m venv .venv
.\.venv\Scripts\Activate.ps1            # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"                 # 或 pip install -r requirements.txt

# 2) 数据接入 + 质控 + 对齐（会预热缓存；加 --export 可导出为"真实数据目录格式"）
python -m wind_forecast prepare-data

# 3) 训练并评估三条链路（默认 3 场站 × 2024 全年，CPU 约 10 分钟）
python -m wind_forecast train --pipeline all
#    冒烟配置：2 场站 × 2 个月，1~2 分钟跑通
python -m wind_forecast train --pipeline all --config configs/smoke.yaml

# 4) 单链路 + 切换模型 + 临时覆盖参数
python -m wind_forecast train --pipeline ultra_short --set pipelines.ultra_short.model=xgboost
python -m wind_forecast train --pipeline short_term  --set pipelines.short_term.model=tcn
python -m wind_forecast train --pipeline fusion      --set pipelines.fusion.model=transformer --set pipelines.fusion.train.epochs=30

# 5) 加载已训练模型，在指定起报时刻生成预测
python -m wind_forecast predict --run-dir outputs/fusion/<run_id> --issue-time "2024-12-20 08:00"

# 6) 测试（-m "not slow" 可跳过端到端冒烟测试）
pytest
```

安装后也可以直接使用命令行入口 `wind-forecast train ...`，与 `python -m wind_forecast` 等价。

---

## 2. 项目目录结构

```text
OpusDemo/
├── README.md
├── pyproject.toml                 # 包元数据、依赖、pytest / ruff 配置
├── requirements.txt
├── configs/                       # ★ 统一集中的参数配置（唯一参数来源）
│   ├── default.yaml               #   默认：3 场站 × 2024 年，合成数据
│   ├── smoke.yaml                 #   冒烟/CI：_base_ 继承 default，仅覆盖规模参数
│   └── full.yaml                  #   生产示例：100 场站 × 2018—2025，真实文件数据
├── src/wind_forecast/
│   ├── __main__.py                # python -m wind_forecast 入口
│   ├── cli.py                     # 命令行：prepare-data / train / predict
│   ├── config.py                  # Pydantic 配置 Schema + YAML 继承 + --set 覆盖
│   ├── logging_utils.py           # 控制台日志 + 每次运行独立的 run.log + 计时
│   ├── physics.py                 # 风能物理公式：风速风向、空气密度、切变、功率曲线
│   ├── data/                      # —— 数据层 ——
│   │   ├── schema.py              #   数据契约：SCADA / ERA5 / SEAS5 / 场站台账字段
│   │   ├── sources.py             #   DataSource 抽象：Synthetic / File 两种实现 + 导出
│   │   ├── synthetic.py           #   按真实 Schema 合成 100 场站数据（物理一致、可复现）
│   │   ├── preprocess.py          #   SCADA 质控、重采样、短缺测插值、ERA5→NWP 代理、SEAS5 防泄露对齐
│   │   └── loader.py              #   装配"建模基础表"（场站×时刻 规则网格）
│   ├── features/                  # —— 特征层 ——
│   │   ├── engineering.py         #   日历 / 滞后 / 滚动 / 差分 / NWP 前瞻 / 未来目标
│   │   ├── windowing.py           #   滑动窗口样本（历史段 + 未来段 + 静态广播）
│   │   ├── scaler.py              #   可序列化标准化器（仅在训练期拟合）
│   │   └── split.py               #   按时间切分 train/val/test，并剔除跨切点样本
│   ├── models/                    # —— 模型层 ——
│   │   ├── gbdt.py                #   MultiHorizonGBDT：LightGBM/XGBoost 直接多步
│   │   ├── sequence.py            #   RNNForecaster(LSTM/GRU)、TCNForecaster
│   │   ├── fusion.py              #   CNNLSTMForecaster、TransformerForecaster
│   │   ├── registry.py            #   模型注册表：名称 → 构造函数 + 超参映射
│   │   └── trainer.py             #   TorchForecaster：屏蔽 NaN 的损失、早停、保存/加载
│   ├── pipelines/                 # —— 编排层 ——
│   │   ├── base.py                #   BasePipeline 模板流程：数据→训练→预测→评估→产物
│   │   ├── ultra_short.py         #   超短期链路
│   │   ├── deep.py                #   短期链路 / 融合链路（共享深度学习流程）
│   │   └── __init__.py            #   PIPELINES 注册表 + forecast_from_run 离线推理
│   ├── evaluation/
│   │   └── metrics.py             #   RMSE/MAE/准确率/技巧评分、分预见步指标
│   └── utils/
│       ├── seed.py                #   全局种子 + 按业务键派生的独立随机数发生器
│       └── io.py                  #   parquet/csv 读写（无 pyarrow 时自动降级）、运行目录
├── tests/                         # pytest：配置/数据/特征/模型单测 + 三链路端到端冒烟
├── data/                          # 运行时生成（已 gitignore）
│   ├── cache/                     #   合成数据缓存
│   └── raw/                       #   真实数据（或 --export 导出的样例）
└── outputs/                       # 运行产物（已 gitignore）
    ├── summary_latest.csv         #   最近一次 train 的三链路汇总
    └── <pipeline>/<时间戳_模型>/   #   每次运行一个独立目录，详见第 8 节
```

---

## 3. 技术栈选型

| 类别 | 选型 | 选型理由 |
|---|---|---|
| 语言 | Python ≥ 3.10 | 数据科学生态最完整；使用类型注解与 `from __future__ import annotations` |
| 数据处理 | **pandas + NumPy** | 时间序列重采样、分组滞后、对齐等操作成熟；滑窗用 `sliding_window_view` 零拷贝构造 |
| 科学计算 | SciPy | `lfilter` 高效生成 AR(1) 过程（合成数据） |
| 配置 | **YAML + Pydantic v2** | YAML 便于人读和版本管理；Pydantic 负责强类型校验、取值范围检查，并用 `extra="forbid"` 让拼错的字段立即报错 |
| 超短期模型 | **LightGBM**（默认）/ **XGBoost** | 表格特征上精度高、训练快、单次推理亚毫秒级；原生支持缺失值与类别特征（场站 ID）；树模型可解释（输出特征重要性） |
| 短期模型 | **PyTorch**：LSTM / GRU / TCN | LSTM/GRU 的门控机制适合长序列记忆；TCN 用膨胀因果卷积，感受野随层数指数增长，可以并行训练 |
| 融合模型 | **PyTorch**：CNN-LSTM / Transformer | CNN 提取多变量的局部耦合模式，再由 LSTM 建模时间演化；Transformer 用自注意力直接建立未来时刻与任意历史时刻、协变量之间的关联 |
| 存储 | Parquet（pyarrow）/ CSV 兜底 | 列式压缩、读写快；缺少 pyarrow 时自动降级为 CSV，保证可运行 |
| 模型持久化 | joblib（GBDT）、`torch.save`（网络 + 超参 + 训练历史） | 产物自描述，加载时无需原始配置即可重建网络 |
| 日志 | 标准库 `logging` | 零依赖；控制台 + 每次运行独立文件日志 |
| 测试 / 规范 | pytest、ruff | 单元测试 + 端到端冒烟；ruff 统一代码风格 |

---

## 4. 各模块职责

整体采用 **分层架构**：上层只依赖下层的接口和数据契约，不感知下层的具体实现。

```text
cli  ──►  pipelines（编排） ──►  models（算法）
                 │                   ▲
                 ▼                   │
               features（样本） ◄── data（接入/清洗/对齐） ◄── config / logging / utils（横切）
```

| 模块 | 职责 | 关键对象 |
|---|---|---|
| `config` | 定义全部参数的 Schema；加载 YAML（支持 `_base_` 继承）；应用命令行覆盖；把最终生效的配置快照写入运行目录 | `AppConfig`、`load_config`、`save_config` |
| `data.schema` | 数据契约：各数据源的字段名与单位。接入真实数据时，只需要对齐这里定义的字段 | `SCADA_COLUMNS`、`ERA5_COLUMNS`、`SEAS5_COLUMNS` |
| `data.sources` | **数据接入层**：统一的 `DataSource` 接口，屏蔽"合成数据"与"真实文件"的差异；带缓存 | `DataSource`、`SyntheticDataSource`、`FileDataSource` |
| `data.synthetic` | 按物理链路合成 ERA5 → SCADA → SEAS5，并注入限电、缺测、死值、离群点等真实问题 | `generate_*` |
| `data.preprocess` | **清洗与对齐**：规则化时间网格、物理范围与死值质控、降采样、短缺测插值；ERA5 派生量与 NWP 代理；SEAS5 按发布时间对齐，防止信息泄露 | `clean_scada`、`prepare_era5`、`attach_seas5` |
| `data.loader` | 把多源数据装配成"建模基础表"，并生成 `p_pu`（输入）与 `target_pu`（监督目标） | `build_base_frame`、`BaseFrame` |
| `features.engineering` | 表格特征：滞后、滚动统计、差分、日历、t+h 时刻的 NWP 前瞻、未来目标 | `add_lag_features`、`lead_features` |
| `features.windowing` | 序列样本：单场站内滑窗，历史段 / 未来段 / 静态特征拼接，缺测过滤 | `make_windows`、`WindowedDataset` |
| `features.split` / `scaler` | 按时间切分（剔除目标窗口跨越切点的样本）；只在训练期拟合标准化器 | `TimeSplit`、`StandardScaler` |
| `models.*` | 纯算法实现，不依赖 pandas 和业务字段；通过注册表按名称构造 | `MultiHorizonGBDT`、`TorchForecaster`、`build_model` |
| `pipelines.*` | **编排层**：模板方法模式。基类固化"数据→训练→预测→评估→产物"流程，子类只实现 `fit` / `predict_at` / `load_artifacts` | `BasePipeline`、`PIPELINES` |
| `evaluation.metrics` | 统一评估口径，包括持续法基线、技巧评分、分预见步指标 | `evaluate_predictions` |
| `cli` | 参数解析与命令分发，不含业务逻辑 | `main` |

---

## 5. 代码逻辑流

### 5.1 训练命令的调用链

```mermaid
sequenceDiagram
    autonumber
    participant CLI as cli.main
    participant CFG as config.load_config
    participant P as BasePipeline.run
    participant L as data.loader
    participant S as Pipeline子类
    participant M as models
    participant E as evaluation
    CLI->>CFG: 加载 YAML(_base_) + --set 覆盖 + Pydantic 校验
    CLI->>P: PIPELINES[name](cfg).run()
    P->>P: set_seed / 创建运行目录 / 挂载 run.log / 写 config.yaml、meta.json
    P->>L: build_base_frame(cfg, freq)
    L-->>P: BaseFrame(建模基础表, 场站台账, QC统计)
    P->>P: TimeSplit.from_config（按时间切 train/val/test）
    P->>S: fit(base, split, run_dir)
    S->>S: 特征工程 / 标准化 / 滑窗
    S->>M: 训练（GBDT 逐步早停 / Torch 早停 + 学习率衰减）
    S-->>P: 保存模型产物，返回测试集起报时刻
    P->>S: predict_at(base, test_issue_times)
    S-->>P: 长表预测结果
    P->>P: finalize：裁剪到 [0,1]、加持续法基线、换算 MW
    P->>E: evaluate_predictions / per_horizon_metrics
    P-->>CLI: RunResult（汇总写入 summary_latest.csv）
```

### 5.2 设计要点

- **模板方法模式**：`BasePipeline.run()` 统一负责种子、目录、日志、评估、落盘，三条链路的差异只在 `fit` / `predict_at` 两个方法里。新增链路只需新写一个子类并在 `PIPELINES` 中注册。
- **训练与推理共用同一套代码**：测试集评估和 `predict` 命令都调用同一个 `predict_at(base, issue_times)`，从结构上避免"训练/线上特征不一致"。端到端测试会断言两者输出完全一致。
- **策略可替换**：数据源（`DataSource`）、GBDT 后端（`lightgbm|xgboost`）、网络结构（注册表）都只需在配置里切换。
- **短期与融合链路共享 `_TorchPipeline`**：两者的流程完全相同（标准化 → 滑窗 → 训练 → 推理），差别只在 `window_spec()` 返回的 (历史特征, 未来特征, 静态特征)。

---

## 6. 数据流：从数据接入到结果输出

```mermaid
flowchart TB
    subgraph S1[① 数据接入 data.sources]
        A1[场站台账 farms<br/>容量/轮毂高/海拔/经纬度/功率曲线参数]
        A2[SCADA 10min<br/>风速/风向/有功/温度/限电标志]
        A3[ERA5 1h<br/>u/v100、u/v10、t2m、sp]
        A4[SEAS5 月尺度<br/>起报月×预见期 风速/气温距平]
    end
    subgraph S2[② 清洗与对齐 data.preprocess]
        B1[规则化时间网格 + 去重]
        B2[质控: 物理越限 / 死值 / 限电标记]
        B3[降采样到建模分辨率<br/>15min 或 1h，风向按 sin/cos 平均]
        B4[仅插值 ≤N 步的短缺测]
        B5[ERA5 派生: 风速/风向/切变/空气密度<br/>叠加 AR 误差作为 NWP 代理 → 插值到网格]
        B6[SEAS5 按 t−发布延迟 匹配起报月与预见期]
    end
    subgraph S3[③ 建模基础表 data.loader]
        C1[场站 × 时刻 规则网格<br/>SCADA + nwp_* + seas5_* + 静态 + 日历<br/>p_pu 输入 / target_pu 目标 限电置 NaN]
    end
    subgraph S4[④ 特征工程与样本构造 features]
        D1[超短期: 滞后/滚动/差分 + 当前 NWP + t+h NWP<br/>→ 每个 h 一张表格]
        D2[短期: 标准化 → 168h 历史滑窗<br/>→ B×168×10]
        D3[融合: 标准化 → 72h 历史 + 48h 未来 + 静态广播<br/>→ B×120×24]
    end
    subgraph S5[⑤ 训练 models]
        E1[16 个 LightGBM/XGBoost<br/>直接多步]
        E2[LSTM/GRU/TCN<br/>MIMO 输出 72 步]
        E3[CNN-LSTM/Transformer<br/>未来段逐位置输出 48 步]
    end
    subgraph S6[⑥ 预测与后处理 pipelines]
        F1[predict_at 起报时刻 → N×H]
        F2[长表化 + 裁剪 0~1 + 持续法基线 + 标幺值×容量=MW]
    end
    subgraph S7[⑦ 结果输出 outputs]
        G1[predictions_test.csv / forecasts/*.csv]
        G2[metrics.json / metrics_by_horizon.csv]
        G3[模型 + scaler + 配置快照 + run.log]
    end
    A1 & A2 & A3 & A4 --> S2
    B1 --> B2 --> B3 --> B4
    A3 --> B5
    A4 --> B6
    B4 & B5 & B6 --> C1
    C1 --> D1 --> E1
    C1 --> D2 --> E2
    C1 --> D3 --> E3
    E1 & E2 & E3 --> F1 --> F2 --> S7
```

各阶段的数据形态（以默认配置 3 场站 × 2024 年为例）：

| 阶段 | 产物 | 规模 / 形状 | 关键处理 |
|---|---|---|---|
| ① 接入 | SCADA / ERA5 / SEAS5 原始表 | SCADA ≈ 15.7 万行（10min）；ERA5 ≈ 2.6 万行（1h） | 统一的 Schema 校验 `validate_columns` |
| ② 清洗 | 规则网格 SCADA | 每场站 52704 个 10min 点 | 缺测约 1%、越限约 100 点、死值、限电占比约 2.4%（日志逐场站输出） |
| ③ 基础表 | `BaseFrame.frame` | 15min：105408×30；1h：26352×30 | 有效目标约 96.5%（限电和缺测已屏蔽） |
| ④ 样本 | 表格 / 张量 | 超短期 h=1 训练样本约 7.1 万行×46 特征；短期 `(N,168,10)`；融合 `(N,120,24)` | 标准化器只在训练期拟合；窗口缺测率 >10% 的样本丢弃 |
| ⑤ 训练 | 模型 | 16 个 GBDT 模型 / 约 6~7 万参数的网络 | 验证集早停 |
| ⑥⑦ 输出 | 长表 | 每行 = (场站, 起报时刻, 预见步)，包含真实值、预测值、持续法值（标幺值与 MW） | 物理裁剪 |

### 关键的防泄露设计

| 风险 | 处理方式 |
|---|---|
| 训练/测试时间重叠 | `TimeSplit` 按起报时刻切分，**目标窗口跨越切点的样本被标为 `gap` 并丢弃** |
| 标准化使用了未来统计量 | `StandardScaler` 只在 `time < train_end` 的数据上拟合 |
| ERA5 是"事后"再分析 | 用作未来协变量时叠加 AR(1) 相对误差（`data.nwp_proxy_error_std`）作为 NWP 代理；生产环境替换为真实 NWP |
| SEAS5 发布延迟 | 每月 1 日起报、约 5 日发布：用 `t − 5天` 所在月作为起报月，2 月 3 日只能用 1 月起报的产品（有单测覆盖） |
| 滞后/滑窗跨场站 | 所有 shift/rolling/滑窗都在 `groupby(farm_id)` 内进行（有单测覆盖） |
| 限电数据污染目标 | 限电时段的 `target_pu = NaN`，GBDT 中丢弃这些样本，网络训练使用 `masked_mse` 屏蔽 |

---

## 7. 三类模型的差异：数据窗口 / 特征输入 / 预测粒度

### 7.1 对比总表

| 维度 | 超短期 `ultra_short` | 短期 `short_term` | 多特征融合 `fusion` |
|---|---|---|---|
| **模型** | LightGBM / XGBoost | LSTM / GRU / TCN | CNN-LSTM / Transformer |
| **预测粒度（分辨率）** | **15min** | **1h** | **1h** |
| **预测范围** | 0~4h（16 步） | 0~72h（72 步） | 0~48h（48 步） |
| **历史数据窗口** | 短：最近 4h（滞后 1~16 步 + 4/8/16 步滚动统计），压缩成标量特征 | **长：168h（7 天）完整序列**，逐时刻输入 | 中：72h 历史序列 **+ 48h 未来段** |
| **输入形态** | 表格：每个起报时刻一行，46 维 | 张量 `(B, 168, 10)` | 张量 `(B, 120, 24)`（120 = 72 + 48） |
| **SCADA 实况** | ✔ 当前值 + 滞后 + 滚动均值/标准差 + 差分（核心信息） | ✔ 功率、风速的完整历史序列 | ✔ 功率、风速、气温（只出现在历史段，未来段置 0） |
| **ERA5 / NWP** | ✔ 起报时刻值 + **t+h 时刻的预报值**（`*_lead`） | ✔ 历史段（风速、风向、空气密度） | ✔ **历史 + 未来全段**：100m/10m 风速、风向、密度、切变、气温 |
| **SEAS5 季节预报** | ✘ | ✘ | ✔ 风速/气温月距平与集合离散度（提供月尺度的背景偏差） |
| **静态属性** | 场站类别特征 `farm_cat` | ✘ | ✔ 容量、轮毂高、海拔、经纬度、额定风速（全程广播） |
| **日历** | ✔ 起报时刻的日/年周期 sin/cos | ✔ 历史段 | ✔ 历史 + 未来段 |
| **多步策略** | **直接法**：每个预见步一个模型，共 16 个 | **MIMO**：最后隐状态 → 全连接一次输出 72 步 | **逐位置**：在未来段的每个位置输出对应步 |
| **样本构造** | `shift(-h)` 生成目标；起报时刻逐 15min 滚动 | 滑窗，步长 `stride=2` | 滑窗，步长 `stride=2`，加 `is_future` 指示位 |
| **训练开销（实测）** | 约 75s（16 个模型） | 约 45s/epoch | 约 30s/epoch |
| **单次起报推理（实测）** | **约 0.5 ms** | 约 2.5 ms | 约 1.4 ms |
| **典型业务场景** | 实时调度、AGC、15min 滚动上报 | 日前/周内计划、检修安排 | 日前交易申报、需要多源信息的精细化预测 |

### 7.2 三种输入结构示意

```text
超短期（每个预见步 h 一张表，行 = 起报时刻 t）
  [farm_cat, p_pu(t), ws(t), nwp(t), p_pu(t-1..t-16), rmean/rstd(4,8,16), diff, 日历(t), nwp(t+h)] ──► GBDT_h ──► p̂(t+h)

短期（只有历史段，长度 L=168）
  t-167 ─────────────────────────────── t
  [p_pu, ws, nwp_ws100, nwp_wd, rho, 日历] × 168  ──► LSTM/GRU/TCN ──► 最后时刻表示 ──► FC ──► p̂(t+1..t+72)

融合（历史段 L=72 + 未来段 H=48，特征按可用性分组）
  t-71 ──────────── t │ t+1 ──────────── t+48
  SCADA 观测       ████│░░░░(置0)            ← 只在历史段可观测
  NWP/SEAS5/日历   ████│█████████████        ← 起报时刻即已知
  静态属性         ████│█████████████        ← 广播
  is_future        0000│1111111111111
                       └─► CNN-LSTM / Transformer ─► 取未来段 48 个位置 ─► p̂(t+1..t+48)
```

### 7.3 为什么这样划分

- **超短期**的可预报性主要来自"惯性"，也就是最新的 SCADA 实况。GBDT 擅长利用人工构造的滞后/滚动特征，训练和推理都很快，适合每 15 分钟滚动一次。直接法让每一步都有专属模型，不会有递归误差累积。实测 Top 特征依次是 `nwp_ws100`、`nwp_ws100_lead`、`p_pu`、`wind_speed`，说明模型同时利用了实况和 NWP。
- **短期**的重点是长序列依赖建模：用 7 天历史让网络学习天气过程的演变规律（日变化、天气系统过境的周期等）。按需求，这条链路**不使用未来 NWP**，定位是"纯时序长依赖"能力的基线。实测它明显优于持续法，但弱于融合链路，这符合物理常识：72h 尺度的可预报性主要来自 NWP。
- **融合**把"只能观测过去的量"和"已知未来的量"放在同一条时间轴上，由网络学习它们之间的交互：CNN 提取局部的多变量耦合（比如风速突变引起的功率爬坡），LSTM/自注意力负责时间依赖；SEAS5 提供月尺度偏差背景，静态属性让一个全局模型适配多个场站。

> 三条链路构成"**超短期 → 融合/日前 → 短期/周内**"的接力：分预见步的指标显示，融合模型在第 1 小时不如持续法（技巧评分 −0.21），而超短期 GBDT 在 0~4h 的技巧评分 > 0.5。业务上应按预见期组合各链路的输出。

---

## 8. 配置、可复现性、日志与测试

### 8.1 统一集中的参数配置

- **唯一的参数来源**：数据范围、质控阈值、窗口长度、预测步数、网络结构、训练超参全部写在 `configs/*.yaml`，代码里没有散落的魔法数字。
- **强校验**：`config.py` 用 Pydantic 定义 Schema。未知字段、非法模型名、`train_ratio + val_ratio ≥ 1`、`d_model` 不能被 `n_heads` 整除等错误会在启动时直接报出。
- **继承**：`_base_: default.yaml` 会深度合并父配置，`smoke.yaml` / `full.yaml` 只需要写差异部分。
- **命令行覆盖**：`--set a.b.c=value`（可重复），value 按 YAML 解析，所以 `--set data.farm_ids=[WF001,WF010]` 也可以用。
- **配置快照**：每次运行把最终生效的完整配置写入 `run_dir/config.yaml`，`predict` 命令直接复用它。

### 8.2 可复现的运行流程

| 手段 | 实现 |
|---|---|
| 全局种子 | `utils.seed.set_seed`：Python / NumPy / PyTorch（含 CUDA），可选确定性算子 |
| 数据合成可复现 | `derived_rng(seed, farm_id, kind)` 根据业务键派生独立的随机数发生器，与调用顺序无关；按场站增量生成、并行生成时结果都不变 |
| 模型可复现 | GBDT 的 `random_state = seed + h`；DataLoader 打乱使用固定种子的 `torch.Generator` |
| 产物自描述 | 运行目录包含配置快照、`meta.json`（链路/模型/版本）、模型、标准化器、窗口规格 |
| 一键复跑 | `python -m wind_forecast train --config outputs/<pipeline>/<run_id>/config.yaml --pipeline <pipeline>` |

### 8.3 日志与运行产物

日志格式为 `时间 | 级别 | 模块 | 消息`，同时输出到控制台和对应运行目录下的 `run.log`。日志内容覆盖：数据规模、逐场站质控统计、时间切分、样本规模与张量形状、逐 epoch 损失（`*` 表示最优）、早停、Top 特征、测试结果与推理时延。

```text
outputs/<pipeline>/<YYYYmmdd_HHMMSS>_<model>/
├── config.yaml              # 生效配置快照
├── meta.json                # 链路名 / 模型名 / 版本
├── run.log                  # 本次运行的完整日志
├── model.joblib | model.pt  # 模型
├── scaler.json              # （深度链路）标准化参数
├── window_spec.json         # （深度链路）特征顺序与序列长度
├── feature_importance.csv   # （超短期）特征重要性
├── training_history.csv     # （深度链路）逐 epoch 损失与学习率
├── metrics.json             # 总体 / 持续法 / 逐场站指标、QC 统计、推理时延
├── metrics_by_horizon.csv   # 分预见步指标
├── predictions_test.csv     # 测试集逐 (场站, 起报时刻, 预见步) 的预测值与真实值
└── forecasts/forecast_*.csv # predict 命令的输出
```

### 8.4 测试

```text
tests/
├── test_config.py     # 默认配置可加载、_base_ 继承、--set 覆盖、未知字段/非法取值报错
├── test_data.py       # 100 场站台账、合成可复现、物理一致性、质控（越限/死值）、
│                      # 短缺测插值、SEAS5 发布延迟对齐、Synthetic↔File 数据源往返一致
├── test_features.py   # 滞后不跨场站不泄露、前瞻/目标对齐、滑窗形状与对齐、
│                      # 融合窗口屏蔽未来观测、缺测过滤、时间切分无重叠、scaler 往返
├── test_models.py     # 5 种网络输出形状、TCN 因果性、masked_mse、
│                      # Torch 训练收敛+保存加载、LightGBM/XGBoost 多步+持久化
└── test_pipelines.py  # [slow] 3 链路 × 2 模型端到端：产物齐全、预测范围合法、
                       # predict 命令与测试集预测逐值一致
```

共 37 个用例。`pytest` 运行全部（约 1 分钟），`pytest -m "not slow"` 只跑单元测试。

---

## 9. 真实数据接入指南

把 `data.source` 设为 `file`（参考 `configs/full.yaml`），并按以下目录放置数据（parquet 或 csv 均可）：

```text
data/raw/
├── farms.csv                  # 场站台账
├── scada/WF001.parquet ...    # 10min 场站级 SCADA
├── era5/WF001.parquet  ...    # 已插值到场站点位的 ERA5 逐时序列
└── seas5/WF001.parquet ...    # 已插值到场站点位的 SEAS5 月距平
```

| 数据 | 必需字段（单位） | 说明 |
|---|---|---|
| farms | `farm_id, farm_name, province, lat, lon, capacity_mw, hub_height_m, elevation_m, rated_ws, cut_in_ws, cut_out_ws, design_mean_ws, prevailing_dir_deg` | 来自场站台账和可研资料 |
| SCADA | `time, farm_id, wind_speed(m/s), wind_direction(°), active_power(MW), ambient_temp(℃), curtailment_flag(0/1)` | 由风机级数据聚合到场站级；限电标志来自调度指令或 AGC 记录 |
| ERA5 | `time, farm_id, u100, v100, u10, v10 (m/s), t2m (K), sp (Pa)` | 从 CDS 下载的 NetCDF 用 xarray 做双线性插值到场站经纬度后落盘（这一步属于离线 ETL，未包含在本工程内） |
| SEAS5 | `farm_id, issue_time, lead_month, ws100_anom(相对), t2m_anom(K), ws100_spread` | 对集合成员求平均得到距平，标准差作为离散度 |

可以先执行 `python -m wind_forecast prepare-data --export`，把合成数据导出成上面的目录格式作为样例参考。`test_data.py` 会验证"合成源"和"文件源"产出的建模基础表逐值一致。

时间约定：统一使用北京时间（naive datetime），SCADA 时间戳表示统计区间的起点，区间为左闭右开 `[start, end)`。

---

## 10. 评估指标与 Demo 实测结果

所有指标都以 **装机容量归一化的标幺值** 计算，跨场站可比：

- **准确率**（国内电网考核常用口径）：\( C_R = \left(1 - \sqrt{\frac{1}{n}\sum\left(\frac{P_M - P_P}{Cap}\right)^2}\right) \times 100\% \)，即 \((1-\text{nRMSE})\times 100\%\)
- **技巧评分**：\( \text{Skill} = 1 - \text{RMSE}_{model} / \text{RMSE}_{persistence} \)，大于 0 表示优于持续法基线
- 另外输出 MAE、Bias、相关系数，以及逐场站、逐预见步的指标

默认配置（3 场站，2024 年；训练 1/1~9/13、验证 ~11/7、测试 ~12/31）在 CPU 上的实测结果：

| 链路 | 模型 | RMSE | MAE | 准确率 | 持续法准确率 | 技巧评分 | 单次起报推理 |
|---|---|---|---|---|---|---|---|
| 超短期 0~4h @15min | LightGBM | 0.067 | 0.038 | **93.3%** | 86.0% | 0.52 | 0.5 ms |
| 短期 0~72h @1h | LSTM | 0.240 | 0.177 | 76.0% | 70.1% | 0.20 | 2.5 ms |
| 融合 0~48h @1h | CNN-LSTM | 0.108 | 0.068 | **89.2%** | 70.7% | 0.63 | 1.4 ms |

> 以上数字来自合成数据，用于验证流程是否正确、各链路的相对表现是否合理，**不代表真实场站的精度水平**。三条链路的预测范围不同，准确率不能直接横向比较，应结合 `metrics_by_horizon.csv` 按预见期来看。

---

## 11. 扩展与生产化建议

**扩展方式**

- 新增网络：在 `models/` 实现一个 `nn.Module(n_features, horizon, **kw)`，在 `registry._BUILDERS` 和 `build_kwargs` 中注册，然后放开 `config.py` 中对应的 `Literal` 取值。
- 新增链路：继承 `BasePipeline`，实现 `fit` / `predict_at` / `load_artifacts`，在 `pipelines.PIPELINES` 中注册，并在 `config.py` 中增加对应的配置段。
- 新增数据源（如数据库、Kafka 实时流）：实现 `DataSource` 的 4 个方法，并在 `build_source` 中注册。

**生产化建议**

1. **真实 NWP 替换 ERA5 代理**：接入多源 NWP（如 ECMWF-HRES、GFS、国内中尺度模式），按起报批次组织数据，避免使用"最新一期"造成泄露。
2. **全量数据训练**：100 场站 × 8 年的 15min 数据约 2800 万行，建议把特征工程迁移到 Polars/Spark 或按场站分片；深度学习改用流式 Dataset 加多卡训练。
3. **概率预测**：GBDT 使用分位数损失，网络输出分位数或分布参数，为交易和备用容量决策提供区间预测。
4. **链路组合**：按预见期加权或用 stacking 融合三条链路，0~4h 以超短期为主，4h 以后逐步过渡到融合模型。
5. **在线推理**：`predict_at` 已与训练共用代码，可以封装成 FastAPI 服务；推理时只需加载最近 `lookback` 窗口和最新一期 NWP。
6. **MLOps**：接入 MLflow 做实验追踪，用 DVC 管理数据版本，在 CI 中运行 `pytest -m "not slow"` 和 `ruff`。
