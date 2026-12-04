"""命令行入口。

    python -m wind_forecast prepare-data [--export]
    python -m wind_forecast train --pipeline all
    python -m wind_forecast predict --run-dir outputs/ultra_short/<run_id> --issue-time "2024-12-20 08:00"

所有子命令共享 --config 与 --set key.path=value（可重复）。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from wind_forecast.config import PIPELINE_NAMES, load_config
from wind_forecast.logging_utils import get_logger, setup_logging

logger = get_logger("cli")


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="configs/default.yaml", help="YAML 配置文件路径")
    common.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="覆盖配置项，如 --set pipelines.short_term.model=gru")

    parser = argparse.ArgumentParser(prog="wind_forecast", description="风电功率预测 Demo")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare-data", parents=[common], help="数据接入 + 质控 + 对齐，预热缓存")
    p.add_argument("--export", action="store_true", help="同时按 FileDataSource 目录约定导出到 data.raw_dir")

    t = sub.add_parser("train", parents=[common], help="训练 + 测试集评估 + 产物落盘")
    t.add_argument("--pipeline", choices=[*PIPELINE_NAMES, "all"], default="all")

    f = sub.add_parser("predict", parents=[common], help="加载已训练模型，在指定起报时刻输出预测")
    f.add_argument("--run-dir", required=True, type=Path)
    f.add_argument("--issue-time", required=True, help='起报时刻，如 "2024-12-20 08:00"')
    f.add_argument("--output", type=Path, default=None, help="预测结果 CSV，默认写入 run-dir/forecasts/")
    return parser


def cmd_prepare(args) -> int:
    from wind_forecast.data.loader import build_base_frame
    from wind_forecast.data.sources import build_source, export_to_raw

    cfg = load_config(args.config, args.overrides)
    source = build_source(cfg)
    freqs = dict.fromkeys(cfg.pipeline(n).freq for n in PIPELINE_NAMES)
    for freq in freqs:
        base = build_base_frame(cfg, freq, source)
        logger.info("[%s] 建模基础表预览:\n%s", freq, base.frame.head(3).T.to_string())
    if args.export:
        export_to_raw(cfg, source)
    return 0


def cmd_train(args) -> int:
    from wind_forecast.pipelines import PIPELINES

    cfg = load_config(args.config, args.overrides)
    names = PIPELINE_NAMES if args.pipeline == "all" else (args.pipeline,)
    results = [PIPELINES[n](cfg).run() for n in names]

    rows = [{
        "pipeline": r.pipeline, "model": r.model,
        "RMSE": r.metrics["overall"]["rmse"], "MAE": r.metrics["overall"]["mae"],
        "准确率%": r.metrics["overall"]["accuracy_pct"],
        "持续法准确率%": r.metrics["persistence_baseline"]["accuracy_pct"],
        "技巧评分": r.metrics["overall"]["skill_vs_persistence"],
        "推理ms/次": r.metrics["inference_ms_per_issue_time"],
        "run_dir": str(r.run_dir),
    } for r in results]
    summary = pd.DataFrame(rows)
    out = cfg.project.output_dir / "summary_latest.csv"
    summary.to_csv(out, index=False, encoding="utf-8-sig")
    logger.info("三链路汇总（%s）:\n%s", out, summary.drop(columns="run_dir").round(4).to_string(index=False))
    return 0


def cmd_predict(args) -> int:
    from wind_forecast.pipelines import forecast_from_run

    pred = forecast_from_run(args.run_dir, args.issue_time, args.overrides)
    out = args.output or args.run_dir / "forecasts" / f"forecast_{pd.Timestamp(args.issue_time):%Y%m%d_%H%M}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out, index=False)
    cols = ["farm_id", "target_time", "lead_time", "y_pred_mw", "y_true_mw"]
    preview = pred[cols].head(8).round({"y_pred_mw": 2, "y_true_mw": 2}).to_string(index=False)
    logger.info("预测已写入 %s，共 %d 行；前 8 行:\n%s", out, len(pred), preview)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    level = "INFO"
    try:
        level = load_config(args.config, args.overrides).project.log_level
    except Exception:  # noqa: BLE001  predict 子命令可能不依赖默认配置
        pass
    setup_logging(level)
    handlers = {"prepare-data": cmd_prepare, "train": cmd_train, "predict": cmd_predict}
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
