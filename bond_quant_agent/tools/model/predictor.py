# -*- coding: utf-8 -*-
"""
模型预测工具
============
使用已训练模型对新数据进行预测。
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
from pathlib import Path
from datetime import datetime

from bond_quant_agent.tools.base import BaseTool, ToolMeta, ToolParameter, ToolResult


class PredictTool(BaseTool):
    """模型预测工具（供 LLM 调用）"""

    meta = ToolMeta(
        name="predictor",
        version="2.1.0",
        category="model",
        description="使用已训练模型对新数据进行预测。先加载数据，然后自动生成技术因子，加载模型并输出预测结果。",
        author="core",
    )

    def __init__(self):
        super().__init__()

    @property
    def parameters(self):
        return [
            ToolParameter(
                name="data_file",
                description="预测数据 CSV 文件路径（需包含 close/open/high/low/volume 等价格列）",
                type="string",
                required=True,
            ),
            ToolParameter(
                name="model_path",
                description="已训练的模型文件路径（.pkl 文件）",
                type="string",
                required=True,
            ),
            ToolParameter(
                name="output_dir",
                description="预测结果输出目录（默认：temporal_data/predictions）",
                type="string",
                required=False,
            ),
        ]

    def execute(self, **kwargs) -> ToolResult:
        data_file = kwargs.get("data_file") or ""
        model_path = kwargs.get("model_path") or ""
        output_dir = kwargs.get("output_dir") or "temporal_data/predictions"

        if not data_file:
            return ToolResult(
                success=False,
                message="",
                error="需要提供 data_file 参数",
            )
        if not model_path:
            return ToolResult(
                success=False,
                message="",
                error="需要提供 model_path 参数",
            )

        try:
            # 1. 加载数据
            print(f"\n[PredictTool] 步骤 1/4: 加载数据 - {data_file}")
            df = pd.read_csv(data_file)
            print(f"  数据形状: {df.shape}")

            # 2. 生成技术因子
            print(f"\n[PredictTool] 步骤 2/4: 生成技术因子")
            from bond_quant_agent.tools.factor.technical_factors import TechnicalFactors
            tech_factors = TechnicalFactors()
            factors_df = tech_factors.calculate_all_technical_factors(df)
            n_before = len(factors_df)
            factors_df = factors_df.dropna()
            n_after = len(factors_df)
            print(f"  因子列数: {len(factors_df.columns)}, 有效行数: {n_before} -> {n_after}")

            if len(factors_df) == 0:
                return ToolResult(
                    success=False,
                    message="",
                    error="因子数据为空，无法预测。请检查数据是否包含 close/open/high/low/volume 列",
                )

            # 3. 加载模型
            print(f"\n[PredictTool] 步骤 3/4: 加载模型 - {model_path}")
            from .gbdt_model import GBDTModel
            model = GBDTModel()
            if not model.load_model(model_path):
                return ToolResult(
                    success=False,
                    message="",
                    error=f"模型加载失败: {model_path}",
                )

            # 4. 执行预测
            print(f"\n[PredictTool] 步骤 4/4: 执行预测")
            predictions = model.predict(factors_df.values)

            predict_up = int(predictions.sum())
            predict_down = int(len(predictions) - predict_up)
            up_ratio = round(predict_up / len(predictions) * 100, 2)

            print(f"  看涨: {predict_up}, 看跌: {predict_down}, 看涨比例: {up_ratio}%")

            # 5. 保存结果
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)

            result_df = factors_df.copy()
            result_df["prediction"] = predictions
            # predictions 为 numpy 数组，无 .map()，需先转为 Series
            result_df["signal"] = pd.Series(predictions).map({0: "看跌", 1: "看涨"})

            result_csv = output_path / "prediction_result.csv"
            result_df.to_csv(result_csv, index=False, encoding="utf-8-sig")
            print(f"  结果已保存: {result_csv}")

            return ToolResult(
                success=True,
                message=f"预测完成，共 {len(predictions)} 条",
                data={
                    "total_samples": len(predictions),
                    "up_signals": predict_up,
                    "down_signals": predict_down,
                    "up_ratio_pct": up_ratio,
                    "result_file": str(result_csv),
                    "num_features": len(factors_df.columns),
                },
            )

        except Exception as e:
            import traceback
            return ToolResult(
                success=False,
                message="",
                error=f"预测失败: {str(e)}\n{traceback.format_exc()}",
            )
