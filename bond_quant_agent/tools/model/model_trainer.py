# -*- coding: utf-8 -*-
"""
模型训练工具
============
训练 GBDT 量化预测模型，支持模型比较与选择。
RNN 等时序模型的训练与调优由 ML_SG 建模工作流（run_ml）负责。
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from pathlib import Path
from datetime import datetime

from bond_quant_agent.core.config import global_config
from bond_quant_agent.tools.base import BaseTool, ToolMeta, ToolParameter, ToolResult


# 允许的评分指标（与交叉验证 / 调优工具 / 冠军选优口径一致）
_SCORING_CHOICES = ("accuracy", "precision", "recall", "f1", "roc_auc")


class ModelTrainerTool(BaseTool):
    """模型训练工具（供 LLM 调用）"""

    meta = ToolMeta(
        name="model_trainer",
        version="2.1.0",
        category="model",
        description="训练债券预测模型（GBDT），支持模型比较与选择。在因子准备好后使用。"
                    "RNN 等时序模型的训练与调优请走 run_ml 建模工作流。",
        author="core",
    )

    def __init__(self):
        super().__init__()

    @property
    def parameters(self):
        return [
            ToolParameter(
                name="action",
                description="操作类型",
                type="string",
                required=True,
                enum=["train_gbdt", "compare"],
            ),
            ToolParameter(
                name="data_file",
                description="训练数据文件路径（CSV，包含特征和标签）",
                type="string",
                required=True,
            ),
            ToolParameter(
                name="target_column",
                description="目标列名（如 'target_return'）",
                type="string",
                required=True,
            ),
            ToolParameter(
                name="scoring",
                description="比较评分指标（action=compare 时使用，默认 accuracy）",
                type="string",
                required=False,
                enum=["accuracy", "precision", "recall", "f1", "roc_auc"],
            ),
        ]

    def execute(self, **kwargs) -> ToolResult:
        action = kwargs.get("action") or "train_gbdt"
        data_file = kwargs.get("data_file") or ""
        target_column = kwargs.get("target_column") or ""
        scoring = (kwargs.get("scoring") or "accuracy").strip().lower()

        if not data_file or not target_column:
            return ToolResult(
                success=False,
                message="",
                error="需要提供 data_file 和 target_column",
            )

        if scoring not in _SCORING_CHOICES:
            return ToolResult(
                success=False,
                message="",
                error=f"不支持的评分指标：{scoring}，可选 " + " / ".join(_SCORING_CHOICES),
            )

        try:
            # 加载数据
            df = pd.read_csv(data_file)
            df = df.dropna()
            y = df[target_column].values
            X = df.drop(columns=[target_column]).select_dtypes(include=[np.number]).values

            if action == "train_gbdt":
                from .gbdt_model import GBDTModel
                model = GBDTModel()
                # 按时序切分：前 80% 训练、后 20% 留出评估，避免样本内指标虚高
                split_idx = int(len(X) * 0.8)
                if split_idx <= 0 or split_idx >= len(X):
                    return ToolResult(
                        success=False,
                        message="",
                        error=f"样本量不足以做时序切分（共 {len(X)} 条）",
                    )
                model.fit(X[:split_idx], y[:split_idx])
                metrics = model.evaluate(X[split_idx:], y[split_idx:])
                feature_names = list(df.drop(columns=[target_column]).select_dtypes(include=[np.number]).columns)
                importance = model.get_feature_importance(feature_names)
                # 保存模型到磁盘：__file__ 在 tools/model/，需 4 层 parent 到项目根
                output_dir = Path(__file__).parent.parent.parent.parent / "Database" / "models" / "trained"
                output_dir.mkdir(parents=True, exist_ok=True)
                model_path = model.save_model(str(output_dir / "gbdt_model.pkl"))
                return ToolResult(
                    success=True,
                    message=f"GBDT 模型训练完成，模型已保存至 {model_path}",
                    data={
                        "model_type": "GBDT",
                        "accuracy": round(metrics.get("accuracy", 0), 4),
                        "precision": round(metrics.get("precision", 0), 4),
                        "recall": round(metrics.get("recall", 0), 4),
                        "f1_score": round(metrics.get("f1", 0), 4),
                        "model_path": model_path,
                        "feature_importance_top5": dict(
                            sorted(importance.items(), key=lambda x: x[1], reverse=True)[:5]
                        ) if importance else {},
                    },
                )

            elif action == "compare":
                from .gbdt_model import GBDTModel
                from .rnn_model import RNNModel
                from .cross_validation import CrossValidation

                models = {
                    "GBDT": GBDTModel(),
                    "RNN": RNNModel(),
                }

                # 内联模型比较逻辑
                comparison_results = []
                best_model_name = None
                best_score = -float('inf')

                for model_name, mdl in models.items():
                    try:
                        cv = CrossValidation(n_splits=3, cv_type='timeseries')
                        cv_result = cv.run_cv(mdl, X, y, scoring=scoring)
                        comparison_results.append({
                            'model_name': model_name,
                            'mean_score': cv_result['mean_score'],
                            'std_score': cv_result['std_score'],
                        })
                        if cv_result['mean_score'] > best_score:
                            best_score = cv_result['mean_score']
                            best_model_name = model_name
                    except Exception as e:
                        print(f"[ERROR] 模型 {model_name} 评估失败：{e}")

                return ToolResult(
                    success=True,
                    message=f"模型比较完成（评分指标：{scoring}），最佳模型：{best_model_name or 'N/A'}",
                    data={
                        "scoring": scoring,
                        "best_model": best_model_name,
                        "best_score": round(best_score, 4) if best_score > -float('inf') else 0,
                        "ranking": [
                            {"name": r["model_name"], f"{scoring}_mean": round(r["mean_score"], 4)}
                            for r in sorted(comparison_results, key=lambda x: x['mean_score'], reverse=True)
                        ],
                    },
                )

            else:
                return ToolResult(success=False, message="", error=f"未知操作：{action}")

        except Exception as e:
            return ToolResult(
                success=False,
                message="",
                error=f"模型训练失败：{str(e)}",
            )
