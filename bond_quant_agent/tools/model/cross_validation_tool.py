# -*- coding: utf-8 -*-
"""
交叉验证工具（BaseTool 包装）
=============================
将现有 CrossValidation 类包装为 BaseTool，
Node 通过 registry.get("cross_validation") 统一调用。

主要被 ML_SG 的调优 / 评估节点内部调用，
非 LLM 直接调用（Node 传入 np.ndarray 等非序列化对象）。
"""

from typing import Any, List, Optional

import numpy as np

from bond_quant_agent.tools.base import BaseTool, ToolMeta, ToolParameter, ToolResult


class CrossValidationTool(BaseTool):
    """交叉验证工具

    封装 CrossValidation 类，提供标准化的 CV 评估接口。
    execute() 接收模型对象和 numpy 数组，返回 CV 结果。
    """

    meta = ToolMeta(
        name="cross_validation",
        version="1.0.0",
        category="model",
        description="对指定模型执行交叉验证评估，返回 mean_score / std_score / fold_results。"
                    "主要被 StateGraph 节点内部调用。",
        author="core",
    )

    def __init__(self):
        super().__init__()

    @property
    def parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="model",
                description="已实现 fit/predict 接口的模型对象",
                type="object",
                required=True,
            ),
            ToolParameter(
                name="X",
                description="特征矩阵 (np.ndarray)",
                type="object",
                required=True,
            ),
            ToolParameter(
                name="y",
                description="目标向量 (np.ndarray)",
                type="object",
                required=True,
            ),
            ToolParameter(
                name="n_splits",
                description="交叉验证折数",
                type="number",
                required=False,
            ),
            ToolParameter(
                name="cv_type",
                description="CV 类型",
                type="string",
                required=False,
                enum=["kfold", "stratified", "timeseries"],
            ),
            ToolParameter(
                name="scoring",
                description="评估指标",
                type="string",
                required=False,
                enum=["accuracy", "f1", "roc_auc"],
            ),
        ]

    def execute(self, **kwargs) -> ToolResult:
        """执行交叉验证

        Args:
            model: 模型对象（必须有 fit/predict）
            X: 特征矩阵 np.ndarray
            y: 目标向量 np.ndarray
            n_splits: 折数，默认 5
            cv_type: "kfold" | "stratified" | "timeseries"，默认 "timeseries"
            scoring: "accuracy" | "f1" | "roc_auc"，默认 "accuracy"

        Returns:
            ToolResult(data={mean_score, std_score, min_score, max_score, fold_results, scores})
        """
        model = kwargs.get("model")
        X = kwargs.get("X")
        y = kwargs.get("y")
        n_splits = int(kwargs.get("n_splits", 5))
        cv_type = kwargs.get("cv_type", "timeseries")
        scoring = kwargs.get("scoring", "accuracy")

        if model is None or X is None or y is None:
            return ToolResult(
                success=False,
                message="",
                error="需要提供 model、X、y 三个参数",
            )

        try:
            from bond_quant_agent.tools.model.cross_validation import CrossValidation

            cv = CrossValidation(n_splits=n_splits, cv_type=cv_type)
            cv_result = cv.run_cv(model, X, y, scoring=scoring)

            return ToolResult(
                success=True,
                message=(
                    f"{cv_type} {n_splits}-折交叉验证完成，"
                    f"{scoring}={cv_result['mean_score']:.4f} "
                    f"(+/- {cv_result['std_score']:.4f})"
                ),
                data={
                    "mean_score": round(cv_result["mean_score"], 4),
                    "std_score": round(cv_result["std_score"], 4),
                    "min_score": round(cv_result["min_score"], 4),
                    "max_score": round(cv_result["max_score"], 4),
                    "scores": [round(s, 4) for s in cv_result["scores"]],
                    "fold_results": cv_result["fold_results"],
                },
            )
        except Exception as e:
            return ToolResult(
                success=False,
                message="",
                error=f"交叉验证失败: {e}",
            )
