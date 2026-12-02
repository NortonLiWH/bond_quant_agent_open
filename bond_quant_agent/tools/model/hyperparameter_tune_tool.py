# -*- coding: utf-8 -*-
"""
超参数调优工具（BaseTool 包装）
===============================
将现有 HyperparameterTune 类包装为 BaseTool，
Node 通过 registry.get("hyperparameter_tune") 统一调用。

主要被 ML_SG 的调优节点内部调用，
非 LLM 直接调用（Node 传入模型类和 numpy 数组等非序列化对象）。
"""

from typing import Any, Dict, List, Optional

import numpy as np

from bond_quant_agent.tools.base import BaseTool, ToolMeta, ToolParameter, ToolResult


# 允许的评分指标（与冠军选优 selection_metric 口径对齐；cross_validation 均支持）
_SCORING_CHOICES = ("accuracy", "precision", "recall", "f1", "roc_auc")


class HyperparameterTuneTool(BaseTool):
    """超参数调优工具

    封装 HyperparameterTune 类，提供 grid_search / random_search 接口。
    execute() 接收模型类和 numpy 数组，返回搜索结果。
    """

    meta = ToolMeta(
        name="hyperparameter_tune",
        version="1.0.0",
        category="model",
        description="对指定模型执行超参数搜索（网格搜索/随机搜索），返回最优参数和所有搜索结果。"
                    "主要被 ML_SG 调优节点内部调用。",
        author="core",
    )

    def __init__(self):
        super().__init__()

    @property
    def parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="model_class",
                description="模型类（继承 ModelBase）",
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
                name="search_type",
                description="搜索方式",
                type="string",
                required=False,
                enum=["grid_search", "random_search"],
            ),
            ToolParameter(
                name="param_grid",
                description="参数网格 dict，如 {'n_estimators': [50, 100], 'max_depth': [3, 5]}",
                type="object",
                required=False,
            ),
            ToolParameter(
                name="n_splits",
                description="CV 折数",
                type="number",
                required=False,
            ),
            ToolParameter(
                name="scoring",
                description="搜索评分指标（CV 上据此择优，默认 accuracy）",
                type="string",
                required=False,
                enum=["accuracy", "precision", "recall", "f1", "roc_auc"],
            ),
            ToolParameter(
                name="n_iter",
                description="随机搜索迭代次数",
                type="number",
                required=False,
            ),
        ]

    def execute(self, **kwargs) -> ToolResult:
        """执行超参数调优

        Args:
            model_class: 模型类（必须继承 ModelBase，接受 **kwargs 初始化）
            X: 特征矩阵 np.ndarray
            y: 目标向量 np.ndarray
            search_type: "grid_search" | "random_search"，默认 "grid_search"
            param_grid: 参数网格 dict
            n_splits: CV 折数，默认 5
            scoring: 搜索评分指标，默认 "accuracy"，
                     可选 accuracy / precision / recall / f1 / roc_auc（非法值报错）
            n_iter: 随机搜索迭代次数，默认 10

        Returns:
            ToolResult(data={best_params, best_score, scoring, all_results, n_combinations, total_time})
        """
        model_class = kwargs.get("model_class")
        X = kwargs.get("X")
        y = kwargs.get("y")
        search_type = kwargs.get("search_type", "grid_search")
        param_grid = kwargs.get("param_grid")
        n_splits = int(kwargs.get("n_splits", 5))
        scoring = str(kwargs.get("scoring") or "accuracy").strip().lower()
        n_iter = int(kwargs.get("n_iter", 10))

        if model_class is None or X is None or y is None:
            return ToolResult(
                success=False,
                message="",
                error="需要提供 model_class、X、y 三个参数",
            )

        if param_grid is None:
            return ToolResult(
                success=False,
                message="",
                error="需要提供 param_grid 参数",
            )

        # 评分指标白名单校验（非法值明确报错，避免静默用错口径选参数）
        if scoring not in _SCORING_CHOICES:
            return ToolResult(
                success=False,
                message="",
                error=f"不支持的 scoring='{kwargs.get('scoring')}'，"
                      f"可选: {list(_SCORING_CHOICES)}",
            )

        try:
            from bond_quant_agent.tools.model.hyperparameter_tune import HyperparameterTune

            tuner = HyperparameterTune(cv_n_splits=n_splits, scoring=scoring)

            if search_type == "random_search":
                search_result = tuner.random_search(
                    model_class=model_class,
                    X=X, y=y,
                    param_distributions=param_grid,
                    n_iter=n_iter,
                    cv_results=True,
                )
            else:
                search_result = tuner.grid_search(
                    model_class=model_class,
                    X=X, y=y,
                    param_grid=param_grid,
                    cv_results=True,
                )

            return ToolResult(
                success=True,
                message=(
                    f"{search_type} 完成，"
                    f"最佳参数: {search_result['best_params']}，"
                    f"{scoring}={search_result['best_score']:.4f}"
                ),
                data={
                    "best_params": search_result["best_params"],
                    "best_score": round(search_result["best_score"], 4),
                    "scoring": scoring,
                    "all_results": [
                        {
                            "params": r["params"],
                            "mean_score": round(r["mean_score"], 4),
                            "std_score": round(r["std_score"], 4),
                        }
                        for r in search_result.get("all_results", [])
                    ],
                    "n_combinations": search_result.get("n_combinations", len(search_result.get("all_results", []))),
                    "total_time": round(search_result.get("total_time", 0), 2),
                },
            )
        except Exception as e:
            return ToolResult(
                success=False,
                message="",
                error=f"超参数调优失败: {e}",
            )
