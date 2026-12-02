# -*- coding: utf-8 -*-
"""
结构化输出模型 — Pydantic Schema

配合 LangChain 的 with_structured_output() 使用，
对需要严格格式的场景（交易信号、因子评级、预测摘要）进行结构化输出。

使用方式：
    structured_llm = llm.with_structured_output(TradingSignal)
    signal = structured_llm.invoke([...])
"""

from typing import List

from pydantic import BaseModel, Field


class TradingSignal(BaseModel):
    """交易信号 — 用于技术分析后的结构化结论"""

    direction: str = Field(description="交易方向：看多 / 看空 / 中性")
    confidence: float = Field(ge=0, le=1, description="置信度 0-1")
    key_levels: List[str] = Field(description="关键价位列表（支撑位/阻力位）")
    reasoning: str = Field(description="判断依据，简要说明分析逻辑")


class FactorRating(BaseModel):
    """因子评级 — 用于因子分析后的结构化结论"""

    factor_name: str = Field(description="因子名称")
    ic_value: float = Field(description="IC 值（信息系数）")
    rating: str = Field(description="评级：A / B / C / D")
    summary: str = Field(description="因子评估摘要")


class PredictionSummary(BaseModel):
    """模型预测摘要 — 用于模型训练后的结构化结论"""

    total_samples: int = Field(description="总样本数")
    up_ratio: float = Field(ge=0, le=1, description="看涨比例")
    down_ratio: float = Field(ge=0, le=1, description="看跌比例")
    conclusion: str = Field(description="预测结论")
