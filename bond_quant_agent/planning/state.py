# -*- coding: utf-8 -*-
"""
规划分区状态结构 — PlanState

规划分区 StateGraph 各节点通过此 TypedDict 传递数据。
复用 workflows/state.py 的 TypedDict 模式。

设计原则：
- PlanState 与 AnalysisState 解耦，规划分区不侵入工作流内部节点
- 简单任务可跳过规划（needs_planning=False），直接走 ReAct
- 复杂任务生成 Plan，作为 SystemMessage 注入引导 ReAct 多步执行
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph.message import add_messages


class PlanStrategy(str, Enum):
    """规划策略枚举

    - REACT: 无显式规划，LLM 临场推理（向后兼容，简单任务）
    - COT:   显式思维链，LLM 先输出推理步骤再执行（中等任务）
    - TOT:   树状思维，遇歧路先列候选路径再选最优（复杂任务）
    """
    REACT = "react"
    COT = "cot"
    TOT = "tot"


@dataclass
class PlanStep:
    """规划步骤

    Attributes:
        description: 步骤描述（自然语言）
        tool_hint:  建议调用的工具名（可选，如 run_technical_analysis）
        dependencies: 依赖的前置步骤索引列表
        status:     步骤状态（pending/doing/done/skipped）
    """
    description: str
    tool_hint: str = ""
    dependencies: List[int] = field(default_factory=list)
    status: str = "pending"


@dataclass
class Plan:
    """规划对象

    Attributes:
        steps:     步骤列表
        strategy:  规划策略
        reasoning: 规划推理过程（CoT 思维链 / ToT 路径评估）
    """
    steps: List[PlanStep] = field(default_factory=list)
    strategy: PlanStrategy = PlanStrategy.REACT
    reasoning: str = ""
    workflow_request: Optional[Dict[str, Any]] = None

    def to_prompt(self) -> str:
        """将 Plan 转为 SystemMessage 内容，引导 ReAct 多步执行"""
        if not self.steps:
            return ""
        lines = ["## 任务规划（请按以下步骤执行）"]
        if self.reasoning:
            lines.append(f"**规划推理**: {self.reasoning}")
            lines.append("")
        for i, step in enumerate(self.steps, 1):
            tool_tag = f" [建议工具: {step.tool_hint}]" if step.tool_hint else ""
            lines.append(f"{i}. {step.description}{tool_tag}")
        lines.append("")
        lines.append("请按上述步骤顺序执行，每步完成后基于结果继续下一步。")
        return "\n".join(lines)


class PlanState(TypedDict):
    """规划分区 StateGraph 共享状态

    用于 PlanStateGraph（plan → execute → reflect）的节点间数据流转。
    主流程默认不启用 PlanStateGraph，而是走"前置规划器 + ReAct"模式；
    PlanStateGraph 作为可选的高级编排组件，供未来需要显式反思循环的场景使用。

    Attributes:
        messages:         LangGraph 消息列表（自动累积）
        user_input:        用户原始输入
        plan:              规划对象（Plan dataclass 序列化为 dict）
        current_step_idx:  当前执行步骤索引
        observations:       各步骤 Observation 累积
        reflection:        最新反思内容
        final_output:      最终输出
        strategy:          使用的规划策略（react/cot/tot）
        needs_planning:    是否需要显式规划（简单任务跳过）
    """
    messages: List
    user_input: str
    plan: Dict[str, Any]
    current_step_idx: int
    observations: List[str]
    reflection: str
    final_output: str
    strategy: str
    needs_planning: bool
