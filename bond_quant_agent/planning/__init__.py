# -*- coding: utf-8 -*-
"""
大脑层·规划分区模块（原规划层，Planning Layer）

规划分区是大脑层的三个子分区之一（原独立规划层，功能不变）；是否激活由大脑层判定。
职责：任务分解（task decomposition）+ 步骤排序（step ordering）+ ReAct/CoT/ToT 策略。

组件清单：
- Planner:           规划分区入口，前置规划器（主流程集成点）
- PlanStateGraph:    plan→execute→reflect 显式编排（可选高级组件）
- 三策略:            ReAct / CoT / ToT（strategies.py）
- Plan / PlanStep:   规划数据结构（state.py）
- PlanState:         规划分区 TypedDict 状态

主流程集成方式（agent.py chat_stream）：
1. 规划注入后、ReAct invoke 前
2. 调 Planner.generate_plan_message(user_input) 生成规划 SystemMessage
3. 简单任务（ReAct 策略）返回 None，跳过规划
4. 复杂任务（CoT/ToT 策略）返回 SystemMessage，注入 messages
5. ReAct LLM 看到规划提示后，自己输出 <plan> 块并执行

设计原则：
- 向后兼容：简单任务跳过规划，直接走原 ReAct 循环
- 不侵入工作流：现有 7 张 Graph（承载固定工作流）不动
- 不破坏闩锁：_resolve_round_use_cache 保持不变；审阅由大脑层·审阅分区（ReviewLayer）统一执行
- 零额外 LLM 调用：规划提示词注入，复用 ReAct LLM 推理
"""

from bond_quant_agent.planning.planner import Planner
from bond_quant_agent.planning.state import Plan, PlanStep, PlanState, PlanStrategy
from bond_quant_agent.planning.strategies import (
    BaseStrategy,
    ReActStrategy,
    CoTStrategy,
    ToTStrategy,
    select_strategy,
    should_plan,
    get_strategy,
)
from bond_quant_agent.planning.nodes import PlanNodeFactory
from bond_quant_agent.planning.plan_graph import build_plan_graph, prepare_plan_state

__all__ = [
    # 规划器入口
    "Planner",
    # 数据结构
    "Plan",
    "PlanStep",
    "PlanState",
    "PlanStrategy",
    # 策略
    "BaseStrategy",
    "ReActStrategy",
    "CoTStrategy",
    "ToTStrategy",
    "select_strategy",
    "should_plan",
    "get_strategy",
    # StateGraph 组件（可选高级编排）
    "PlanNodeFactory",
    "build_plan_graph",
    "prepare_plan_state",
]
