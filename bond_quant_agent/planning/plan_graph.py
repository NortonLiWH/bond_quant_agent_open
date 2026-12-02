# -*- coding: utf-8 -*-
"""
PlanStateGraph — plan → execute → reflect 显式编排

仿 workflows/technical_analysis.py 的 build_*_graph 模式，
构建规划分区 StateGraph：plan → execute → reflect → (loop | finish)

拓扑：
START → plan → execute → reflect → (有剩余步骤? loop: finish)
                                                    ↓
                                                  END

错误处理：任何节点失败 → 设置 state["error"] → 跳转 END。

注意：
- PlanStateGraph 默认不集成到主流程（主流程走"前置规划器 + ReAct"模式）
- 本组件作为可选的高级编排，供未来需要显式反思循环的场景使用
- 当前主流程集成方式：agent.py chat_stream 中调 Planner.generate_plan_message()
  生成规划 SystemMessage 注入，复用 ReAct LLM 推理（零额外 LLM 调用）
"""

from typing import Optional

from langgraph.graph import END, START, StateGraph

from bond_quant_agent.planning.nodes import PlanNodeFactory
from bond_quant_agent.planning.state import PlanState, PlanStrategy
from bond_quant_agent.planning.strategies import select_strategy


def build_plan_graph(factory: PlanNodeFactory) -> StateGraph:
    """构建规划分区 StateGraph

    拓扑：START → plan → execute → reflect → (loop | finish) → END

    Args:
        factory: PlanNodeFactory 实例（持有 LLM 和工具引用）

    Returns:
        编译后的 StateGraph
    """
    graph = StateGraph(PlanState)

    # 添加节点
    graph.add_node("plan", factory.plan_node)
    graph.add_node("execute", factory.execute_node)
    graph.add_node("reflect", factory.reflect_node)

    # 错误处理：每个节点后检查 error
    graph.add_conditional_edges(
        "plan",
        PlanNodeFactory.check_error,
        {"continue": "execute", "error": END},
    )
    graph.add_conditional_edges(
        "execute",
        PlanNodeFactory.check_error,
        {"continue": "reflect", "error": END},
    )

    # reflect 后：判断是否还有剩余步骤
    graph.add_conditional_edges(
        "reflect",
        _should_continue_after_reflect,
        {"continue": "execute", "finish": END},
    )

    # 入口边
    graph.add_edge(START, "plan")

    return graph.compile()


def _should_continue_after_reflect(state: PlanState) -> str:
    """reflect 后判断是否继续循环

    判定逻辑：
    - 有 error → finish
    - 当前步骤索引 < 总步骤数 → continue（回到 execute）
    - 否则 → finish

    Args:
        state: 当前 PlanState

    Returns:
        "continue" 或 "finish"
    """
    if state.get("error"):
        return "finish"

    plan = state.get("plan", {})
    steps = plan.get("steps", [])
    current_idx = state.get("current_step_idx", 0)

    if current_idx < len(steps):
        return "continue"
    return "finish"


def prepare_plan_state(
    user_input: str,
    strategy: Optional[PlanStrategy] = None,
) -> dict:
    """准备规划分区 StateGraph 的初始状态

    Args:
        user_input: 用户原始输入
        strategy:   规划策略（如不指定则自动选择）

    Returns:
        初始 state 字典
    """
    selected = strategy or select_strategy(user_input)
    needs = selected != PlanStrategy.REACT

    print(f"[Plan] 规划分区策略：{selected.value}（{'启用规划' if needs else '跳过规划'}）")

    return {
        "messages": [],
        "user_input": user_input,
        "plan": {"steps": [], "strategy": selected.value, "reasoning": ""},
        "current_step_idx": 0,
        "observations": [],
        "reflection": "",
        "final_output": "",
        "strategy": selected.value,
        "needs_planning": needs,
    }
