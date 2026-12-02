# -*- coding: utf-8 -*-
"""
规划分区节点 — plan / execute / reflect

仿 workflows/nodes.py 的 NodeFactory 模式，提供规划分区 StateGraph 节点。

节点职责：
- plan_node:     调 LLM 生成 Plan（含 CoT 思维链 / ToT 路径评估）
- execute_node:  执行当前步骤（可调用工具/工作流）
- reflect_node:  反思 Observation，决定下一步（ToT 多路径时列出候选并选最优）

注意：
- PlanStateGraph 默认不集成到主流程（主流程走"前置规划器 + ReAct"模式）
- 本文件作为可选的高级编排组件，供未来需要显式反思循环的场景使用
- 节点实现为骨架，不包含完整的 LLM 调用逻辑（避免过度工程）
"""

from typing import Any, Callable, Dict

from bond_quant_agent.planning.state import PlanState


class PlanNodeFactory:
    """规划分区节点工厂（仿 workflows/nodes.py 的 NodeFactory）

    持有 LLM 引用和工具列表，用于生成 plan/execute/reflect 三节点。

    Usage:
        factory = PlanNodeFactory(llm, tools)
        graph = build_plan_graph(factory)
    """

    def __init__(self, llm=None, tools=None):
        """初始化节点工厂

        Args:
            llm:   LLM 实例（用于 plan/reflect 节点调 LLM）
            tools: 可用工具列表（用于 execute 节点调用工具）
        """
        self._llm = llm
        self._tools = tools or []

    @staticmethod
    def check_error(state: PlanState) -> str:
        """错误检查（仿 NodeFactory.check_error）"""
        if state.get("error"):
            return "error"
        return "continue"

    def make_plan_node(self) -> Callable[[PlanState], Dict[str, Any]]:
        """生成 plan 节点函数

        节点职责：调 LLM 生成 Plan（含思维链 reasoning）
        """
        def plan_node(state: PlanState) -> Dict[str, Any]:
            # 骨架实现：当前主流程走前置规划器（Planner），不进入 PlanStateGraph
            # 未来扩展：此处调 self._llm 生成结构化 Plan
            return {
                "current_step_idx": 0,
                "plan": {"steps": [], "strategy": "cot", "reasoning": ""},
            }
        return plan_node

    def make_execute_node(self) -> Callable[[PlanState], Dict[str, Any]]:
        """生成 execute 节点函数

        节点职责：执行当前步骤（可调用工具/工作流）
        """
        def execute_node(state: PlanState) -> Dict[str, Any]:
            # 骨架实现：执行当前步骤并累积 Observation
            idx = state.get("current_step_idx", 0)
            observations = list(state.get("observations", []))
            observations.append(f"[step {idx + 1} executed]")
            return {
                "current_step_idx": idx + 1,
                "observations": observations,
            }
        return execute_node

    def make_reflect_node(self) -> Callable[[PlanState], Dict[str, Any]]:
        """生成 reflect 节点函数

        节点职责：反思 Observation，决定下一步（ToT 多路径时列出候选并选最优）
        """
        def reflect_node(state: PlanState) -> Dict[str, Any]:
            # 骨架实现：反思最新 Observation
            observations = state.get("observations", [])
            latest = observations[-1] if observations else ""
            return {
                "reflection": f"已反思：{latest}",
            }
        return reflect_node

    # 便捷属性，供 build_plan_graph 直接引用
    @property
    def plan_node(self):
        return self.make_plan_node()

    @property
    def execute_node(self):
        return self.make_execute_node()

    @property
    def reflect_node(self):
        return self.make_reflect_node()
