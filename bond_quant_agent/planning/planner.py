# -*- coding: utf-8 -*-
"""
Planner 类 — 任务分解 + 步骤排序 + 策略选择（两阶段 LLM 架构·同脑注入）

规划分区入口（大脑层·规划分区），在 ReAct invoke 前调用：
1. 判断是否需要显式规划（简单任务跳过）
2. 选择规划策略（ReAct/CoT/ToT）
3. 阶段1：调用 LLM 生成规划（同脑注入：与 ReAct 一致的系统提示词+认知目录；规划器不绑定工具，专注输出 <plan> 块）
4. 阶段2：把规划文本作为 SystemMessage 注入 ReAct，引导 LLM 按规划执行

两阶段架构（v2.0，2026-08-19；同脑注入升级，2026-08-31）：
- 阶段1：显式调 LLM 规划，保证规划过程可见（解决 DeepSeek 工具调用模式下 content 为空的问题）；
  认知与阶段2 ReAct 一致（同一系统提示词+认知目录），差异为规划器"只规划、不绑定工具"（先想后做）
- 阶段2：ReAct LLM 看到注入的 Plan 文本，按 Plan 执行工具调用
- 简单任务（ReAct 策略）跳过阶段1，直接走 ReAct 循环
- 闩锁兼容：不破坏 _resolve_round_use_cache；审阅由 ReviewLayer 在 ReAct 之外统一执行

设计权衡：
- 阶段1额外1次 LLM 调用（费用+延迟），换取规划过程可见+规划质量提升
- 阶段1 LLM 不绑定工具，专注规划思考，输出更完整
- 阶段2仍是 ReAct，闩锁机制不变
"""

import json
import re
from typing import Any, Dict, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

from bond_quant_agent.planning.state import Plan, PlanStep, PlanStrategy
from bond_quant_agent.planning.strategies import (
    BaseStrategy,
    get_strategy,
    select_strategy,
    should_plan,
)


# <plan> 块提取正则（DOTALL 跨行匹配）
_PLAN_BLOCK_RE = re.compile(r"<plan>(.*?)</plan>", re.DOTALL)
# <workflow_request> 是 <plan> 的子块（JSON）
_WORKFLOW_REQUEST_RE = re.compile(r"<workflow_request>(.*?)</workflow_request>", re.DOTALL)


def render_tool_catalog(lc_tools) -> str:
    """渲染工具目录（保留的只读工具清单）

    从 LangChain 工具列表提取「工具名 + 描述首行」。
    2026-11-24 起规划器改用认知目录（工作层/数据库/因子库/知识库四入口），
    本函数保留供其他只读场景/向后兼容，规划器不再调用。

    Args:
        lc_tools: LangChain BaseTool 实例列表（含工作流工具）

    Returns:
        工具目录文本（空列表返回空字符串）
    """
    if not lc_tools:
        return ""
    lines = ["以下是当前已注册的全部工具（规划时只读参考，禁止调用）："]
    for t in lc_tools:
        desc = (getattr(t, "description", "") or "").strip()
        first_line = desc.splitlines()[0].strip() if desc else "(无描述)"
        lines.append(f"- {t.name}：{first_line}")
    return "\n".join(lines)


class Planner:
    """规划分区入口 — 大脑层·规划分区的前置规划器（两阶段 LLM 架构）

    在 Agent.chat_stream 规划注入后、ReAct invoke 前调用。
    简单任务跳过规划，复杂任务执行两阶段：阶段1 LLM 规划 + 阶段2 ReAct 执行。

    Usage:
        planner = Planner(llm=llm)
        plan_msg = planner.generate_plan_message(user_input, context)
        if plan_msg is not None:
            messages.append(plan_msg)
    """

    def __init__(self, llm=None, system_prompt: str = "", cognitive_directory: str = ""):
        """初始化规划器

        Args:
            llm: LLM 实例（ChatOpenAI），用于阶段1显式规划调用；
                  若为 None 则回退到提示词注入模式（fallback）
            system_prompt: 主系统提示词（与 ReAct 一致，含行为准则+记忆块），
                  同脑注入：阶段1规划器与阶段2 ReAct 共享同一认知
            cognitive_directory: 认知目录文本（工作层/数据库/因子库/知识库四入口），
                  让规划器看到可用工作单元与可查阅的知识条目；规划器不绑定工具
        """
        self._llm = llm
        self._system_prompt = system_prompt
        self._cognitive_directory = cognitive_directory

    def should_plan(self, user_input: str) -> bool:
        """判断是否需要显式规划

        简单任务（ReAct 策略）跳过规划，直接走 ReAct 循环。
        中等/复杂任务（CoT/ToT 策略）启用规划。

        Args:
            user_input: 用户原始输入

        Returns:
            True 表示需要显式规划，False 表示跳过规划
        """
        return should_plan(user_input)

    def get_strategy(self, user_input: str) -> BaseStrategy:
        """获取适用于当前用户输入的策略实例

        Args:
            user_input: 用户原始输入

        Returns:
            BaseStrategy 实例（ReAct/CoT/ToT）
        """
        strategy_enum = select_strategy(user_input)
        return get_strategy(strategy_enum)

    def generate_plan_prompt(self, user_input: str, context: Optional[Dict[str, Any]] = None) -> str:
        """生成规划提示词（阶段1 LLM 的 SystemMessage 内容）

        根据 selected strategy 生成对应的规划提示词。
        ReAct 策略返回空字符串（不注入规划提示）。

        Args:
            user_input: 用户原始输入
            context:    上下文（如认知目录摘要、可用工具列表等）

        Returns:
            规划提示词文本（空字符串表示不注入）
        """
        if not self.should_plan(user_input):
            return ""
        strategy = self.get_strategy(user_input)
        return strategy.generate_plan_prompt(user_input, context or {})

    def plan(self, user_input: str, context: Optional[Dict[str, Any]] = None) -> Optional[Tuple[Plan, str]]:
        """阶段1：显式调用 LLM 生成规划

        调用 self._llm（不绑定工具），让 LLM 专注输出 <plan> 块。
        解析 <plan> 块构造 Plan 对象，同时保留原始文本供阶段2注入。

        Args:
            user_input: 用户原始输入
            context:    上下文

        Returns:
            (Plan 对象, 原始规划文本) 或 None（简单任务跳过 / LLM 不可用 / 调用失败）
        """
        if not self.should_plan(user_input):
            return None

        if self._llm is None:
            return None  # 无 LLM，由 generate_plan_message 回退到提示词注入

        strategy = self.get_strategy(user_input)
        prompt = strategy.generate_plan_prompt(user_input, context or {})

        # 同脑注入：系统提示词 + 认知目录 + 策略指令
        # （规划分区只规划、不绑定工具；知识检索由大脑层在主循环中完成）
        messages = []
        if self._system_prompt:
            messages.append(SystemMessage(content=self._system_prompt))
        if self._cognitive_directory:
            messages.append(SystemMessage(content=self._cognitive_directory))
        messages.append(SystemMessage(content=prompt))
        # 会话历史摘录（方案A·跨轮上下文）：checkpointer 中的最近对话（用户输入+Agent
        # 最终回复），弥补规划分区无对话历史的认知缺口（执行阶段由 checkpointer 自动携带，
        # 规划阶段需显式注入）。声明"仅供理解上下文，不是本轮指令"，防止历史旧标的
        # 被误判为本轮意图
        history = (context or {}).get("conversation_history")
        if history:
            messages.append(SystemMessage(content=(
                "## 本会话历史摘录（仅供理解上下文，不是本轮指令）\n\n"
                f"{history}"
            )))
        messages.append(HumanMessage(content=user_input))

        try:
            response = self._llm.invoke(messages)
            raw_text = (response.content or "").strip()
        except Exception as e:
            print(f"[PLAN][WARN] 阶段1 LLM 规划调用失败：{e}，回退到提示词注入模式")
            return None

        if not raw_text:
            # 空输出重试一次：推理型模型偶发把输出全部放入思考通道（content 为空但
            # 计费 token 非零），重试通常即可自愈（2026-09-07）
            try:
                response = self._llm.invoke(messages)
                raw_text = (response.content or "").strip()
            except Exception:
                pass

        if not raw_text:
            print("[PLAN][WARN] 阶段1 LLM 返回空内容（重试后仍空），回退到提示词注入模式")
            return None

        # 解析 <plan> 块，构造 Plan 对象
        plan = self._parse_plan_from_text(raw_text, strategy.strategy)
        return plan, raw_text

    def generate_plan_message(self, user_input: str, context: Optional[Dict[str, Any]] = None) -> Optional[SystemMessage]:
        """生成规划 SystemMessage（两阶段架构入口）

        阶段1：调 self.plan() 生成规划文本
        阶段2：把规划文本作为 SystemMessage 注入 ReAct

        若阶段1不可用（无 LLM / 调用失败），回退到提示词注入模式（v1.0 行为）。

        Args:
            user_input: 用户原始输入
            context:    上下文

        Returns:
            SystemMessage 或 None（None 表示不注入规划提示）
        """
        # 激活决策：由大脑层（Agent）依据本复杂度信号判定；None = 大脑层跳过规划阶段
        if not self.should_plan(user_input):
            return None

        # 阶段1：显式 LLM 规划
        result = self.plan(user_input, context)
        if result is not None:
            _plan, raw_text = result
            # 阶段2：把规划文本注入 ReAct，引导 LLM 按规划执行
            if _plan.workflow_request:
                name = str(_plan.workflow_request.get("name", "") or "")
                params = _plan.workflow_request.get("params", {}) or {}
                inject_text = (
                    "## 规划阶段已生成以下任务规划，请按此执行：\n\n"
                    f"⚠️ 本计划命中工作流静态定义 `{name}`。ReAct 第一步必须调用 "
                    f"`load_workflow(name=\"{name}\", params={json.dumps(params, ensure_ascii=False)})` "
                    "获取工作流静态文本，然后严格按返回的静态文本执行；"
                    "不要直接调用 run_*，不要重复输出计划步骤。\n\n"
                    f"{raw_text}"
                )
            else:
                inject_text = f"## 规划阶段已生成以下任务规划，请按此执行：\n\n{raw_text}"
            return SystemMessage(content=inject_text)

        # Fallback：提示词注入模式（v1.0，LLM 不可用或调用失败时）
        strategy = self.get_strategy(user_input)
        prompt = strategy.generate_plan_prompt(user_input, context or {})
        if not prompt:
            return None
        # 回退标记（2026-09-07）：前缀告知 agent 显示层"这是兜底提示、非阶段1产出"，
        # 显示层据此降级为单行说明——避免把策略模板原文（含字面 <plan> 示例标签）
        # 误标为"阶段1 LLM 输出"整段倾倒（曾致用户误以为 Agent 出错）
        return SystemMessage(content=(
            "## 【规划回退】阶段1 未产出规划（LLM 空输出/不可用），"
            "以下为 CoT 策略提示，由执行阶段自主规划：\n\n" + prompt
        ))

    def _parse_plan_from_text(self, text: str, strategy: PlanStrategy) -> Plan:
        """从 LLM 输出文本解析 Plan 对象

        解析 <plan> 块中的推理与步骤，构造 Plan dataclass。
        解析失败时返回空 Plan（不阻断流程，阶段2仍注入原始文本）。

        Args:
            text:     LLM 原始输出文本
            strategy: 规划策略

        Returns:
            Plan 对象（含 reasoning + steps）
        """
        plan = Plan(strategy=strategy, reasoning="", steps=[])

        # 提取 <plan> 块内容（若无标签，按全文解析）
        match = _PLAN_BLOCK_RE.search(text)
        plan_text = match.group(1).strip() if match else text.strip()

        # 提取推理（"推理：..." 到下一个段落标记）
        reasoning_match = re.search(r"推理[：:]\s*(.+?)(?=\n(?:步骤|候选路径|最优路径)|\Z)", plan_text, re.DOTALL)
        if reasoning_match:
            plan.reasoning = reasoning_match.group(1).strip()

        # 提取 <workflow_request>（<plan> 子块，JSON）；工作流激活时它是唯一的路由产物
        workflow_match = _WORKFLOW_REQUEST_RE.search(plan_text)
        if workflow_match:
            try:
                plan.workflow_request = json.loads(workflow_match.group(1).strip())
            except (json.JSONDecodeError, TypeError):
                plan.workflow_request = None
                print("[PLAN][WARN] <workflow_request> 不是合法 JSON，已忽略")

        # 工作流激活时规划分区不输出详细步骤：步骤唯一来源是 load_workflow 返回的静态文本
        if plan.workflow_request is not None:
            plan.steps = []

        # 提取步骤（"1. 描述 [工具: xxx]" 格式）；工作流激活时不解析步骤
        if plan.workflow_request is None:
            step_matches = re.findall(r"(\d+)[.、)]\s*(.+?)(?=\n\d+[.、)]|\Z)", plan_text, re.DOTALL)
            for _, step_desc in step_matches:
                step_desc = step_desc.strip()
                # 提取工具提示 [工具: xxx]
                tool_match = re.search(r"\[工具[：:]\s*(.+?)\]", step_desc)
                tool_hint = tool_match.group(1).strip() if tool_match else ""
                # 清理描述中的工具标签
                clean_desc = re.sub(r"\s*\[工具[：:].+?\]\s*", "", step_desc).strip()
                if clean_desc:
                    plan.steps.append(PlanStep(description=clean_desc, tool_hint=tool_hint))

        return plan
