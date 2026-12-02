# -*- coding: utf-8 -*-
"""
Agent 主循环（LangChain / LangGraph 版本）

基于 LangGraph create_react_agent + ChatOpenAI 驱动，
替代原有的自研 Function Calling + 思考模式循环。

v2.5.0 更新：
- Agent 瘦化为门面类，初始化逻辑移入 AgentCompositionRoot
- 对话历史由 LangGraph MemorySaver checkpointer 管理（按 thread_id 隔离）
- 费用追踪由 CostCallbackHandler 实时捕获
- 错误处理使用结构化异常体系（ToolExecutionError / LLMConnectionError / AgentRecursionLimitError）
"""

import asyncio
import json
import re
import sys
import time
from datetime import datetime
from typing import Any, Dict, Generator, Optional

# 防止直接运行导致相对导入错误
if __name__ == "__main__":
    print("=" * 60)
    print("  agent.py 是模块文件，不能直接运行！")
    print()
    print("  请使用正确的入口启动：")
    print("    python agent_main.py")
    print()
    print("  或使用模块方式运行：")
    print("    python -m bond_quant_agent.llm_engine.agent")
    print("=" * 60)
    sys.exit(0)

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage
from langgraph.errors import GraphRecursionError
from openai import APITimeoutError, APIConnectionError

from bond_quant_agent.tools.exceptions import (
    LLMConnectionError,
    AgentRecursionLimitError,
)


# ---------------------------------------------------------------------------
# 记忆层工具分类（用于 CoT 中标注记忆层访问）
# ---------------------------------------------------------------------------
_LAYER2_TOOLS = {
    "run_technical_analysis",
    "run_factor_analysis",
    "run_futures_technical_analysis",
}
_LAYER3_TOOLS = {
    "query_domain_knowledge",
    "query_analysis_history",
    "factor_memory",
}


# ---------------------------------------------------------------------------
# 规划策略中文名（用于大脑层·规划分区提示行展示）
# ---------------------------------------------------------------------------
_STRATEGY_DESC = {
    "react": "ReAct·临场推理",
    "cot": "CoT·显式思维链",
    "tot": "ToT·树状思维",
}

# 会话历史摘录上限（方案A·跨轮上下文，供规划分区注入）
_HISTORY_MAX_MESSAGES = 6           # 最近消息条数（用户输入+Agent最终回复合并计数）
_HISTORY_MAX_CHARS_PER_MESSAGE = 10000  # 单条摘录最大字符数

# 短期记忆·上下文滑窗（方案①，2026-10-20 用户定标）：只把「最近 N 轮」送进模型
# （pre_model_hook → llm_input_messages），**不改 checkpointer 状态**，故轮次计数 /
# 规划摘录 / 过程展示均不受影响；系统提示词由 agent 的 prompt 在调用前自动前置。
_CONTEXT_MAX_TURNS = 6          # 滑窗保留的最近轮数（按 HumanMessage 计轮）
_CONTEXT_MAX_TOKENS = 24000     # 近似 token 预算（CJK≈1 / 其余≈1/4，防单轮超大上下文）


def _approx_tokens(messages) -> int:
    """近似 token 数：CJK 字符≈1 token、其余字符≈1/4 token（中英混排粗估，供滑窗预算）"""
    total = 0
    for m in messages:
        c = getattr(m, "content", "") or ""
        if isinstance(c, list):  # 多模态分块 → 拼接文本块
            c = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in c)
        c = c if isinstance(c, str) else str(c)
        cjk = len(re.findall(r"[\u4e00-\u9fff]", c))
        total += cjk + (len(c) - cjk) // 4
    return total


def _turn_starts(messages) -> list:
    """每「轮」的起始下标：HumanMessage 起（其后的规划注入随本轮窗口保留）

    滑窗从轮起点切分——既不留下悬空的 ToolMessage，也不会把当轮注入的规划 SystemMessage 丢掉。
    注：2026-11-24 起规划方案改为放在 HumanMessage 之后，故轮起点只按 HumanMessage 计算；
    规划方案位于 HumanMessage 与下一条消息之间，天然落在本轮窗口内。
    """
    starts = []
    for i, m in enumerate(messages):
        if isinstance(m, HumanMessage):
            s = i
            while s - 1 >= 0 and isinstance(messages[s - 1], SystemMessage):
                s -= 1
            starts.append(s)
    return starts


def _trim_context_window(state) -> dict:
    """pre_model_hook：把**发送给 LLM** 的消息滑窗裁剪为「最近 N 轮 + 近似 token 预算」

    - 只返回 `llm_input_messages` → **不改 checkpointer 里的 messages**（轮次计数、规划摘录、
      过程展示均不受影响）；系统提示词由 agent 的 prompt 在调用模型前自动前置，无需在此保留。
    - 先按轮数收敛（最近 `_CONTEXT_MAX_TURNS` 轮），再按近似 token 预算从最旧轮继续丢；
      无用户消息 / 异常时退回不裁剪，绝不阻断对话。
    """
    try:
        msgs = list((state or {}).get("messages") or [])
        starts = _turn_starts(msgs)
        if not starts:
            return {}
        idx = len(starts) - _CONTEXT_MAX_TURNS if len(starts) > _CONTEXT_MAX_TURNS else 0
        window = msgs[starts[idx]:]
        while idx + 1 < len(starts) and _approx_tokens(window) > _CONTEXT_MAX_TOKENS:
            idx += 1                       # 丢最旧一轮，直到低于预算
            window = msgs[starts[idx]:]
        return {"llm_input_messages": window} if window else {}
    except Exception:  # noqa: BLE001 - 裁剪失败不阻断对话（退回不裁剪）
        return {}


# ---------------------------------------------------------------------------
# DeepSeek 定价（元/百万token）
# 来源：https://api-docs.deepseek.com/zh-cn/quick_start/pricing/（2026-09-21 核对）
# 高峰时段 = 北京时间周一至周五 9:00-12:00、14:00-18:00（不含中国法定节假日）；
# 其余时段（含周末及法定节假日全天）为空闲时段，价格为高峰的一半
#
# 线上模型版本与价目（高峰 / 空闲，元/百万token）：
#   deepseek-flash（DeepSeek-V4.1-Flash）    缓存命中 0.04/0.02  输入 2.0/1.0  输出 8.0/4.0
#   deepseek-v4-pro（DeepSeek-V4-Pro-0813）  缓存命中 0.30/0.15  输入 9.0/4.5  输出 27.0/13.5
# ---------------------------------------------------------------------------
_FLASH_PRICES = {
    "peak": {"cache_hit": 0.04, "input": 2.0, "output": 8.0},
    "idle": {"cache_hit": 0.02, "input": 1.0, "output": 4.0},
}

DEEPSEEK_PRICING = {
    "deepseek-v4-pro": {
        "peak": {"cache_hit": 0.30, "input": 9.0, "output": 27.0},
        "idle": {"cache_hit": 0.15, "input": 4.5, "output": 13.5},
    },
    "deepseek-flash": _FLASH_PRICES,
    # 注：deepseek-chat / deepseek-reasoner 已于 2026-07-24 官方退役（调用直接报错），不收录定价
}

# 高峰时段区间（小时，北京时间，周一至周五）
_PEAK_HOUR_RANGES = ((9, 12), (14, 18))


def _is_peak_time(now: datetime = None) -> bool:
    """判断当前是否处于 DeepSeek 高峰计费时段

    高峰：北京时间周一至周五 9:00-12:00、14:00-18:00；其余（含周末）为空闲时段。

    已知偏差：官方口径中「中国法定节假日全天按空闲价」，此处未接节假日日历，
    故法定节假日落在工作日 9-12/14-18 点时会按高峰高估（仅影响费用展示，不影响计费）。
    """
    if now is None:
        now = datetime.now()
    if now.weekday() >= 5:  # 周六/周日
        return False
    hour = now.hour + now.minute / 60.0
    return any(lo <= hour < hi for lo, hi in _PEAK_HOUR_RANGES)


# ---------------------------------------------------------------------------
# 费用追踪（Callback 方式）
# ---------------------------------------------------------------------------
class CostCallbackHandler(BaseCallbackHandler):
    """基于 LangChain Callback 的费用追踪器

    通过 on_llm_end 实时捕获每次 LLM 调用的 token usage，
    替代旧版从 AIMessage.response_metadata 事后提取的方式。
    """

    def __init__(self, model: str):
        self.model = model
        self.total_cost: float = 0.0
        self.last_cost: float = 0.0
        self.last_usage: Dict[str, int] = {}

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        """LLM 调用完成后提取 token usage 并计算费用"""
        usage = None

        # 方式1：response.llm_output（ChatOpenAI 标准路径）
        if hasattr(response, "llm_output") and response.llm_output:
            usage = response.llm_output.get("token_usage") or response.llm_output.get("usage")

        # 方式2：generations 元数据（fallback）
        if not usage and hasattr(response, "generations"):
            for gen_list in response.generations:
                for gen in gen_list:
                    info = getattr(gen, "generation_info", {}) or {}
                    usage = info.get("token_usage") or info.get("usage")
                    if usage:
                        break
                if usage:
                    break

        # 方式3：usage_metadata（langchain 标准字段，.stream() 流式路径——2026-09-11）。
        # stream_usage=True 时用量挂在聚合消息的 usage_metadata（input_tokens 等命名），
        # 而非 llm_output/generation_info 的 OpenAI 风格 dict，此处归一化后复用算价逻辑。
        if not usage and hasattr(response, "generations"):
            for gen_list in response.generations:
                for gen in gen_list:
                    um = getattr(getattr(gen, "message", None), "usage_metadata", None)
                    if isinstance(um, dict) and um:
                        usage = {
                            "prompt_tokens": um.get("input_tokens", 0),
                            "completion_tokens": um.get("output_tokens", 0),
                            "prompt_tokens_details": {
                                "cached_tokens": (um.get("input_token_details") or {}).get("cache_read", 0)
                            },
                        }
                        break
                if usage:
                    break

        if not usage:
            return

        self.last_usage = usage
        self.last_cost = self._calculate_cost(usage)
        self.total_cost += self.last_cost

    def _calculate_cost(self, usage: Dict[str, int]) -> float:
        # 未知模型名兜底取 pro 档（保守高估，避免低估实际支出）
        pricing = DEEPSEEK_PRICING.get(self.model, DEEPSEEK_PRICING["deepseek-v4-pro"])
        tier = pricing["peak"] if _is_peak_time() else pricing["idle"]
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        cache_hit_tokens = 0
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict):
            cache_hit_tokens = details.get("cached_tokens", 0)

        normal_input = prompt_tokens - cache_hit_tokens
        cost = (
            (normal_input / 1_000_000) * tier["input"]
            + (cache_hit_tokens / 1_000_000) * tier["cache_hit"]
            + (completion_tokens / 1_000_000) * tier["output"]
        )
        return round(cost, 6)

    def reset_last(self) -> None:
        """重置本轮费用（每次 chat_stream 开始时调用）"""
        self.last_cost = 0.0
        self.last_usage = {}


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
class Agent:
    """债券量化分析 Agent（LangChain / LangGraph 版本）

    v2.5.0：瘦化为门面类，初始化逻辑移入 AgentCompositionRoot。
    对话历史、费用追踪、错误处理等运行时行为保持不变。

    核心流程：
    1. 接收用户输入
    2. LangGraph ReAct Agent 推理 + 工具调用
    3. 执行工具，获取结果
    4. 重复 2-3 直到获得足够信息
    5. LLM 生成最终回复
    """

    def __init__(
        self,
        llm,
        tools_raw: list,
        lc_tools: list,
        session_store,
        memory_manager,
        store,
        cost_tracker: CostCallbackHandler,
        system_prompt: str,
        react_agent,
        checkpointer,
        thread_id: str,
        recursion_limit: int,
        model: str,
        show_thought_process: bool = True,
        planner=None,
        agent_config: dict = None,
        session_manager=None,
        review_layer=None,
        cognitive_directory: str = "",
    ):
        """接收已组装好的子系统引用（由 AgentCompositionRoot.build 创建）

        不再包含任何发现/构建逻辑。
        """
        self.llm = llm
        self._tools_raw = tools_raw
        self._lc_tools = lc_tools
        self._session_store = session_store
        self.memory_manager = memory_manager
        self._store = store
        self.cost_tracker = cost_tracker
        self.system_prompt = system_prompt
        self._agent = react_agent
        self._checkpointer = checkpointer
        self._thread_id = thread_id
        self._recursion_limit = recursion_limit
        self._planner = planner
        self.model = model
        self.show_thought_process = show_thought_process
        self._agent_config = agent_config or {}
        self._session_manager = session_manager
        self._review_layer = review_layer
        self._cognitive_directory = cognitive_directory or ""
        if session_manager is not None and session_manager.current is not None:
            self._thread_id = session_manager.current.thread_id

    # ----- 兼容属性 -----
    @property
    def total_cost(self) -> float:
        return self.cost_tracker.total_cost

    @property
    def _config(self) -> dict:
        """LangGraph 调用配置

        thread_id 从 self._thread_id 动态读取，确保 reset() 后切换到新会话；
        其余字段（recursion_limit / callbacks）沿用 AgentCompositionRoot 注入的 agent_config。
        """
        cfg = dict(self._agent_config)
        cfg["configurable"] = {**cfg.get("configurable", {}), "thread_id": self._thread_id}
        return cfg

    # ----- 对话方法 -----
    def _get_conversation_history(self) -> Optional[str]:
        """从 checkpointer 提取本会话最近对话摘录（供大脑层·规划分区注入，方案A·跨轮上下文）

        只保留两类消息（信息密度高、token 可控）：
        - HumanMessage：用户输入原文
        - Agent 最终回复：无 tool_calls 的 AIMessage（ReAct 中间步骤带工具调用，不入摘要）
        工具消息/系统消息/规划注入一律跳过。

        Returns:
            「【用户】/【Agent】」标注的摘录文本；空会话或提取失败返回 None（不注入）
        """
        try:
            # 修复（2026-09-11）：改用编译图的 get_state() 返回 StateSnapshot（.values 是
            # 真正的消息字典）。旧代码用 checkpointer.get()——它返回的是 Checkpoint 字典，
            # dict 恰好也有 .values 内置方法，导致 state.values.get() 必然抛
            # AttributeError 被静默吞掉，历史摘录一直恒为 None（存量 bug，方案A·跨轮
            # 上下文注入因此从未生效过）
            state = self._agent.get_state(self._config)
            if not state or not state.values:
                return None
            msgs = state.values.get("messages", [])
            excerpts = []
            for m in msgs:
                if isinstance(m, HumanMessage):
                    role = "用户"
                elif isinstance(m, AIMessage) and not getattr(m, "tool_calls", None):
                    role = "Agent"
                else:
                    continue
                content = m.content
                # langchain 消息 content 可能为分块列表，拼接文本块
                if isinstance(content, list):
                    content = "".join(
                        b.get("text", "") if isinstance(b, dict) else str(b) for b in content
                    )
                text = (content or "").strip() if isinstance(content, str) else ""
                if not text:
                    continue
                if len(text) > _HISTORY_MAX_CHARS_PER_MESSAGE:
                    text = text[:_HISTORY_MAX_CHARS_PER_MESSAGE] + "…（已截断）"
                excerpts.append(f"【{role}】{text}")
            if not excerpts:
                return None
            return "\n\n".join(excerpts[-_HISTORY_MAX_MESSAGES:])
        except Exception:
            return None  # 历史提取失败不阻断规划（规划分区退化为无历史模式）

    def _prepare_chat_messages(self, user_input: str) -> list:
        """构建对话前置消息（chat_stream / chat_live 共用）

        包含：本轮费用重置、审阅计数重置、工作流轮内状态重置（use_cache 一次性
        判定门，规范 v2 第⑤条——仍在 chat 流程开头执行）、规划分区注入，最后追加 HumanMessage。
        """
        # 重置本轮费用
        self.cost_tracker.reset_last()

        # 重置审阅工具调用计数（review_report 已不暴露给主 LLM，计数保留兼容）
        from bond_quant_agent.tools.infra.review_tools import reset_review_counter
        reset_review_counter()

        # 重置工作流轮内状态（use_cache 一次性判定门，规范 v2 第⑤条）
        from bond_quant_agent.tools.workflow_tools import reset_workflow_round_state
        reset_workflow_round_state()

        # 规划阶段：大脑层判定复杂度，复杂任务激活规划分区生成 SystemMessage
        # 注入位置：HumanMessage 之后（大脑层初始上下文顺序：
        # 主提示词 → 认知目录 → 历史对话 → 用户交互 → 规划方案）
        # 阶段顺序：规划阶段先于行动阶段（决策与行动分区 ReAct）
        # 向后兼容：planner 为 None 或简单任务（ReAct 策略）时不注入，直接进入行动阶段
        # 闩锁兼容：不破坏 _resolve_round_use_cache 的循环防护（审阅由大脑层·审阅分区统一执行）
        messages = []
        plan_msg = None
        if self._planner is not None:
            # 会话历史摘录（方案A·跨轮上下文）：从 checkpointer 提取最近对话供规划分区注入；
            # 空会话/提取失败返回 None，不注入（零开销）
            history_ctx = {}
            history_summary = self._get_conversation_history()
            if history_summary:
                history_ctx["conversation_history"] = history_summary
            plan_msg = self._planner.generate_plan_message(user_input, context=history_ctx)
            if plan_msg is not None:
                _strategy = self._planner.get_strategy(user_input)
                _desc = _STRATEGY_DESC.get(_strategy.strategy.value, _strategy.strategy.value)
                print(f"\n📋 触发规划（大脑层·规划分区）：{_strategy.strategy.value.upper()} 策略（{_desc}）")
                # 回退模式（内容带【规划回退】前缀）只打单行说明——此时的 content 是
                # CoT 策略模板原文（含字面 <plan> 示例标签），不能当作阶段1 LLM 输出
                # 整段倾倒，否则用户会误以为 Agent 出错（2026-09-07）
                _plan_content = plan_msg.content or ""
                if _plan_content.startswith("## 【规划回退】"):
                    print(
                        "🧭 规划分区回退：阶段1 未产出规划（LLM 空输出/不可用），"
                        "已注入 CoT 策略提示，由 ReAct 自主规划执行（功能不受影响）"
                    )
                else:
                    # 显示阶段1 LLM 规划输出（plan_msg.content 包含 <plan> 块）
                    _print_plan_block(_plan_content, stage="plan")

        messages.append(HumanMessage(content=user_input))
        # 规划方案放在用户消息之后，形成大脑层初始上下文的最后一项
        if plan_msg is not None:
            messages.append(plan_msg)
        return messages

    def _apply_review(self, messages: list, draft: str, history: Optional[str]) -> str:
        """ReAct 之外统一审阅：全量证据、不裁剪；失败保留初稿。"""
        if self._review_layer is None or not draft:
            return draft
        from bond_quant_agent.review.bundle import build_review_bundle

        bundle = build_review_bundle(
            system_prompt=self.system_prompt,
            cognitive_directory=self._cognitive_directory,
            history=history or "",
            messages=messages,
            draft=draft,
        )
        result = self._review_layer.review(bundle)
        return result.content or draft

    def chat(self, user_input: str) -> str:
        """与 Agent 对话（非流式）

        Args:
            user_input: 用户输入

        Returns:
            Agent 的回复文本
        """
        full_response = ""
        for chunk in self.chat_stream(user_input):
            full_response += chunk
        return full_response

    def chat_stream(self, user_input: str) -> Generator[str, None, None]:
        """与 Agent 对话（流式）

        对话历史由 checkpointer 自动管理（按 thread_id 隔离），
        每次只需传入当前用户消息。

        架构：LLM 作为调度中枢，自主决定调用哪些工具、调用几次。

        Args:
            user_input: 用户输入

        Yields:
            逐步生成的回复片段
        """
        messages = self._prepare_chat_messages(user_input)

        # 本轮运行前的线程消息数：checkpointer 下 result["messages"] 是**整条 thread 的
        # 累积状态**，直接展示会把历史各轮的 Action/Observation 全部重放——循环轮一天
        # 累积多轮后，思考过程表现为「不停重复」（2026-10-20 修复）。故先取基线、事后切片，
        # 只显示本轮新增消息；取不到基线（首次运行/无 checkpointer）则退回原行为。
        try:
            prev_len = len(self._agent.get_state(self._config).values.get("messages", []) or [])
        except Exception:  # noqa: BLE001 - 基线读取失败不阻断对话
            prev_len = 0

        # 审阅用历史：取本轮 invoke 之前的会话历史，避免把本轮初稿重复计入历史
        history_summary = self._get_conversation_history()

        # ReAct Agent 路径（LLM 自主调度）
        try:
            result = self._agent.invoke(
                {"messages": messages},
                config=self._config,
            )
        except Exception as e:
            error_msg, structured = self._classify_error(e)
            print(f"\n❌ {error_msg}")
            yield error_msg
            return

        # 处理结果消息（仅本轮新增，避免重放历史轮的工具调用/观测）
        all_messages = result.get("messages", []) or []
        new_messages = all_messages[prev_len:] if prev_len else all_messages

        # 显示工具调用过程
        self._display_process_messages(new_messages)

        # 显示费用
        if self.cost_tracker.last_cost > 0:
            usage = self.cost_tracker.last_usage
            token_info = f"输入: {usage.get('prompt_tokens', 0)} | 输出: {usage.get('completion_tokens', 0)}"
            print(f"\n[API费用] ¥{self.cost_tracker.last_cost:.4f} | {token_info} | 累计: ¥{self.cost_tracker.total_cost:.4f}")

        # 提取最终 AI 回复
        assistant_reply = ""
        for msg in reversed(new_messages):
            if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
                assistant_reply = msg.content
                break

        if not assistant_reply:
            assistant_reply = "抱歉，我未能生成回复。请尝试简化问题或分步提问。"

        # ReAct 之外统一审阅：全量证据、不裁剪；审阅只出终稿
        pre_review_total = self.cost_tracker.total_cost
        assistant_reply = self._apply_review(new_messages, assistant_reply, history_summary)
        review_cost = self.cost_tracker.total_cost - pre_review_total
        if review_cost > 0:
            print(f"[审阅费用] ¥{review_cost:.4f} | 累计: ¥{self.cost_tracker.total_cost:.4f}")

        yield assistant_reply

    def _display_process_messages(self, new_messages: list) -> None:
        """显示工具调用过程（chat_stream 与 chat_live 共用，print 直打 stdout）

        逻辑与 v3.2.0 chat_stream 内联版一致（原样搬移，未改行为）。
        """
        if not self.show_thought_process:
            return
        for msg in new_messages:
            if isinstance(msg, AIMessage) and msg.tool_calls:
                # 阶段2 ReAct：规划已在阶段1展示，这里只显示工具调用
                # （DeepSeek 工具调用模式下 content 通常为空，属正常行为）
                if msg.content:
                    _print_plan_block(msg.content, stage="react")
                for tc in msg.tool_calls:
                    tool_name = tc.get("name", "?")
                    tool_args = tc.get("args", {})
                    print(f"\n🔧 Action: {tool_name}")
                    display_args = _truncate_for_display(tool_args)
                    print(f"📥 Action Input: {json.dumps(display_args, ensure_ascii=False, indent=2)}")
                    # 记忆层标记
                    if tool_name in _LAYER2_TOOLS:
                        print(f"🧠 [第2层·准则层] 决策逻辑将随数据一并注入")
                    elif tool_name in _LAYER3_TOOLS:
                        print(f"🧠 [第3层·知识层] 正在按需访问专业知识")
            elif hasattr(msg, "name") and msg.name and not isinstance(msg, (AIMessage, HumanMessage, SystemMessage)):
                # ToolMessage
                content = msg.content or ""
                is_failed = content.startswith("执行失败")
                tool_label = f" ({msg.name})"
                status = "失败" if is_failed else "成功"
                print(f"\n👁️ Observation{tool_label}: [工具返回 {status}]")
                # 审阅定稿返回的首行（✅【已审阅定稿】…）是指给外层 LLM 的指令，
                # 非报告内容——预览剥离指令行、展示正式报告开头，避免内部指令
                # 混入用户可见日志（2026-09-07）。LLM 收到的完整返回不受影响。
                if not is_failed and content.startswith("✅【已审阅定稿】"):
                    body = content.split("\n", 1)[1].strip() if "\n" in content else ""
                    preview = ("[已审阅定稿] " + body[:75]).replace("\n", " ")
                else:
                    preview = content[:80].replace("\n", " ")
                print(f"   📄 返回预览：{preview}")
                if is_failed and msg.content:
                    err_text = msg.content.replace("执行失败：", "", 1)
                    print(f"   ❌ 错误详情：{err_text}")
                # 记忆层标记：标注知识/准则已注入
                if msg.name in _LAYER2_TOOLS and not is_failed:
                    print(f"🧠 [第2层·准则层] ✅ 决策逻辑已注入返回值")
                    print(f"🧠 [第3层·知识层] ✅ 领域知识已由工作流自动注入")
                elif msg.name in _LAYER3_TOOLS and not is_failed:
                    print(f"🧠 [第3层·知识层] ✅ 知识已注入对话上下文")

    def chat_live(self, user_input: str) -> Generator[dict, None, None]:
        """与 Agent 对话（真流式，事件流）

        基于 LangGraph .stream(stream_mode=["messages", "updates"])：
        - messages 通道：AIMessageChunk 逐 token 到达 → yield delta 事件（正文直播）
        - updates 通道：节点完成消息（含完整 AIMessage/ToolMessage）→ 复用
          _display_process_messages 打印 🔧/📥/👁️ 过程（与 chat_stream 同通道 stdout），
          并从最终节点提取权威全文 → yield final 事件

        事件协议（dict）：
          {"type": "delta", "text": str}      报告正文增量（启用审阅层时不直播初稿，此事件不出现）
          {"type": "thinking", "elapsed": float, "fragments": int}
                                               思考/生成活跃度心跳（等待可感知）
          {"type": "reviewing", "text": str}  审阅中状态（初稿已收齐，审阅层处理中）
          {"type": "final", "text": str}      完整回复（权威终稿，收尾时替换直播缓冲）

        thinking 事件说明（2026-09-21 方案A）：DeepSeek 思考模式下，思考文本（reasoning_content）
        被 LangChain 流式层丢弃（实测 316 个思考片段全部丢失、additional_kwargs 为空字典），
        无法直接上屏。但思考期间仍会持续产出「内容为空的 AIMessageChunk」，其累计数量与
        思考长度正相关——故以「空内容片段数 + 本轮静默秒数」作为思考活跃度代理，节流
        （约每秒一次）上报，供前端显示"模型思考中"让静默等待可见；正文 delta 到达即重置
        （elapsed 为「自上次正文增量起的静默时长」，非整轮累计秒数）。

        费用统计：依赖 to_llm_kwargs 的 stream_usage=True（流式返回 token 用量，
        CostCallbackHandler.on_llm_end 正常累计）。chat()/chat_stream() 接口不变，
        CLI 行为不受影响（2026-09-11 真流式输出升级）。
        """
        messages = self._prepare_chat_messages(user_input)
        history_summary = self._get_conversation_history()
        round_messages = list(messages)

        # 思考活跃度计时/计数（方案A）：elapsed 语义为「本轮静默时长」——
        # 自上次正文增量起算（无正文时自本轮开始起算），避免整轮累计秒数
        # 被误读成"连续思考了 N 秒"
        silence_start = time.monotonic()
        think_fragments = 0
        last_think_emit = 0.0

        try:
            final_reply = ""
            for mode, payload in self._agent.stream(
                {"messages": messages},
                config=self._config,
                stream_mode=["messages", "updates"],
            ):
                if mode == "updates":
                    # 节点完成：打印过程 + 捕获最终回复
                    if isinstance(payload, dict):
                        for node_update in payload.values():
                            msgs = node_update.get("messages", []) if isinstance(node_update, dict) else []
                            self._display_process_messages(msgs)
                            round_messages.extend(msgs)
                            for m in msgs:
                                if isinstance(m, AIMessage) and m.content and not m.tool_calls:
                                    final_reply = m.content
                else:
                    # messages 通道：LLM token 增量
                    chunk, meta = payload
                    if isinstance(chunk, AIMessageChunk):
                        node = (meta or {}).get("langgraph_node", "")
                        text = chunk.content
                        if isinstance(text, list):  # 多模态内容块列表 → 拼接文本部分
                            text = "".join(
                                p.get("text", "") if isinstance(p, dict) else str(p) for p in text
                            )
                        # 仅直播 agent 节点产出的文本（工具节点消息为完整 ToolMessage，
                        # 过程展示已由 updates 通道负责）
                        if node == "agent" and text:
                            # 正文到达：静默期结束，重置活跃度状态
                            think_fragments = 0
                            last_think_emit = 0.0
                            silence_start = time.monotonic()
                            # 启用审阅层时先收集初稿、审阅后再输出终稿（不直播初稿）
                            if self._review_layer is None:
                                yield {"type": "delta", "text": text}
                        elif node == "agent":
                            # 空内容片段：思考中（或工具调用参数流式传输中），
                            # 节流上报活跃度，让静默等待可见（首个片段立即上报）
                            think_fragments += 1
                            elapsed = time.monotonic() - silence_start
                            if think_fragments == 1 or elapsed - last_think_emit >= 1.0:
                                last_think_emit = elapsed
                                yield {
                                    "type": "thinking",
                                    "elapsed": round(elapsed, 1),
                                    "fragments": think_fragments,
                                }

            if not final_reply:
                final_reply = "抱歉，我未能生成回复。请尝试简化问题或分步提问。"

            # ReAct 之外统一审阅：全量证据、不裁剪；审阅只出终稿
            # 先打印主循环费用（最后一条 API 调用的费用），审阅费用单独打印
            if self.cost_tracker.last_cost > 0:
                usage = self.cost_tracker.last_usage
                token_info = f"输入: {usage.get('prompt_tokens', 0)} | 输出: {usage.get('completion_tokens', 0)}"
                print(f"\n[API费用] ¥{self.cost_tracker.last_cost:.4f} | {token_info} | 累计: ¥{self.cost_tracker.total_cost:.4f}")

            pre_review_total = self.cost_tracker.total_cost
            if self._review_layer is not None:
                # 让前端感知“审阅中”
                yield {"type": "reviewing", "text": "正在审阅初稿…"}
            final_reply = self._apply_review(round_messages, final_reply, history_summary)
            review_cost = self.cost_tracker.total_cost - pre_review_total
            if review_cost > 0:
                print(f"[审阅费用] ¥{review_cost:.4f} | 累计: ¥{self.cost_tracker.total_cost:.4f}")

            yield {"type": "final", "text": final_reply}
        except Exception as e:
            error_msg, structured = self._classify_error(e)
            print(f"\n❌ {error_msg}")
            yield {"type": "final", "text": error_msg}
            return

    def _classify_error(self, e: Exception) -> tuple:
        """将异常分类为结构化错误信息

        Returns:
            (error_msg, is_structured): 用户可见的错误文本，是否为已知结构化异常
        """
        # 1. isinstance 匹配（优先）
        if isinstance(e, GraphRecursionError):
            return (
                AgentRecursionLimitError(self._recursion_limit).__str__(),
                True,
            )

        if isinstance(e, (APITimeoutError, asyncio.TimeoutError)):
            return (
                LLMConnectionError(str(e), model=self.model, timeout=self.llm.timeout).__str__(),
                True,
            )

        if isinstance(e, APIConnectionError):
            return (
                LLMConnectionError(str(e), model=self.model).__str__(),
                True,
            )

        # 2. 字符串 fallback（兜底，处理包装过的异常）
        err_str = str(e).lower()

        if "recursion_limit" in err_str or "recursion" in err_str:
            return (
                AgentRecursionLimitError(self._recursion_limit).__str__(),
                True,
            )

        if "timeout" in err_str or "timed out" in err_str:
            return (
                LLMConnectionError(str(e), model=self.model, timeout=self.llm.timeout).__str__(),
                True,
            )

        if any(kw in err_str for kw in ("connection", "connect", "network", "unreachable")):
            return (
                LLMConnectionError(str(e), model=self.model).__str__(),
                True,
            )

        # 未知错误
        return f"Agent 执行出错：{e}", False

    # ----- 会话空间管理（运行架构：Agent 实例 / 会话空间 / 对话单元） -----
    @property
    def session_manager(self):
        """会话管理模块（新建 / 删除 / 切换 / 会话要素保存）"""
        return self._session_manager

    @property
    def current_session(self):
        """当前会话空间（sid + thread_id + 会话要素）"""
        return self._session_manager.current if self._session_manager is not None else None

    def new_session(self):
        """新建会话空间：新 sid + 新 thread_id + 空缓存（旧会话由调用方先保存）"""
        if self._session_manager is None:
            raise RuntimeError("会话管理模块未装配")
        space = self._session_manager.create()
        self._thread_id = space.thread_id
        return space

    def switch_session(self, sid: str):
        """切换到历史会话空间：载入档案 + 缓存（旧会话由调用方先保存）"""
        if self._session_manager is None:
            raise RuntimeError("会话管理模块未装配")
        space = self._session_manager.switch(sid)
        if space is None:
            raise ValueError(f"会话不存在：{sid}")
        self._thread_id = space.thread_id
        return space

    def save_session(self, messages=None):
        """保存当前会话要素（messages=None 时只保存缓存资源）"""
        if self._session_manager is None:
            return None
        return self._session_manager.save(messages)

    def delete_session(self, sid: str) -> bool:
        """删除会话空间的三类要素（档案 + 缓存 + checkpointer 线程）"""
        if self._session_manager is None:
            return False
        return self._session_manager.delete(sid)

    @property
    def thread_id(self) -> str:
        """当前会话线程 id（持久化 checkpointer 按此隔离/恢复会话历史）"""
        return self._thread_id

    @property
    def round_count(self) -> int:
        """对话轮数（从 checkpointer 获取，经编译图 get_state 读取 StateSnapshot）

        修复（2026-09-11）：旧实现用 checkpointer.get()——它返回 Checkpoint 字典，
        dict 的 .values 内置方法让 `state.values.get()` 必然抛 AttributeError 被静默
        吞掉，轮数恒为 0（Web 侧边栏首次展示该值才暴露）。改用 graph.get_state()。
        """
        try:
            state = self._agent.get_state(self._config)
            if state and state.values:
                msgs = state.values.get("messages", [])
                return sum(1 for m in msgs if isinstance(m, HumanMessage))
        except Exception:
            pass
        return 0


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def _truncate_for_display(obj: Any, max_items: int = 3, max_str_len: int = 60) -> Any:
    """递归截断大对象，用于终端友好显示"""
    if isinstance(obj, dict):
        truncated = {}
        for k, v in obj.items():
            truncated[k] = _truncate_for_display(v, max_items, max_str_len)
        return truncated
    elif isinstance(obj, list):
        if len(obj) > max_items:
            preview = [_truncate_for_display(item, max_items, max_str_len) for item in obj[:max_items]]
            preview.append(f"... (共{len(obj)}条, 已省略{len(obj) - max_items}条)")
            return preview
        return [_truncate_for_display(item, max_items, max_str_len) for item in obj]
    elif isinstance(obj, str):
        if len(obj) > max_str_len:
            return obj[:max_str_len] + "..."
        return obj
    return obj


# ---------------------------------------------------------------------------
# 规划思考显示（CoT/ToT 过程可视化）
# ---------------------------------------------------------------------------
_PLAN_BLOCK_RE = re.compile(r"<plan>(.*?)</plan>", re.DOTALL)


def _print_plan_block(content: str, stage: str = "plan") -> None:
    """显示规划内容，识别 <plan> 块并友好展示 CoT/ToT 过程

    两阶段架构下有两处调用（用 stage 区分标题，避免同一标题连打两次造成
    "规划跑了两遍"的错觉，2026-09-22）：
    - stage="plan"：大脑层·规划分区阶段1 LLM 输出的 <plan> 块（注入前展示）
    - stage="react"：阶段2 ReAct 的 AIMessage.content（模型按系统提示词第17条
      在发起工具调用前自己又写了一份 <plan> 块，属执行阶段临场规划）
    """
    text = (content or "").strip()
    if not text:
        return

    header = (
        "🧭 规划思考（阶段1·大脑层规划分区输出）"
        if stage == "plan"
        else "💭 执行阶段思考（阶段2·ReAct 临场规划）"
    )

    match = _PLAN_BLOCK_RE.search(text)
    if match:
        plan_text = match.group(1).strip()
        print(f"{header}:")
        for line in plan_text.split("\n"):
            line = line.strip()
            if line:
                print(f"   {line}")
        # 规划块之外的补充说明（如注入前缀"## 规划阶段已生成..."）
        rest = _PLAN_BLOCK_RE.sub("", text).strip()
        # 移除注入前缀，只显示有意义的补充文本
        rest = re.sub(r"^##\s*规划阶段已生成以下任务规划.*?\n+", "", rest).strip()
        if rest:
            preview = rest[:150].replace("\n", " ")
            print(f"   → {preview}")
    else:
        # 普通思考文本（无规划块）
        preview = text[:200].replace("\n", " ")
        print(f"\n💭 Thought: {preview}")
