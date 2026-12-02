# -*- coding: utf-8 -*-
"""ReviewBundle：从本轮 ReAct 消息中全量抽取审阅证据。"""

from dataclasses import dataclass
from typing import Any, List

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage


# 知识类工具：这些 ToolMessage 归入“详细知识”
_KNOWLEDGE_TOOLS = {
    "knowledge_index",
    "query_domain_knowledge",
    "query_decision_logic",
    "query_analysis_history",
    "query_analysis_data",
}


def _message_text(message: Any) -> str:
    """把消息内容统一转成文本（兼容 content 为分块列表）。"""
    content = getattr(message, "content", "")
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return content if isinstance(content, str) else str(content or "")


def _message_role(message: Any) -> str:
    if isinstance(message, HumanMessage):
        return "用户"
    if isinstance(message, SystemMessage):
        return "系统"
    if isinstance(message, AIMessage):
        return "Agent"
    return getattr(message, "name", "") or "工具"


def _format_trace(messages: List[Any]) -> str:
    """全量记录本轮消息（含工具调用参数与工具结果），不裁剪。"""
    lines: List[str] = []
    for message in messages:
        if isinstance(message, AIMessage) and getattr(message, "tool_calls", None):
            for call in message.tool_calls:
                lines.append(
                    f"[工具调用] {call.get('name', '?')}"
                    f"({call.get('args', {})})"
                )
            if message.content:
                lines.append(f"[Agent] {_message_text(message)}")
            continue
        role = _message_role(message)
        text = _message_text(message)
        if text:
            lines.append(f"[{role}] {text}")
        elif not isinstance(message, (AIMessage, HumanMessage, SystemMessage)):
            lines.append(f"[{role}] （空）")
    return "\n\n".join(lines)


@dataclass
class ReviewBundle:
    """审阅证据包：五项初始上下文 + 工作流静态文本 + 详细知识 + GraphResult + 初稿。"""

    system_prompt: str = ""
    cognitive_directory: str = ""
    history: str = ""
    user_input: str = ""
    plan: str = ""
    workflow_context: str = ""
    knowledge: str = ""
    graph_result: str = ""
    draft: str = ""
    trace: str = ""
    analysis_type: str = "generic"
    graph_tool: str = ""


def build_review_bundle(
    *,
    system_prompt: str,
    cognitive_directory: str,
    history: str,
    messages: List[Any],
    draft: str,
) -> ReviewBundle:
    """从本轮 ReAct 消息构建审阅证据包。

    全量传递：不裁剪、不摘要；`messages` 应为本轮进入 ReAct 的实际消息
    （五项初始上下文中的用户消息/任务方案 + 本轮工具消息）。
    """
    bundle = ReviewBundle(
        system_prompt=system_prompt or "",
        cognitive_directory=cognitive_directory or "",
        history=history or "",
        draft=draft or "",
        trace=_format_trace(messages),
    )

    knowledge_parts: List[str] = []
    graph_parts: List[str] = []
    for message in messages:
        if isinstance(message, HumanMessage) and not bundle.user_input:
            bundle.user_input = _message_text(message)
            continue
        if isinstance(message, SystemMessage):
            text = _message_text(message)
            if text and ("<plan>" in text or "规划阶段" in text or "workflow_request" in text):
                bundle.plan = text
            continue

        name = getattr(message, "name", "") or ""
        if not name:
            continue
        text = _message_text(message)
        if name == "load_workflow":
            bundle.workflow_context = text
        elif name in _KNOWLEDGE_TOOLS or name.startswith("query_"):
            knowledge_parts.append(f"### {name}\n{text}")
        elif name.startswith("run_"):
            graph_parts.append(f"### {name}\n{text}")
            if not bundle.graph_tool:
                bundle.graph_tool = name

    bundle.knowledge = "\n\n".join(knowledge_parts)
    bundle.graph_result = "\n\n".join(graph_parts)

    if bundle.graph_tool.startswith("run_futures"):
        bundle.analysis_type = "futures"
    elif bundle.graph_tool.startswith(("run_intraday", "run_technical", "run_factor")):
        bundle.analysis_type = "bonds"

    return bundle
