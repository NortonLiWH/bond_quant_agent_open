# -*- coding: utf-8 -*-
"""认知目录独立预加载

约束（2026-11-21）：主提示词保持现有架构与内容，不能修改 prompts.py。
因此认知目录不拼进主提示词，而是作为独立的 SystemMessage，在每次模型调用前
紧随主提示词之后注入。

顺序：主提示词 -> 认知目录 -> 对话消息
"""

from typing import Any, List

from langchain_core.messages import BaseMessage, SystemMessage


def make_agent_prompt(system_prompt: str, cognitive_directory: str):
    """构造 create_react_agent 的 prompt 可调用对象

    Args:
        system_prompt: 现有主提示词（原样传入，不修改）
        cognitive_directory: 简单描述目录文本（全量 L1）；为空时不注入

    Returns:
        接收 LangGraph state、返回消息列表的函数
    """

    def _prompt(state: Any) -> List[BaseMessage]:
        if isinstance(state, dict):
            messages = state.get("messages", [])
        else:
            messages = getattr(state, "messages", [])

        preloaded: List[BaseMessage] = [SystemMessage(content=system_prompt)]
        if cognitive_directory:
            preloaded.append(SystemMessage(content=cognitive_directory))
        return preloaded + list(messages or [])

    return _prompt
