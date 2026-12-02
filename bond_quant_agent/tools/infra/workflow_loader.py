# -*- coding: utf-8 -*-
"""load_workflow：读取工作流静态文本的只读工具。

工作流是工作层·任务编排维度的静态定义；本工具只读取 context_text 并原样返回，
不装配、不渲染、不执行工作流、不调 Graph、不加载知识正文。
"""

from typing import Optional

from langchain_core.tools import tool
from pydantic import Field

from bond_quant_agent.workflows.definitions.registry import (
    get_workflow_definition,
    list_workflow_definitions,
)


@tool
def load_workflow(
    name: str = Field(
        description="工作流名称，如 intraday_analysis（现券日内）、futures_intraday_analysis（期货日内）"
    ),
    params: Optional[dict] = Field(
        description="本轮参数（可选）。仅用于校验/日志，不改变工作流静态文本。",
        default=None,
    ),
) -> str:
    """读取工作流静态定义，返回工作流上下文（静态文本）。

    本工具是只读工具：不执行工作流、不调 Graph、不加载知识正文。
    工作流上下文储存在工作流定义中，原样返回给主 LLM，由主 LLM 按文本执行后续 ReAct 步骤。
    """
    definition = get_workflow_definition(name)
    if definition is None:
        available = "、".join(d.name for d in list_workflow_definitions())
        return f"执行失败：未知工作流 '{name}'。可用工作流：{available}"
    return definition.context_text


load_workflow.metadata = {"category": "infra", "tags": ["workflow", "static", "readonly"]}
