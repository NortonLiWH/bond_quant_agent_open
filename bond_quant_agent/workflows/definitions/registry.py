# -*- coding: utf-8 -*-
"""工作流静态定义注册表。"""

from typing import Dict, List, Optional

from bond_quant_agent.workflows.definitions.base import WorkflowDefinition
from bond_quant_agent.workflows.definitions.intraday import (
    BOND_INTRADAY,
    FUTURES_INTRADAY,
)


WORKFLOW_DEFINITIONS: Dict[str, WorkflowDefinition] = {
    definition.name: definition
    for definition in (BOND_INTRADAY, FUTURES_INTRADAY)
}


def get_workflow_definition(name: str) -> Optional[WorkflowDefinition]:
    """按名称读取工作流静态定义；未知名称返回 None。"""
    if not name:
        return None
    return WORKFLOW_DEFINITIONS.get(name.strip())


def list_workflow_definitions() -> List[WorkflowDefinition]:
    """列出全部工作流静态定义。"""
    return list(WORKFLOW_DEFINITIONS.values())


def validate_workflow_definitions() -> List[str]:
    """校验工作流定义一致性（模块清单 ↔ graph_tool ↔ 静态文本）。

    返回错误清单；空列表表示全部通过。供测试与只读巡检使用。
    """
    errors: List[str] = []
    known_kinds = {"knowledge", "graph"}
    for definition in WORKFLOW_DEFINITIONS.values():
        prefix = f"工作流 {definition.name}"
        if not definition.context_text.strip():
            errors.append(f"{prefix}：context_text 为空")
        if not definition.graph_tool:
            errors.append(f"{prefix}：graph_tool 为空")
            continue

        graph_modules = [m for m in definition.modules if m.kind == "graph"]
        if len(graph_modules) != 1:
            errors.append(f"{prefix}：应声明且仅声明一个 graph 模块")
        elif graph_modules[0].name != definition.graph_tool:
            errors.append(
                f"{prefix}：graph 模块 {graph_modules[0].name} "
                f"与 graph_tool {definition.graph_tool} 不一致"
            )

        for module in definition.modules:
            if module.kind not in known_kinds:
                errors.append(f"{prefix}：未知模块类型 {module.kind}")
            if (
                module.kind == "knowledge"
                and module.description
                and module.description not in definition.context_text
            ):
                errors.append(f"{prefix}：静态文本缺少知识模块 {module.name} 的描述")

        if definition.graph_tool not in definition.context_text:
            errors.append(f"{prefix}：静态文本未引用 graph_tool {definition.graph_tool}")
        if "{" in definition.context_text or "}" in definition.context_text:
            errors.append(f"{prefix}：静态文本含未转义的大括号")

    return errors
