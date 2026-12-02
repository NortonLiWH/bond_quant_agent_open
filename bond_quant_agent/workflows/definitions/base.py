# -*- coding: utf-8 -*-
"""工作流静态定义数据结构。"""

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple


@dataclass(frozen=True)
class WorkflowModule:
    """工作流的组成模块（知识 / Graph）。

    模块清单声明工作流的组合关系：工作流负责编排，Graph 只是其中一个模块。
    """

    kind: str          # "knowledge" | "graph"
    name: str          # 知识主题标识 / Graph 工具名
    description: str = ""


@dataclass(frozen=True)
class WorkflowDefinition:
    """工作流是工作层中的静态定义，不创建实例、不做运行时装配。

    Attributes:
        name:        工作流名称（大脑层·规划分区 <workflow_request> 使用）
        title:       展示名称
        description: 一句话说明（认知目录使用）
        graph_tool:  工作流后续要调用的 Graph 编排单元工具名
        context_text: 储存在工作流中的静态文本，由 load_workflow 原样返回
        params:      参数说明（仅用于认知目录/校验，不改变静态文本）
        modules:     组成模块清单（知识模块 / Graph 模块），静态文本由它生成
        constraints: 工作流级约束（报告工序、保存询问、审阅边界等）
    """

    name: str
    title: str
    description: str
    graph_tool: str
    context_text: str
    params: Dict[str, Any] = field(default_factory=dict)
    modules: Tuple[WorkflowModule, ...] = ()
    constraints: Tuple[str, ...] = ()


def compose_context_text(
    *,
    title: str,
    modules: Tuple[WorkflowModule, ...],
    constraints: Tuple[str, ...],
) -> str:
    """按模块清单生成工作流静态文本（定义加载时执行一次）。

    生成的仍是静态字符串，运行期不做装配；load_workflow 原样返回。
    """
    if not modules:
        raise ValueError("工作流至少需要一个模块")
    graphs = [m for m in modules if m.kind == "graph"]
    if not graphs:
        raise ValueError("工作流至少需要一个 graph 模块")

    knowledge = [m for m in modules if m.kind == "knowledge"]
    lines = [f"## 工作流：{title}", "", "## 工作流步骤（load_workflow 之后）"]
    step = 1
    if knowledge:
        desc = "、".join(m.description or m.name for m in knowledge)
        lines.append(f"{step}. 调取{desc}。")
        step += 1
    for module in graphs:
        suffix = f"（{module.description}）" if module.description else ""
        lines.append(f"{step}. 调用 {module.name} 获取 GraphResult{suffix}。")
        step += 1
    knowledge_ref = "第 1 步详细知识" if knowledge else "详细知识"
    lines.append(
        f"{step}. 基于「五项初始上下文 + 本工作流静态文本 + {knowledge_ref} + GraphResult」"
        f"生成{title}报告初稿。"
    )
    step += 1
    lines.append(f"{step}. 输出初稿正文，不再调用任何工具。")
    if constraints:
        lines.extend(["", "## 关键约束"])
        lines.extend(f"- {item}" for item in constraints)
    return "\n".join(lines) + "\n"
