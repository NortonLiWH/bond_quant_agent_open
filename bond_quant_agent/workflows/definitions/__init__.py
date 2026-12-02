# -*- coding: utf-8 -*-
"""工作流静态定义：工作层·任务编排维度。"""

from bond_quant_agent.workflows.definitions.base import WorkflowDefinition
from bond_quant_agent.workflows.definitions.registry import (
    WORKFLOW_DEFINITIONS,
    get_workflow_definition,
    list_workflow_definitions,
)

__all__ = [
    "WorkflowDefinition",
    "WORKFLOW_DEFINITIONS",
    "get_workflow_definition",
    "list_workflow_definitions",
]
