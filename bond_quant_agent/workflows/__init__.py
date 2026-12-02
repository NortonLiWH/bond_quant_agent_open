# -*- coding: utf-8 -*-
"""
workflows — LangGraph StateGraph 确定性工作流

将数据管线拆分为显式 StateGraph 节点，
LLM 仅在报告生成节点被调用，报告存入 state["report"] 待用户显式保存。

架构：LLM 作为调度中枢，自主决定调用哪些工作流工具、调用几次。

子模块：
    state              — 共享 AnalysisState 结构
    nodes              — 可复用节点函数
    technical_analysis — 技术分析 StateGraph
    factor_analysis    — 因子分析 StateGraph
"""
