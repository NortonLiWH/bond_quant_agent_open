# -*- coding: utf-8 -*-
"""
技术分析 StateGraph

全节点流程（7步）：
第1步 数据和数据摘要生成：resolve_time→fetch_kline→clean_data→compute_factors→load_template→extract_data_summary
第2步 加载知识：load_knowledge（领域知识+决策逻辑+跨会话历史分析）
第3步 加载模板：load_template（已含在第1步链路中）
第4步 组装完整上下文：assemble_context → 返回 LLM
第5步 LLM 输出报告（外层 Agent，非 StateGraph）
第6步 LLM 审核报告（外层 Agent，非 StateGraph）
第7步 输出审核后结果（外层 Agent，非 StateGraph）

StateGraph 内部编排（第1-4步）：
START → resolve_time → fetch_kline → clean_data → compute_factors
      → load_template → extract_data_summary → load_knowledge → assemble_context → END

错误处理：任何节点失败 → 设置 state["error"] → 跳转 END。
本 Graph 内部不调用 LLM；assemble_context 节点组装「完整上下文」
写入 state["report"]，由外层 Agent LLM 消费生成最终报告。
"""

from langgraph.graph import END, START, StateGraph

from bond_quant_agent.workflows.constants import FREQ_DISPLAY_MAP
from bond_quant_agent.workflows.nodes import NodeFactory
from bond_quant_agent.workflows.state import AnalysisState


# 日度技术分析默认周期：日线 + 30分钟
_DAILY_PERIODS = ["daily", "30min"]
# 注：日内分析默认周期 _INTRADAY_PERIODS 已迁入 intraday_analysis.py


def build_technical_analysis_graph(factory: NodeFactory) -> StateGraph:
    """构建技术分析 StateGraph

    全节点流程第1-4步（StateGraph 内部）：
    resolve_time → fetch_kline → clean_data → compute_factors
    → load_template → extract_data_summary → load_knowledge → assemble_context

    Args:
        factory: NodeFactory 实例（持有工具引用和 SessionStore）

    Returns:
        编译后的 StateGraph
    """
    graph = StateGraph(AnalysisState)

    # 添加节点
    graph.add_node("resolve_time", factory.resolve_time)
    graph.add_node("fetch_kline", factory.fetch_kline)
    graph.add_node("clean_data", factory.clean_data)
    graph.add_node("compute_factors", factory.compute_factors)
    graph.add_node("load_template", factory.load_template)
    graph.add_node("extract_data_summary", factory.extract_data_summary_node)
    graph.add_node("load_knowledge", factory.load_knowledge)
    graph.add_node("assemble_context", factory.assemble_context)

    # 错误处理：每个节点后检查 error
    graph.add_conditional_edges(
        "resolve_time",
        NodeFactory.check_error,
        {"continue": "fetch_kline", "error": END},
    )
    graph.add_conditional_edges(
        "fetch_kline",
        NodeFactory.check_error,
        {"continue": "clean_data", "error": END},
    )
    graph.add_conditional_edges(
        "clean_data",
        NodeFactory.check_error,
        {"continue": "compute_factors", "error": END},
    )
    graph.add_conditional_edges(
        "compute_factors",
        NodeFactory.check_error,
        {"continue": "load_template", "error": END},
    )
    graph.add_conditional_edges(
        "load_template",
        NodeFactory.check_error,
        {"continue": "extract_data_summary", "error": END},
    )
    graph.add_conditional_edges(
        "extract_data_summary",
        NodeFactory.check_error,
        {"continue": "load_knowledge", "error": END},
    )
    graph.add_conditional_edges(
        "load_knowledge",
        NodeFactory.check_error,
        {"continue": "assemble_context", "error": END},
    )
    graph.add_conditional_edges(
        "assemble_context",
        NodeFactory.check_error,
        {"continue": END, "error": END},
    )

    # 入口边
    graph.add_edge(START, "resolve_time")

    return graph.compile()


def prepare_technical_analysis_state(
    bond_code: str,
    frequencies: list = None,
    price_type: str = "yield",
    start_date: str = None,
    end_date: str = None,
    use_cache: bool = False,
    local_kline_file: str = None,
) -> dict:
    """准备日度技术分析 StateGraph 的初始状态

    Args:
        bond_code:   债券代码
        frequencies: 手动指定通用频率列表（覆盖默认值），如 ["30min","daily"]
        price_type:  "yield" 或 "clean_price"
        start_date:  用户指定起始日期（YYYY-MM-DD），可选；指定后覆盖工作流默认范围
        end_date:    用户指定结束日期（YYYY-MM-DD），可选
        use_cache:   缓存复用策略（False=总是刷新[默认]，True=复用 SS 中同会话已拉取的数据）
        local_kline_file: 数据源开关：本地K线文件路径（CSV/XLSX）。非空时 fetch_kline 从本地文件读取，而非调用 dm_api

    Returns:
        初始 state 字典
    """
    # 确定周期（日度技术分析专用；日内分析请使用 prepare_intraday_analysis_state）
    periods = frequencies if frequencies else _DAILY_PERIODS

    # 模板类型恒为 daily_technical
    template_type = "daily_technical"

    period_labels = [FREQ_DISPLAY_MAP.get(k, k) for k in periods]
    print(f"[StateGraph] 日度技术分析：{bond_code}（{' + '.join(period_labels)}）")

    date_range_override = None
    if start_date or end_date:
        date_range_override = {"start": start_date or "", "end": end_date or ""}

    return {
        "messages": [],
        "bond_code": bond_code,
        "frequencies": periods,
        "analysis_type": template_type,
        "price_type": price_type,
        "data_tags": {},
        "cleaned_tags": {},
        "o_tags": {},
        "factor_tags": {},
        "memory_rankings": {},   # 日度技术分析不使用，保持 schema 一致
        "template": "",
        "data_summary": "",
        "domain_knowledge": "",
        "decision_logic": "",
        "analysis_history": "",
        "report": "",
        "error": None,
        "time_info": None,
        "current_datetime": None,
        "date_range_override": date_range_override,
        "period_results": [],
        "structured_signal": None,
        "saved_report_path": None,
        "use_cache": use_cache,
        "local_kline_file": local_kline_file or "",
    }
