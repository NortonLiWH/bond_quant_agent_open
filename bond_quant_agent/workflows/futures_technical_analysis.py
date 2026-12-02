# -*- coding: utf-8 -*-
"""
期货技术分析 StateGraph

全节点流程（7步），StateGraph 内部编排（第1-4步）：
START → resolve_time → fetch_futures_kline → clean_data → compute_factors
      → load_template → extract_data_summary → load_knowledge → assemble_context → END

与债券技术分析 StateGraph 的区别：
- fetch_futures_kline 节点调用 futures_kline API（而非 bond_kline）
- 使用 futures_technical.md 模板（针对期货特性设计）
- 价格类型为 net_price（期货无 yield 概念）

本 Graph 内部不调用 LLM；assemble_context 节点组装「完整上下文」
写入 state["report"]，由外层 Agent LLM 消费生成最终报告。
"""

from langgraph.graph import END, START, StateGraph

from bond_quant_agent.workflows.constants import FREQ_DISPLAY_MAP
from bond_quant_agent.workflows.nodes import NodeFactory
from bond_quant_agent.workflows.state import AnalysisState


# 期货技术分析默认周期：日线 + 30分钟（2026-09-16 起，与债券技术分析同构，移除60min）
_DAILY_PERIODS = ["daily", "30min"]
# 日内分析默认周期：5分钟 + 30分钟
_INTRADAY_PERIODS = ["5min", "30min"]


def build_futures_technical_analysis_graph(factory: NodeFactory) -> StateGraph:
    """构建期货技术分析 StateGraph

    全节点流程第1-4步（StateGraph 内部）：
    resolve_time → fetch_futures_kline → clean_data → compute_factors
    → load_template → extract_data_summary → load_knowledge → assemble_context

    Args:
        factory: NodeFactory 实例（持有工具引用和 SessionStore）

    Returns:
        编译后的 StateGraph
    """
    graph = StateGraph(AnalysisState)

    # 添加节点（fetch_futures_kline 为期货专用，其余复用）
    graph.add_node("resolve_time", factory.resolve_time)
    graph.add_node("fetch_futures_kline", factory.fetch_futures_kline)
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
        {"continue": "fetch_futures_kline", "error": END},
    )
    graph.add_conditional_edges(
        "fetch_futures_kline",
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


def prepare_futures_technical_analysis_state(
    futures_code: str,
    analysis_type: str = "daily",
    frequencies: list = None,
    start_date: str = None,
    end_date: str = None,
    use_cache: bool = False,
) -> dict:
    """准备期货技术分析 StateGraph 的初始状态

    Args:
        futures_code:  期货代码（如 T2609、TL2609）
        analysis_type: "daily" 或 "intraday"
        frequencies:   手动指定通用频率列表（覆盖 analysis_type 默认值），如 ["30min","daily"]
        start_date:    用户指定起始日期（YYYY-MM-DD），可选；指定后覆盖工作流默认范围
        end_date:      用户指定结束日期（YYYY-MM-DD），可选
        use_cache:     缓存复用策略（False=总是刷新[默认]，True=复用 SS 中同会话已拉取的数据）

    Returns:
        初始 state 字典
    """
    # 确定周期
    if frequencies:
        periods = frequencies
    elif analysis_type == "intraday":
        periods = _INTRADAY_PERIODS
    else:
        periods = _DAILY_PERIODS

    # 期货使用专用模板
    template_type = "futures_technical"

    period_labels = [FREQ_DISPLAY_MAP.get(k, k) for k in periods]
    print(f"[StateGraph] 期货技术分析：{futures_code}（{' + '.join(period_labels)}）")

    date_range_override = None
    if start_date or end_date:
        date_range_override = {"start": start_date or "", "end": end_date or ""}

    return {
        "messages": [],
        "bond_code": futures_code,  # 复用 bond_code 字段
        "frequencies": periods,
        "analysis_type": template_type,
        "price_type": "net_price",  # 期货使用 net_price
        "data_tags": {},
        "cleaned_tags": {},
        "o_tags": {},
        "factor_tags": {},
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
    }
