# -*- coding: utf-8 -*-
"""
日内走势分析 StateGraph
========================

专为当日分时走势分析（5min + 30min）设计。

与技术分析 StateGraph 的区别（通过 analysis_type 驱动 compute_factors
和 extract_data_summary_node 内部分支实现，不再使用独立节点）：
- compute_factors：日内跳过 5min（仅 30min 做因子计算），查 memory 获取历史IC
- extract_data_summary_node：日内读 5min K线生成 OHLC 四价时间轴（开/高/低/收，
  缺开高低时降级为仅收益率）/区间/bp算式/昨日对比 + Gvn/Tkn（直接从 K线数据表读取）
  + 30min 因子IC排名（IC来源为memory）
- 昨日收盘从 30min K线推导（上一交易日最后一根非 NaN 收盘 yield），不再单独拉取 daily K线
- 模板固定 intraday.md，频率固定 5min + 30min

全节点流程（6步），StateGraph 内部编排：
START → resolve_time → fetch_kline → clean_data → compute_factors
      → load_template → extract_data_summary → assemble_data_context → END

错误处理：任何节点失败 → 设置 state["error"] → 跳转 END。
本 Graph 内部不调用 LLM；assemble_data_context 节点只组装「数据摘要 + 报告模板」，
写入 state["report"]（GraphResult），由外层 Agent LLM 消费生成最终报告。
领域知识、准则、历史分析由工作流静态文本引导主 LLM 在 ReAct 中按需获取，
不再由本 Graph 的 load_knowledge 节点注入。
"""

from langgraph.graph import END, START, StateGraph

from bond_quant_agent.workflows.constants import FREQ_DISPLAY_MAP
from bond_quant_agent.workflows.nodes import NodeFactory
from bond_quant_agent.workflows.state import AnalysisState


# 日内分析默认周期：5分钟 + 30分钟
_INTRADAY_PERIODS = ["5min", "30min"]


def build_intraday_analysis_graph(factory: NodeFactory) -> StateGraph:
    """构建日内走势分析 StateGraph

    节点链：resolve_time → fetch_kline → clean_data → compute_factors
            → load_template → extract_data_summary → assemble_data_context

    与技术分析共享同一套节点函数，日内差异由 analysis_type="intraday"
    驱动 compute_factors（跳过5min、查memory）和 extract_data_summary_node
    （5min时间轴/Gvn-Tkn/昨日对比/IC来源切换）内部分支处理。
    Graph 只交付数据摘要 + 报告模板；知识加载不在 Graph 内。

    Args:
        factory: NodeFactory 实例（持有工具引用和 SessionStore）

    Returns:
        编译后的 StateGraph
    """
    graph = StateGraph(AnalysisState)

    # 添加节点（与技术分析共享同一套节点函数）
    graph.add_node("resolve_time", factory.resolve_time)
    graph.add_node("fetch_kline", factory.fetch_kline)
    graph.add_node("clean_data", factory.clean_data)
    graph.add_node("compute_factors", factory.compute_factors)
    graph.add_node("load_template", factory.load_template)
    graph.add_node("extract_data_summary", factory.extract_data_summary_node)
    graph.add_node("assemble_data_context", factory.assemble_data_context)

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
        {"continue": "assemble_data_context", "error": END},
    )
    graph.add_conditional_edges(
        "assemble_data_context",
        NodeFactory.check_error,
        {"continue": END, "error": END},
    )

    # 入口边
    graph.add_edge(START, "resolve_time")

    return graph.compile()


def prepare_intraday_analysis_state(
    bond_code: str,
    frequencies: list = None,
    price_type: str = "yield",
    start_date: str = None,
    end_date: str = None,
    use_cache: bool = False,
    local_kline_file: str = None,
) -> dict:
    """准备日内走势分析 StateGraph 的初始状态

    Args:
        bond_code:   债券代码（纯数字，如 2600002、260205）
        frequencies: 手动指定频率列表（覆盖默认 5min+30min），如 ["5min","30min"]
        price_type:  "yield" 或 "clean_price"
        start_date:  用户指定起始日期（YYYY-MM-DD），可选；指定后覆盖工作流默认范围
        end_date:    用户指定结束日期（YYYY-MM-DD），可选
        use_cache:   缓存复用策略（False=总是刷新[默认]，True=复用 SS 中同会话已拉取的数据）
        local_kline_file: 数据源开关：本地K线文件路径（CSV/XLSX）。非空时 fetch_kline 从本地文件读取，而非调用 dm_api

    Returns:
        初始 state 字典
    """
    periods = frequencies if frequencies else _INTRADAY_PERIODS
    # analysis_type 恒为 "intraday"：供 _compute_date_range 命中 INTRADAY_RANGES，
    # 供 load_template 选 intraday.md
    template_type = "intraday"

    period_labels = [FREQ_DISPLAY_MAP.get(k, k) for k in periods]
    print(f"[StateGraph] 日内走势分析：{bond_code}（{' + '.join(period_labels)}）")

    date_range_override = None
    if start_date or end_date:
        date_range_override = {"start": start_date or "", "end": end_date or ""}

    return {
        "messages": [],
        "bond_code": bond_code,
        "frequencies": periods,
        "analysis_type": template_type,
        # 现券标的判别门（期货走 futures_intraday_analysis 的独立入口）
        "instrument_type": "bond",
        "price_type": price_type,
        "data_tags": {},
        "cleaned_tags": {},
        "o_tags": {},
        "factor_tags": {},
        "memory_rankings": {},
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
