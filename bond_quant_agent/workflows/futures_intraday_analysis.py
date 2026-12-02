# -*- coding: utf-8 -*-
"""
期货日内走势分析 StateGraph（独立工作流）
============================================

由现券日内工作流（intraday_analysis.py）复制并按期货口径改造，与
technical_analysis.py → futures_technical_analysis.py 的范式一致：
- 独立 8 节点 StateGraph，取数节点使用 fetch_futures_kline（期货专用）
- 独立工具入口 run_futures_intraday_analysis
- 独立模板 futures_intraday.md（由 load_template 按 instrument_type 选择）
- price_type="net_price"，方向映射：价格上行=多、下行=空

节点内部仍复用 NodeFactory 的共享节点函数：
- clean_data / compute_factors / extract_data_summary / load_knowledge / assemble_context
  由 state 的 instrument_type="futures" 驱动期货口径分支（因子槽、价格列、量仓、知识层）

业务流程（Graph 内部零 LLM）：
START → resolve_time → fetch_futures_kline → clean_data → compute_factors
      → load_template → extract_data_summary → assemble_data_context → END

Graph 只交付数据摘要 + 报告模板；领域知识、准则、历史分析由工作流静态文本
引导主 LLM 在 ReAct 中按需获取，不再由 Graph 的 load_knowledge 节点注入。
"""

from langgraph.graph import END, START, StateGraph

from bond_quant_agent.workflows.constants import FREQ_DISPLAY_MAP, is_futures_code
from bond_quant_agent.workflows.nodes import NodeFactory
from bond_quant_agent.workflows.state import AnalysisState


# 日内分析默认周期：5分钟 + 30分钟（与现券日内一致）
_INTRADAY_PERIODS = ["5min", "30min"]


def build_futures_intraday_analysis_graph(factory: NodeFactory) -> StateGraph:
    """构建期货日内走势分析 StateGraph

    节点链：resolve_time → fetch_futures_kline → clean_data → compute_factors
            → load_template → extract_data_summary → assemble_data_context

    与现券日内工作流结构同构，差异仅在取数节点（futures_kline）与初始状态
    （instrument_type="futures" / price_type="net_price"）。
    Graph 只交付数据摘要 + 报告模板；知识加载不在 Graph 内。

    Args:
        factory: NodeFactory 实例（持有工具引用和 SessionStore）

    Returns:
        编译后的 StateGraph
    """
    graph = StateGraph(AnalysisState)

    graph.add_node("resolve_time", factory.resolve_time)
    graph.add_node("fetch_futures_kline", factory.fetch_futures_kline)
    graph.add_node("clean_data", factory.clean_data)
    graph.add_node("compute_factors", factory.compute_factors)
    graph.add_node("load_template", factory.load_template)
    graph.add_node("extract_data_summary", factory.extract_data_summary_node)
    graph.add_node("assemble_data_context", factory.assemble_data_context)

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


def prepare_futures_intraday_analysis_state(
    futures_code: str,
    frequencies: list = None,
    start_date: str = None,
    end_date: str = None,
    use_cache: bool = False,
) -> dict:
    """准备期货日内走势分析 StateGraph 的初始状态

    Args:
        futures_code: 期货合约代码（如 T2612、TL2612、TF2612、TS2612）
        frequencies:  手动指定频率列表（覆盖默认 5min+30min）
        start_date:   用户指定起始日期（YYYY-MM-DD），可选
        end_date:     用户指定结束日期（YYYY-MM-DD），可选
        use_cache:    缓存复用策略（False=总是刷新[默认]，True=复用 SS 中同会话已拉取的数据）

    Returns:
        初始 state 字典

    Raises:
        ValueError: 代码不是期货合约格式（字母品种前缀 + 数字合约月份）
    """
    if not is_futures_code(futures_code):
        raise ValueError(
            f"期货日内分析要求期货合约代码（如 T2612/TL2612/TF2612/TS2612），"
            f"当前代码 '{futures_code}' 不符合期货代码格式；现券请使用 run_intraday_analysis。"
        )

    periods = frequencies if frequencies else _INTRADAY_PERIODS
    period_labels = [FREQ_DISPLAY_MAP.get(k, k) for k in periods]
    print(f"[StateGraph] 期货日内走势分析：{futures_code}（{' + '.join(period_labels)}）")

    date_range_override = None
    if start_date or end_date:
        date_range_override = {"start": start_date or "", "end": end_date or ""}

    return {
        "messages": [],
        "bond_code": futures_code,       # state 复用 bond_code 字段承载标的代码
        "frequencies": periods,
        # analysis_type 保持 "intraday"：复用跳过5min因子/30min裁剪/日内摘要等分支
        "analysis_type": "intraday",
        # 标的判别门：驱动 fetch_kline 委托期货取数、知识层注入口径、模板与摘要口径
        "instrument_type": "futures",
        # 期货无收益率概念，统一价格口径（信号表方向：信号>0→价格上行→多）
        "price_type": "net_price",
        "data_tags": {},
        "cleaned_tags": {},
        "o_tags": {},
        "factor_tags": {},
        "memory_rankings": {},
        "memory_ic_maps": {},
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
