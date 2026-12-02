# -*- coding: utf-8 -*-
"""
因子分析 StateGraph

全节点流程（9节点），StateGraph 内部编排（第1-4步）：
START → resolve_time → fetch_kline → clean_data → compute_factors(IC)
      → load_template → extract_data_summary → load_knowledge → assemble_context
      → prepare_factor_save → END

默认流程：默认只跑 30min 单周期（30天数据范围；可通过 frequency/frequencies 覆盖为其他单或多周期）。
compute_factors 节点额外计算 IC 评估。
本 Graph 内部不调用 LLM；assemble_context 节点组装「完整上下文」
写入 state["report"]，由外层 Agent LLM 消费生成最终报告。
prepare_factor_save 节点产出「待保存清单」（分层存档升级 2026-09-08：快照保存需用户确认，
不自动落盘；用户同意后由外层 LLM 调 save_analysis_snapshot 保存快照+名录，
再按需调 save_factor_performance 存入因子层）。
"""

from langgraph.graph import END, START, StateGraph

from bond_quant_agent.workflows.constants import FREQ_DISPLAY_MAP, is_futures_code
from bond_quant_agent.workflows.nodes import NodeFactory
from bond_quant_agent.workflows.state import AnalysisState


def build_factor_analysis_graph(factory: NodeFactory) -> StateGraph:
    """构建因子分析 StateGraph

    全节点流程第1-4步（StateGraph 内部）：
    resolve_time → fetch_kline → clean_data → compute_factors
    → load_template → extract_data_summary → load_knowledge → assemble_context
    → prepare_factor_save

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
    graph.add_node("load_knowledge", factory.load_knowledge)
    graph.add_node("assemble_context", factory.assemble_context)
    graph.add_node("prepare_factor_save", factory.prepare_factor_save)

    # 错误处理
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
        {"continue": "prepare_factor_save", "error": END},
    )
    graph.add_conditional_edges(
        "prepare_factor_save",
        NodeFactory.check_error,
        {"continue": END, "error": END},
    )

    # 入口边
    graph.add_edge(START, "resolve_time")

    return graph.compile()


# 因子分析默认周期：30分钟（单周期；如需其他周期可通过 frequency/frequencies 指定）
_DEFAULT_FREQUENCIES = ["30min"]


def prepare_factor_analysis_state(
    bond_code: str,
    frequency: str = None,
    frequencies: list = None,
    price_type: str = "yield",
    start_date: str = None,
    end_date: str = None,
    use_cache: bool = False,
    local_kline_file: str = None,
) -> dict:
    """准备因子分析 StateGraph 的初始状态（支持多周期）

    Args:
        bond_code:  债券代码
        frequency:  单一通用频率（可选，兼容单周期调用），如 "30min"
        frequencies: 通用频率列表（可选），优先于 frequency；都不传时使用默认单周期
                     ["30min"]
        price_type: "yield" 或 "clean_price"（债券）；期货合约代码（如 TL2612）自动强制为 "net_price"（价格口径）
        start_date: 用户指定起始日期（YYYY-MM-DD），可选；指定后覆盖工作流默认范围
        end_date:   用户指定结束日期（YYYY-MM-DD），可选
        use_cache:  缓存复用策略（False=总是刷新[默认]，True=复用 SS 中同会话已拉取的数据）
        local_kline_file: 数据源开关：本地K线文件路径（CSV/XLSX）。非空时 fetch_kline 从本地文件读取，而非调用 dm_api

    Returns:
        初始 state 字典
    """
    # 确定周期：frequencies > frequency > 默认单周期（30min）
    if frequencies:
        periods = frequencies
    elif frequency:
        periods = [frequency]
    else:
        periods = list(_DEFAULT_FREQUENCIES)

    # 标的类型识别：期货合约（字母品种前缀+4位数字）自动切换价格口径。
    # 期货无收益率概念，统一走 net_price（与期货技术分析一致）——factor_pool 非 yield
    # 分支会自动识别 close_price 列；fetch_kline 据 instrument_type 委托期货K线节点。
    if is_futures_code(bond_code):
        instrument_type = "futures"
        if price_type != "net_price":
            print(f"[StateGraph] 期货标的 {bond_code}：price_type 由 '{price_type}' 强制为 'net_price'（价格口径）")
        price_type = "net_price"
    else:
        instrument_type = "bond"

    labels = [FREQ_DISPLAY_MAP.get(p, p) for p in periods]
    print(f"[StateGraph] 因子分析：{bond_code}（{' + '.join(labels)}）")

    date_range_override = None
    if start_date or end_date:
        date_range_override = {"start": start_date or "", "end": end_date or ""}

    return {
        "messages": [],
        "bond_code": bond_code,
        "frequencies": periods,
        "analysis_type": "factor_analysis",
        "instrument_type": instrument_type,
        "price_type": price_type,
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
        "pending_factor_saves": [],
        "use_cache": use_cache,
        "local_kline_file": local_kline_file,
    }
