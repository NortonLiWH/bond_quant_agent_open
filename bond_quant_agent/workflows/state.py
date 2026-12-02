# -*- coding: utf-8 -*-
"""
共享 State 结构 — AnalysisState

StateGraph 各节点通过此 TypedDict 传递数据。
messages 字段使用 LangGraph 的 add_messages 注解，支持消息累积。
"""

from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langgraph.graph.message import add_messages


class AnalysisState(TypedDict):
    """工作流共享状态

    Attributes:
        messages:            LangGraph 消息列表（自动累积）
        bond_code:           债券代码，如 "2600002"
        frequencies:         通用频率列表，如 ["30min", "daily"]（不再使用 DM_API 数字代码）
        analysis_type:       分析类型，如 "daily_technical" | "intraday" | "factor_analysis"
        price_type:          价格类型，"yield" | "clean_price"
        data_tags:           各频率的原始K线 tag，如 {"30min": "2600002:30min:bond_kline"}
        cleaned_tags:        各频率的清洗数据 tag
        o_tags:              各频率的 O 层数据 tag（C/F 只从 O 读取；摘要仍用 cleaned_tags）
        factor_tags:         各频率的因子结果 tag
        memory_rankings:     各频率的 factor_memory 历史分析指标文本（compute_factors 查询填充，供 extract_data_summary 使用）
        memory_ic_maps:      各频率的历史IC结构化映射（因子名→最新档案IC，按|IC|降序；compute_factors 经员工通道
                             query_factors_latest 填充。日内摘要据此渲染 信号值 = 历史IC × 因子当前值 信号表）
        template:            报告模板文本
        data_summary:        数据摘要文本（由 extract_data_summary_node 填入）
        domain_knowledge:    领域知识文本（第3层，由 load_knowledge 填入）
        decision_logic:      决策逻辑文本（第2层，由 load_knowledge 填入）
        analysis_history:    跨会话历史分析文本（外部知识库，由 load_knowledge 填入）
        report:              组装的完整上下文（数据+知识+模板），供外层 LLM 生成报告
        error:               错误信息（非 None 时工作流提前终止）
        time_info:           当前时间信息（get_current_time 的返回值）
        current_datetime:    当前时间字符串（YYYY-MM-DD HH:MM:SS），由 resolve_time 填入，供日期范围计算
        date_range_override: 用户指定的日期覆盖 {"start": "...", "end": "..."} 或 None；None 时按工作流默认范围
        period_results:      每个频率的处理结果详情（供报告生成使用）
        use_cache:           LLM 决定的缓存复用策略（False=总是刷新[默认]，True=复用 SS 中同会话已拉取的数据）
        local_kline_file:    数据源开关：本地K线文件路径（CSV/XLSX）。非空时 fetch_kline 从本地文件读取而非调用 dm_api
        instrument_type:     标的类型："bond"（债券，默认）| "futures"（期货合约）。由 prepare_*_state 按代码前缀
                             （is_futures_code）判定；fetch_kline 据此委托 fetch_futures_kline，load_knowledge 据此注入期货领域知识
    """

    messages: Annotated[list, add_messages]
    bond_code: str
    frequencies: list
    analysis_type: str
    price_type: str
    data_tags: Dict[str, str]
    cleaned_tags: Dict[str, str]
    o_tags: Dict[str, str]
    factor_tags: Dict[str, str]
    memory_rankings: Dict[str, str]
    memory_ic_maps: Dict[str, Dict[str, float]]
    template: str
    data_summary: str
    domain_knowledge: str
    decision_logic: str
    analysis_history: str
    report: str
    error: Optional[str]
    time_info: Optional[str]
    current_datetime: Optional[str]
    date_range_override: Optional[Dict[str, str]]
    instrument_type: str
    period_results: List[Dict[str, Any]]
    saved_report_path: Optional[str]           # 报告保存路径（用户显式保存后回填）
    structured_signal: Optional[Dict[str, Any]]  # 结构化信号（TradingSignal / FactorRating）
    use_cache: bool                            # LLM 决定的缓存复用策略（False=总是刷新，True=复用 SS）
    local_kline_file: Optional[str]            # 数据源开关：本地K线文件路径（CSV/XLSX），非空时 fetch_kline 走本地取数
    pending_factor_saves: List[Dict[str, Any]]  # 待保存清单（prepare_factor_save 产出，不落盘；用户确认后由
                                               # save_analysis_snapshot 工具消费：快照落盘+名录登记）
