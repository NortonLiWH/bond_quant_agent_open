# -*- coding: utf-8 -*-
"""
Graph 编排单元（固定工作流）入口工具（run_*）封装

将 Graph 编排单元（7 个固定工作流）封装为 LLM 可调用的 LangChain 工具，
使 Agent 能够自主判断需要执行哪些分析、调用几次流程单元。

v3.0.0：支持 LLM 作为调度中枢，自主决定工作流调用策略。
"""

from typing import Optional

from langchain_core.tools import tool
from pydantic import Field


_WORKFLOW_ABORT_GUARD = (
    "\n⛔ 工作流已终止：允许重试本工作流；禁止改用 factor_pool / factor_lifecycle / "
    "其他 Tool 工作单元对同一任务补算或绕过。请如实向用户报告失败原因与修复建议，等待用户指令。"
)


def _workflow_failure(error: str) -> str:
    """工作流失败统一返回：错误原因 + 禁止绕过工作流的硬约束。"""
    return f"执行失败：{error}{_WORKFLOW_ABORT_GUARD}"


# 全局引用，由 init_workflow_tools() 初始化时注入
_workflow_context = {
    "fa_graph": None,
    "ta_graph": None,
    "fta_graph": None,  # 期货技术分析 StateGraph
    "ia_graph": None,   # 日内走势分析 StateGraph（现券）
    "fia_graph": None,  # 期货日内走势分析 StateGraph（独立图）
    "combo_graph": None,  # 组合因子 StateGraph（建组合名单）
    "ml_graph": None,        # ML 全链 StateGraph（训练+调优）
    "config": None,
    "session_store": None,
    "round_workflow_called": False,  # 本轮对话是否已调用过分析类工作流（use_cache 一次性判定门）
}


def _resolve_round_use_cache(use_cache: bool) -> bool:
    """use_cache 轮内一次性判定门（规范 v2 硬保护，配合系统提示词第 12 条）

    规范⑤：本轮对话首次调用分析类工作流按 LLM 传值执行；
    本轮内后续调用强制 use_cache=True（闩锁，禁止二次刷新）。

    防护场景：审阅意见触发 Agent 在同轮内 use_cache=False 重跑工作流——
    DM_API 数据实时变化，重拉会导致前后数据口径漂移并形成
    "刷新→重审→再刷新"循环。
    """
    if _workflow_context.get("round_workflow_called", False):
        if not use_cache:
            print(
                "[WARN] 检测到本轮对话内二次刷新（use_cache=False），"
                "已自动降级为 use_cache=True（一次性判断原则硬保护）"
            )
        return True
    _workflow_context["round_workflow_called"] = True
    return use_cache


def reset_workflow_round_state():
    """每轮对话开始时重置工作流轮内状态（由 chat_stream 调用）"""
    _workflow_context["round_workflow_called"] = False


def _intraday_slot_precheck(slot_name: str) -> str:
    """日内工作流因子槽预检查（现券/期货共用，口径完全一致）

    未绑定 → 返回错误指引文本（工具入口直接报错，不拉数、不兜底）；
    已绑定 → 返回空字符串。
    """
    from bond_quant_agent.tools.factor import factor_combo_store as _cs

    bound = None
    try:
        bound = _cs.get_slot_binding(slot_name)
    except ValueError:
        pass
    if bound:
        return ""
    return (
        f"执行失败：日内分析要求 30min 周期绑定因子组合（槽 {slot_name}）。\n"
        "处理步骤：\n"
        "1) 调用 factor_lifecycle(action='list_combos') 查看可选组合；\n"
        "2) 向用户展示可选组合，确认绑定哪个组合；\n"
        f"3) 调用 factor_lifecycle(action='switch_combo', slot='{slot_name}', combo_id=<组合ID>) 完成绑定；\n"
        "4) 重新调用本工具。\n"
        "禁止在未绑定时兜底运行。"
    )


def init_workflow_tools(fa_graph, ta_graph, fta_graph, ia_graph, config, session_store, ml_graph=None, combo_graph=None, fia_graph=None):
    """工作流工具工厂函数（由 agent.py 初始化时调用）

    设置工作流上下文并返回工作流工具列表，
    使调用方可以将工作流工具注册到统一 registry 并加入 LLM 工具列表。

    Args:
        fa_graph: 因子分析 StateGraph
        ta_graph: 技术分析 StateGraph（债券日度专用）
        fta_graph: 期货技术分析 StateGraph（期货专用）
        ia_graph: 日内走势分析 StateGraph（现券专用）
        fia_graph: 期货日内走势分析 StateGraph（期货专用，独立图）
        config: LangGraph 运行配置
        session_store: SessionStore 实例
        training_graph: 模型训练 StateGraph（可选）
        tuning_graph: 超参数调优 StateGraph（可选）
        combo_graph: 组合因子 StateGraph（可选，建组合名单）

    Returns:
        工作流工具列表
    """
    _workflow_context["fa_graph"] = fa_graph
    _workflow_context["ta_graph"] = ta_graph
    _workflow_context["fta_graph"] = fta_graph
    _workflow_context["ia_graph"] = ia_graph
    _workflow_context["fia_graph"] = fia_graph
    _workflow_context["combo_graph"] = combo_graph
    _workflow_context["ml_graph"] = ml_graph
    _workflow_context["config"] = config
    _workflow_context["session_store"] = session_store
    return [
        run_factor_analysis, run_technical_analysis, run_futures_technical_analysis,
        run_intraday_analysis, run_futures_intraday_analysis, run_ml, run_factor_combo,
    ]


# 通用频率 → 中文描述（供工具描述/日志使用；DM_API 数字代码已不在工作层使用）
FREQ_DESCRIPTION = {
    "1min": "1分钟",
    "5min": "5分钟",
    "15min": "15分钟",
    "30min": "30分钟",
    "60min": "60分钟",
    "daily": "日线",
    "weekly": "周线",
    "monthly": "月线",
}


@tool
def run_factor_analysis(
    bond_code: str = Field(description="证券代码：债券代码（纯数字，如 2600002）或期货代码（如 T2609、TL2609）"),
    frequency: Optional[str] = Field(
        description="单一数据频率（通用频率词汇）：5min/15min/30min/60min/daily/weekly/monthly，可选。不传时使用 frequencies；两者都不传默认跑 30min 单周期。",
        default=None,
    ),
    frequencies: Optional[str] = Field(
        description="数据频率列表（逗号分隔，通用频率词汇），如 '30min,60min,daily'。可选，优先于 frequency。不传默认单周期（30min）。",
        default=None,
    ),
    price_type: str = Field(
        description=(
            "价格类型：yield=收益率（默认）, clean_price=净价。"
            "期货合约代码（如 TL2612）无需关心此参数——系统按代码前缀自动识别期货并强制使用价格口径（net_price）。"
        ),
        default="yield",
    ),
    start_date: Optional[str] = Field(
        description="起始日期（YYYY-MM-DD），可选。用户指定时优先使用，覆盖工作流默认范围",
        default=None,
    ),
    end_date: Optional[str] = Field(
        description="结束日期（YYYY-MM-DD），可选。用户指定时优先使用，覆盖工作流默认范围",
        default=None,
    ),
    use_cache: bool = Field(
        description=(
            "是否复用 SessionStore 中的缓存数据（LLM 全程统一的刷新开关）。"
            "默认 False：从 API 拉取最新数据，并强制重新清洗与因子计算（安全优先）。"
            "设为 True：复用同会话内已拉取并处理过的 K线数据，跳过 API、清洗与因子计算。"
            "首次判定七则（仅每轮首次调用时参考；同轮内再次调用任何工作流工具一律传 True 复用）："
            "①问「现在/最新/实时/今日」→False；②问「回顾/上周/历史/对比」→可True；"
            "③用户存疑要求复核→可True；④刚分析完同券同频率的追加问题→可True；"
            "⑤跨日再分析同券→False（隔夜必过期）；⑥改了 start_date/end_date→False；⑦不确定→False。"
        ),
        default=False,
    ),
    switch_combo: Optional[str] = Field(
        description=(
            "可选：将 factor_analysis 组合槽切换到指定的实际组合（combo_id）后再执行分析。"
            "传入后先改写 slot.factor_analysis 的绑定，本次分析即按新组合消费（单一组合消费）。"
            "不传则使用当前槽绑定（无绑定则回退全部注册因子）。"
        ),
        default=None,
    ),
    local_kline_file: Optional[str] = Field(
        description=(
            "数据源开关（可选）：本地K线文件路径（CSV/XLSX，放 Database/raw/ 下可只给文件名）。"
            "传入后 fetch_kline 改为从该本地文件读取债券K线（替代调用 DM API），其余步骤（清洗/因子计算/报告）不变。"
            "字段需与收益率口径一致（open_yield/high_yield/low_yield/close_yield/volume + 时间列），"
            "时间列名为 transact_time/datetime/date/time 之一。"
            "不传则默认走 DM API。通常与 data_source='local' 搭配。"
        ),
        default=None,
    ),
    data_source: str = Field(
        description="数据来源：'api'=从 DM API 拉取K线（默认）；'local'=使用本地K线文件（需配合 local_kline_file 传入路径）。",
        default="api",
    ),
) -> str:
    """执行量化因子分析工作流（支持多周期，默认只跑 30min 单周期）。

    支持标的：债券（纯数字代码如 2600002）和国债期货（如 T2609、TL2612）。
    期货标的按代码前缀自动识别（字母品种+4位数字，is_futures_code）：自动改用期货K线数据源
    （futures_kline）、价格口径强制为 net_price（期货无收益率概念）、注入期货领域知识；
    因子计算/IC评估/组合槽消费与债券完全一致（2026-09-04 起真正落地，此前仅文档声称、实现未支持）。
    内部依次执行：获取K线数据 → 数据清洗 → 因子计算 → IC评估 → 组装数据摘要+模板 → 产出待保存清单（不自动落盘）。
    分层存档（2026-09-08）：分析结果默认不落盘，报告输出后经用户确认再调 save_analysis_snapshot 保存快照+名录、
    save_factor_performance 存入因子层。

    因子组合槽：本工作流消费系统内唯一标识的 `factor_analysis组合` 槽（slot.factor_analysis）
    当前绑定的组合，只消费该唯一组合，不做多组合合并。可用 `switch_combo` 动态换绑到不同实际组合。

    默认单周期：当 frequency 与 frequencies 都不传时，只跑 30min 一个周期（默认30天数据范围），
    数据库·因子记忆按周期保存一份；如需其他周期可传 frequency（单一）或 frequencies（逗号分隔多周期）。

    数据范围：用户指定 start_date/end_date 时优先使用；否则按因子分析工作流默认范围
    （5min=当日开盘到最新, 30min=30天, 60min=30天, daily=90天）。

    参数：
    - bond_code:  证券代码（债券纯数字或期货代码）
    - frequency:  单一频率（可选，优先于默认单周期30min）
    - frequencies: 频率列表（逗号分隔，可选，优先于 frequency）
    - price_type: 价格类型（yield=收益率默认, clean_price=净价）
    - start_date: 起始日期（可选，用户优先）
    - end_date:   结束日期（可选，用户优先）
    - use_cache:  缓存复用策略（False=总是刷新默认，True=复用 SS）
    - switch_combo: 可选；先切换 factor_analysis 组合槽到指定组合再分析

    返回：数据摘要 + 报告模板（非完整报告文本），需基于此生成完整的因子分析报告。

    典型触发：用户明确要求重新评估因子（「因子分析」「因子评估」「跑一遍因子分析」「重新计算」）。
    查询类问题（排名/结论回顾）勿调用本工具，改走 factor_memory(query) 或 query_analysis_data。
    """
    # 可选：切换 factor_analysis 组合槽到指定实际组合（switch_combo）
    if switch_combo:
        from bond_quant_agent.tools.factor import factor_combo_store as _cs
        try:
            _cs.switch_combo("factor_analysis", switch_combo)
        except ValueError as e:
            return f"执行失败：switch_combo 切换失败 - {e}"
    from bond_quant_agent.workflows.factor_analysis import prepare_factor_analysis_state

    fa_graph = _workflow_context.get("fa_graph")
    config = _workflow_context.get("config")

    if fa_graph is None:
        return "执行失败：因子分析工作流未初始化"

    # 确定周期：frequencies > frequency > 默认单周期（30min）
    if frequencies:
        periods = [f.strip() for f in frequencies.split(",") if f.strip()]
    elif frequency:
        periods = [frequency]
    else:
        periods = ["30min"]

    # 准备状态
    state = prepare_factor_analysis_state(
        bond_code=bond_code,
        frequencies=periods,
        price_type=price_type,
        start_date=start_date,
        end_date=end_date,
        use_cache=_resolve_round_use_cache(use_cache),
        local_kline_file=local_kline_file if data_source == "local" else None,
    )

    try:
        result = fa_graph.invoke(state, config=config)
    except Exception as e:
        return _workflow_failure(f"工作流执行异常 - {e}")

    # 检查错误
    error = result.get("error")
    if error:
        return _workflow_failure(error)

    # 提取数据摘要+模板（Graph 内部不调用 LLM，仅组装数据）
    report = result.get("report", "")
    if not report:
        return "执行完成，但未生成报告内容"

    # 回写「分析参数」暂存：Web 侧边栏「🧮 因子分析 → 🧪 分析参数」显示最近一次分析用参（2026-10-10）
    # period_results 是「每周期一条」的列表（combo_id 由 compute_factors 条目产出），
    # 需按 frequency 在列表内匹配取值（修复 2026-10-14：原按字典取键，对列表调 .get 报错）
    _combo_used = ""
    _period_results = result.get("period_results") or []
    for _item in _period_results:
        if _item.get("frequency") in periods and _item.get("combo_id"):
            _combo_used = _item["combo_id"]
            break
    _record_fa_params(
        data_source=data_source, local_kline_file=local_kline_file,
        start_date=start_date, end_date=end_date, combo_used=_combo_used,
    )

    period_labels = [FREQ_DESCRIPTION.get(p, p) for p in periods]
    period_name = " + ".join(period_labels)
    header = f"\n{'=' * 60}\n📊 {bond_code} {period_name}K线因子分析\n{'=' * 60}\n\n"

    # 分层存档（2026-09-08）：末节点只产出待保存清单（不落盘），随返回头透传；
    # 用户确认后 LLM 调 save_analysis_snapshot 保存快照+名录，再按需调 save_factor_performance 存因子层
    pending_saves = result.get("pending_factor_saves") or []

    # 待保存白名单登记（2026-09-23）：生产方专属——save_analysis_snapshot 只接受此处登记的 tag，
    # 从代码层拦截消费方工作流（技术分析/日内/期货技术）误写快照
    from bond_quant_agent.tools.factor.factor_memory_native import register_pending_saves
    register_pending_saves(pending_saves)

    from bond_quant_agent.tools.infra.review_tools import set_context_assembled_time
    set_context_assembled_time()

    # 生命周期状态：③ 输入因子分析 -> step="analyzed"（跨会话续做；失败不影响结果）
    try:
        from bond_quant_agent.tools.factor import factor_lifecycle_store as _lcs
        _lcs.record(action="analyze", bond_code=bond_code, periods=", ".join(periods))
    except Exception:
        pass

    # 待保存清单渲染（每周期一行，供 LLM 原样复制参数）
    if pending_saves:
        pending_lines = "\n".join(
            f"   - 周期={it['frequency']} | factor_tag={it['factor_tag']} | combo_id={it.get('combo_id') or '无(全部注册因子)'} | price_type={it.get('price_type', 'yield')}"
            for it in pending_saves
        )
        pending_block = f"📋 待保存分析（尚未落盘，经用户确认后保存，共 {len(pending_saves)} 项）：\n{pending_lines}\n"
    else:
        pending_block = "📋 待保存分析：无（本次无可保存数据）\n"

    return (
        f"✅ 因子分析工作流执行完成。\n"
        f"以下是 StateGraph 组装的完整上下文（数据摘要+领域知识+决策逻辑+模板），请基于此生成报告。\n\n"
        f"{header}{report}\n\n"
        f"═══════════════════════════════════════════════════════════════\n"
        f"⚠️ 前置检查（先于第5步）：进入生成报告前，先确认 StateGraph 已执行成功且上下文完整（无「执行失败」/缺周期/数据表为空）；数据获取与校验类问题一律在此前置阶段重试本工具解决，不得带入后续流程。\n"
        f"💬 进度反馈：开始生成报告前，先向用户输出一行「[报告生成中] 正在基于上下文生成分析报告，预计 30-60 秒...」。\n"
        f"📌 报告生成流程（第5-7步，按顺序执行）：\n"
        f"5️⃣ 根据「StateGraph完整上下文」+ 即时记忆（系统提示词）+ 长期记忆（规则/偏好），生成分析报告全文\n"
        f"{pending_block}"
        f"6️⃣ 输出正式报告，然后主动询问用户「是否保存本次分析（比赛记录+报告归档）？」：\n"
        f"   - 用户同意 → 对「📋 待保存分析」清单逐周期调用 `save_analysis_snapshot(bond_code, frequency, factor_tag, combo_id, price_type)` 保存比赛记录（返回 analysis_id）；随后对每个 analysis_id 调用 `manage_analysis_data(action='save_report', analysis_id=..., report=报告全文, data_summary=数据摘要)` 归档报告\n"
        f"   - 用户拒绝或未表态 → 两者都不执行，如实告知「本次分析未存档」，禁止擅自写入\n"
        f"7️⃣ 快照保存成功后，询问用户「是否把球员表现存入因子层？」：\n"
        f"   - 用户同意 → 对每个 analysis_id 调用 `save_factor_performance(analysis_id)` 写入因子层\n"
        f"   - 用户拒绝或快照未保存 → 跳过（因子层保存依赖快照已保存）\n"
        f"ℹ️ 审阅由系统统一执行，不要调用 review_report。\n"
        f"ℹ️ 领域知识和决策逻辑已由 StateGraph 的 load_knowledge 节点自动注入，无需手动调用工具获取。\n"
        f"ℹ️ 默认只跑 30min 单周期（30天数据范围）；如需其他周期，可再次调用本工具并传入 frequency/frequencies。\n"
        f"❌ 禁止再次调用分析类工具（run_factor_analysis、run_technical_analysis 等）。\n"
        f"❌ 禁止在报告前后添加「以下是报告」「核心结论」等概括性内容。\n"
        f"✅ 报告必须包含模板中的所有章节，基于数据摘要中的实际数值进行分析。\n\n"
    )


@tool
def run_factor_combo(
    library: Optional[str] = Field(
        description=(
            "因子库名（可选）：如 alpha158、native。传入后把该库的全部因子并入组合"
            "（slot 模式·按库建组）。"
        ),
        default=None,
    ),
    factor_names: Optional[str] = Field(
        description=(
            "显式因子名清单（可选，逗号分隔）：如 'alpha158_KMID,alpha158_RANK30'。"
            "可与 library 并用（合并后去重）。"
        ),
        default=None,
    ),
    name: Optional[str] = Field(
        description="组合名称（可选）。缺省自动生成（如 'alpha158_全量组合'）。",
        default=None,
    ),
    description: Optional[str] = Field(description="组合说明（可选）。", default=None),
    confirm_save: bool = Field(
        description=(
            "是否确认保存（落库）。默认 False=仅生成组合预览，不落库。"
            "硬性约束：因子组合的保存必须先征得用户同意——首次调用保持 False，向用户展示预览并询问是否保存；"
            "用户明确同意后携带 confirm_save=True 重新调用完成落库。禁止未经用户同意自动保存。"
        ),
        default=False,
    ),
) -> str:
    """执行组合因子工作流：按因子库或显式因子名清单生成一个因子组合（只建名单）。

    本工作流不拉取 K线、不算因子值、不评 IC、不绑定工作流槽。
    硬性约束（两步保存流）：confirm_save=False（默认）时只做**预览**（解析名单、不落库），
    返回文本会提示先向用户询问是否保存；用户明确同意后携带 confirm_save=True 重新调用，
    才落库到 data/factors/factor_combinations.json 并产出 combo_id。

    参数：
    - library:       因子库名，如 alpha158（该库全部因子）
    - factor_names:  显式因子名清单（逗号分隔）
    - name:          组合名称（可选）
    - description:   组合说明（可选）
    - confirm_save:  用户确认保存（默认 False=仅预览不落库）

    返回：组合预览（未保存）或组合创建结果（含 combo_id 与因子数量）。

    落库后绑定：用 factor_lifecycle(action='switch_combo', slot=<工作流槽>, combo_id=<新组合>) 绑定到工作流槽消费；
    技术分析按频率分绑（slot='technical_analysis:daily' 与 'technical_analysis:30min' 两槽各自绑定）。
    alpha158 是因子库命名空间——传 library='alpha158' 即展开该库全部因子，禁止当作单个因子名填入 factor_names。
    """
    combo_graph = _workflow_context.get("combo_graph")
    config = _workflow_context.get("config")

    if combo_graph is None:
        return "执行失败：组合因子工作流未初始化"

    if not library and not factor_names:
        return "执行失败：请至少提供 library（因子库名）或 factor_names（因子名清单）"

    from bond_quant_agent.workflows.factor_combo import prepare_factor_combo_state

    state = prepare_factor_combo_state(
        library=library,
        factor_names=factor_names,
        name=name,
        description=description,
        confirm_save=confirm_save,
    )

    try:
        result = combo_graph.invoke(state, config=config)
    except Exception as e:
        return _workflow_failure(f"工作流执行异常 - {e}")

    error = result.get("error")
    if error:
        return _workflow_failure(error)

    report = result.get("report", "")
    if not report:
        return "组合因子工作流执行完成，未生成结果文本。"

    from bond_quant_agent.tools.infra.review_tools import set_context_assembled_time
    set_context_assembled_time()

    return report


@tool
def run_technical_analysis(
    bond_code: str = Field(description="债券代码（纯数字），如 2600002、260205"),
    frequencies: Optional[str] = Field(
        description="数据频率列表（逗号分隔，通用频率词汇），如 '30min,daily'。留空使用默认周期。",
        default=None,
    ),
    price_type: str = Field(
        description="价格类型：yield=收益率（默认）, clean_price=净价",
        default="yield",
    ),
    start_date: Optional[str] = Field(
        description="起始日期（YYYY-MM-DD），可选。用户指定时优先使用，覆盖工作流默认范围",
        default=None,
    ),
    end_date: Optional[str] = Field(
        description="结束日期（YYYY-MM-DD），可选。用户指定时优先使用，覆盖工作流默认范围",
        default=None,
    ),
    use_cache: bool = Field(
        description=(
            "是否复用 SessionStore 中的缓存数据（LLM 全程统一的刷新开关）。"
            "默认 False：从 API 拉取最新数据，并强制重新清洗与因子计算（安全优先）。"
            "设为 True：复用同会话内已拉取并处理过的 K线数据，跳过 API、清洗与因子计算。"
            "首次判定七则（仅每轮首次调用时参考；同轮内再次调用任何工作流工具一律传 True 复用）："
            "①问「现在/最新/实时/今日」→False；②问「回顾/上周/历史/对比」→可True；"
            "③用户存疑要求复核→可True；④刚分析完同券同频率的追加问题→可True；"
            "⑤跨日再分析同券→False（隔夜必过期）；⑥改了 start_date/end_date→False；⑦不确定→False。"
        ),
        default=False,
    ),
    local_kline_file: Optional[str] = Field(
        description=(
            "数据源开关（可选）：本地K线文件路径（CSV/XLSX，放 Database/raw/ 下可只给文件名）。"
            "传入后 fetch_kline 改为从该本地文件读取债券K线（替代调用 DM API），其余步骤不变。"
            "一次只能分析一个频率（文件频率须与 frequencies 一致，如 frequencies='30min'）；"
            "多频率请分别用对应本地文件运行。不传则默认走 DM API，通常与 data_source='local' 搭配。"
        ),
        default=None,
    ),
    data_source: str = Field(
        description="数据来源：'api'=从 DM API 拉取K线（默认）；'local'=使用本地K线文件（需配合 local_kline_file 传入路径）。",
        default="api",
    ),
) -> str:
    """执行日度多周期技术分析数据组装工作流（一次性完成所有步骤，债券日度专用）。

    支持标的：债券（纯数字代码如 2600002）和国债期货（如 T2609、TL2609）。
    内部自动完成：获取K线数据 → 数据清洗 → 因子计算 → 加载报告模板 → 组装数据摘要+模板 → 查询数据库·因子记忆历史结论。

    前置条件（强制）：每个周期的组合槽（technical_analysis:daily / technical_analysis:30min）
    必须各自绑定因子组合；未绑定时本工具在拉取数据前直接返回失败，并指引向用户确认绑定，不做兜底。

    数据范围：用户指定 start_date/end_date 时优先使用；否则按工作流默认范围
    （日度技术分析：30min=30天, daily=90天）。

    本工具仅用于日度多周期技术分析。当日内走势分析（5min+30min 分时、当日开盘到最新、
    含 Gvn/Tkn 订单流和"较昨日收盘"对比）请改用 run_intraday_analysis。

    参数：
    - bond_code:   证券代码（债券纯数字如 2600002，或期货代码如 T2609）
    - frequencies: 数据频率列表（逗号分隔，如 '30min,daily'），留空使用默认周期
    - price_type:  价格类型（yield=收益率默认, clean_price=净价）
    - start_date:  起始日期（可选，用户优先）
    - end_date:    结束日期（可选，用户优先）
    - use_cache:   缓存复用策略（False=总是刷新默认，True=复用 SS）
    - local_kline_file: 本地K线文件路径（可选，配合 data_source='local'；一次一个频率）
    - data_source: 'api'=DM API（默认）, 'local'=本地文件

    返回：数据摘要 + 报告模板（非完整报告文本），需基于此生成完整的技术分析报告。

    典型触发：用户明确点名「生成技术分析报告」「对XX做日度技术分析」等大体量分析时。
    未点名工作流的模糊表述（「更新投资观点」「怎么看XX今天的走势」）优先 run_intraday_analysis，禁止默认上大体量。
    """
    from bond_quant_agent.workflows.technical_analysis import prepare_technical_analysis_state

    ta_graph = _workflow_context.get("ta_graph")
    config = _workflow_context.get("config")

    if ta_graph is None:
        return "执行失败：技术分析工作流未初始化"

    # 解析频率列表
    freq_list = None
    if frequencies:
        freq_list = [f.strip() for f in frequencies.split(",") if f.strip()]
    periods = freq_list or ["daily", "30min"]

    # 本地数据源开关：一个本地文件只能对应一个频率，避免把 30min 数据标成日线
    local_file = (local_kline_file or "").strip() if data_source == "local" else ""
    if data_source == "local" and not local_file:
        return "执行失败：data_source='local' 需同时提供 local_kline_file（本地K线文件路径）。"
    if local_file and len(periods) != 1:
        return (
            "执行失败：本地文件模式一次只能分析一个频率（一个文件对应一个频率）。"
            f"当前频率={periods}；请传 frequencies='30min'（与文件频率一致），"
            "或为每个频率分别传入对应的本地文件后单独运行。"
        )

    # 强制按频率绑定组合（2026-09-01 起）：每个周期的槽必须显式绑定组合，缺失即提示用户，
    # 不做兜底（在任何数据拉取之前拦截，避免浪费）
    from bond_quant_agent.tools.factor import factor_combo_store as _cs
    missing = []
    for _freq in periods:
        slot_name = f"technical_analysis:{_freq}"
        try:
            bound = _cs.get_slot_binding(slot_name)
        except ValueError:
            missing.append(f"{slot_name}（该频率未配置组合槽，技术分析仅支持 daily/30min）")
            continue
        if not bound:
            missing.append(slot_name)
    if missing:
        return (
            f"执行失败：技术分析工作流要求每个周期显式绑定因子组合，以下槽位尚未绑定：{'、'.join(missing)}。\n"
            "处理步骤：\n"
            "1) 调用 factor_lifecycle(action='list_combos') 查看可选组合；\n"
            "2) 向用户展示可选组合，确认每个频率（daily/30min）分别绑定哪个组合；\n"
            "3) 调用 factor_lifecycle(action='switch_combo', slot=<槽名>, combo_id=<组合ID>) 完成绑定；\n"
            "4) 重新调用本工具。\n"
            "禁止在未绑定时兜底运行。"
        )

    # 准备状态（日度技术分析专用，无 analysis_type 参数）
    state = prepare_technical_analysis_state(
        bond_code=bond_code,
        frequencies=freq_list,
        price_type=price_type,
        start_date=start_date,
        end_date=end_date,
        use_cache=_resolve_round_use_cache(use_cache),
        local_kline_file=local_file or None,
    )

    try:
        result = ta_graph.invoke(state, config=config)
    except Exception as e:
        return _workflow_failure(f"工作流执行异常 - {e}")

    # 检查错误
    error = result.get("error")
    if error:
        return _workflow_failure(error)

    # 提取 StateGraph 组装的完整上下文（数据+知识+模板）
    report = result.get("report", "")
    if not report:
        return "执行完成，但未生成报告内容"

    from bond_quant_agent.tools.infra.review_tools import set_context_assembled_time
    set_context_assembled_time()

    return (
        f"✅ 技术分析工作流执行完成。\n"
        f"以下是 StateGraph 组装的完整上下文（数据摘要+领域知识+决策逻辑+模板），请基于此生成报告。\n\n"
        f"{report}\n\n"
        f"═══════════════════════════════════════════════════════════════\n"
        f"⚠️ 前置检查（先于第5步）：进入生成报告前，先确认 StateGraph 已执行成功且上下文完整（无「执行失败」/缺周期/数据表为空）；数据获取与校验类问题一律在此前置阶段重试本工具解决，不得带入后续流程。\n"
        f"💬 进度反馈：开始生成报告前，先向用户输出一行「[报告生成中] 正在基于上下文生成分析报告，预计 30-60 秒...」。\n"
        f"📌 报告生成流程（第5-6步，按顺序执行）：\n"
        f"5️⃣ 根据「StateGraph完整上下文」+ 即时记忆（系统提示词）+ 长期记忆（规则/偏好），生成分析报告全文\n"
        f"6️⃣ 输出正式报告，然后询问用户是否保存报告文字到文件；审阅由系统统一执行，不要调用 review_report。\n"
        f"❌ 本工具为消费方（S2），只读数据库·因子记忆：**禁止调用 `save_analysis_snapshot` / `save_factor_performance`**，也禁止询问「是否保存本次分析（比赛记录+报告归档）」；如需保存因子结论，请改用 run_factor_analysis。\n"
        f"ℹ️ 领域知识和决策逻辑已由 StateGraph 的 load_knowledge 节点自动注入，无需手动调用工具获取。\n"
        f"❌ 禁止再次调用分析类工具（run_technical_analysis、run_factor_analysis 等）。\n"
        f"ℹ️ 本工具一次调用即可获取全部数据，内部已包含因子计算，无需再调用 run_factor_analysis。\n"
        f"ℹ️ 如需日内分时走势分析（5min+30min、当日开盘到最新、Gvn/Tkn 订单流），请改用 run_intraday_analysis。\n"
        f"ℹ️ 国债期货日内走势分析请使用 run_futures_intraday_analysis（价格口径、方向映射与现券相反）。\n"
        f"✅ 报告必须包含模板中的所有章节，基于数据摘要中的实际数值进行分析。\n\n"
    )


@tool
def run_futures_technical_analysis(
    futures_code: str = Field(description="期货代码，如 T2609、TF2609、TS2609、TL2609"),
    analysis_type: str = Field(
        description="分析类型：daily=日度技术分析（默认）。intraday 已独立为 run_futures_intraday_analysis，本参数仅保留兼容并会自动改道。",
        default="daily",
    ),
    frequencies: Optional[str] = Field(
        description="数据频率列表（逗号分隔，通用频率词汇），如 '30min,60min,daily'。留空使用默认周期。",
        default=None,
    ),
    start_date: Optional[str] = Field(
        description="起始日期（YYYY-MM-DD），可选。用户指定时优先使用，覆盖工作流默认范围",
        default=None,
    ),
    end_date: Optional[str] = Field(
        description="结束日期（YYYY-MM-DD），可选。用户指定时优先使用，覆盖工作流默认范围",
        default=None,
    ),
    use_cache: bool = Field(
        description=(
            "是否复用 SessionStore 中的缓存数据（LLM 全程统一的刷新开关）。"
            "默认 False：从 API 拉取最新数据，并强制重新清洗与因子计算（安全优先）。"
            "设为 True：复用同会话内已拉取并处理过的 K线数据，跳过 API、清洗与因子计算。"
            "首次判定七则（仅每轮首次调用时参考；同轮内再次调用任何工作流工具一律传 True 复用）："
            "①问「现在/最新/实时/今日」→False；②问「回顾/上周/历史/对比」→可True；"
            "③用户存疑要求复核→可True；④刚分析完同券同频率的追加问题→可True；"
            "⑤跨日再分析同券→False（隔夜必过期）；⑥改了 start_date/end_date→False；⑦不确定→False。"
        ),
        default=False,
    ),
) -> str:
    """执行国债期货技术分析数据组装工作流（一次性完成所有步骤，期货日度专用）。

    适用标的：T（十年期）、TF（五年期）、TS（二年期）、TL（三十年期）国债期货合约。
    债券请使用 run_technical_analysis 工具；期货日内走势分析请使用 run_futures_intraday_analysis。
    内部自动完成：获取期货K线数据 → 数据清洗 → 因子计算 → 加载期货专用报告模板 → 组装数据摘要+模板。

    前置条件（强制，2026-09-20 起）：每个周期的组合槽（futures_technical_analysis:daily /
    futures_technical_analysis:30min）必须各自绑定因子组合；未绑定时本工具在拉取数据前
    直接返回失败，并指引向用户确认绑定，不做兜底。

    数据范围：用户指定 start_date/end_date 时优先使用；否则按工作流默认范围
    （日度技术分析：30min=30天, daily=90天）。

    参数：
    - futures_code:  期货代码（如 T2609、TF2609、TS2609、TL2609）
    - analysis_type: 分析类型（daily=日度技术分析默认；intraday 会自动改道到 run_futures_intraday_analysis）
    - frequencies:   数据频率列表（逗号分隔，如 '30min,daily'），留空使用默认周期
    - start_date:    起始日期（可选，用户优先）
    - end_date:      结束日期（可选，用户优先）

    返回：数据摘要 + 报告模板（非完整报告文本），需基于此生成完整的期货技术分析报告。

    典型触发：用户明确要求国债期货多周期技术分析（T/TF/TS/TL，日K/30min）时；期货分析禁止改调 run_technical_analysis。
    """
    # 日内已独立为 run_futures_intraday_analysis（共享日内 StateGraph）：此处只做改道，避免两个入口
    if (analysis_type or "").strip().lower() == "intraday":
        return (
            "执行失败：期货日内走势分析已独立为 `run_futures_intraday_analysis`。\n"
            f"处理步骤：改用 run_futures_intraday_analysis(futures_code='{futures_code}', use_cache=...)，"
            "该入口会自动使用期货价格口径、期货日内模板与期货 30min 因子组合槽。\n"
            "禁止在本工具内继续执行日内模式。"
        )
    from bond_quant_agent.workflows.futures_technical_analysis import (
        prepare_futures_technical_analysis_state,
    )

    fta_graph = _workflow_context.get("fta_graph")
    config = _workflow_context.get("config")

    if fta_graph is None:
        return "执行失败：期货技术分析工作流未初始化"

    # 解析频率列表
    freq_list = None
    if frequencies:
        freq_list = [f.strip() for f in frequencies.split(",") if f.strip()]

    # 强制按频率绑定组合（2026-09-20 起，与技术分析同款）：每个参与因子计算的周期槽
    # （futures_technical_analysis:daily / :30min）必须显式绑定组合，缺失即提示用户，
    # 不做兜底（在任何数据拉取之前拦截，避免浪费）
    from bond_quant_agent.tools.factor import factor_combo_store as _cs
    periods = freq_list or ["daily", "30min"]
    missing = []
    for _freq in periods:
        slot_name = f"futures_technical_analysis:{_freq}"
        try:
            bound = _cs.get_slot_binding(slot_name)
        except ValueError:
            missing.append(f"{slot_name}（该频率未配置组合槽，期货技术分析仅支持 daily/30min）")
            continue
        if not bound:
            missing.append(slot_name)
    if missing:
        return (
            f"执行失败：期货技术分析工作流要求每个周期显式绑定因子组合，以下槽位尚未绑定：{'、'.join(missing)}。\n"
            "处理步骤：\n"
            "1) 调用 factor_lifecycle(action='list_combos') 查看可选组合；\n"
            "2) 向用户展示可选组合，确认每个频率（daily/30min）分别绑定哪个组合；\n"
            "3) 调用 factor_lifecycle(action='switch_combo', slot=<槽名>, combo_id=<组合ID>) 完成绑定；\n"
            "4) 重新调用本工具。\n"
            "禁止在未绑定时兜底运行。"
        )

    # 准备状态
    state = prepare_futures_technical_analysis_state(
        futures_code=futures_code,
        analysis_type=analysis_type,
        frequencies=freq_list,
        start_date=start_date,
        end_date=end_date,
        use_cache=_resolve_round_use_cache(use_cache),
    )

    try:
        result = fta_graph.invoke(state, config=config)
    except Exception as e:
        return _workflow_failure(f"工作流执行异常 - {e}")

    # 检查错误
    error = result.get("error")
    if error:
        return _workflow_failure(error)

    # 提取 StateGraph 组装的完整上下文（数据+知识+模板）
    report = result.get("report", "")
    if not report:
        return "执行完成，但未生成报告内容"

    from bond_quant_agent.tools.infra.review_tools import set_context_assembled_time
    set_context_assembled_time()

    return (
        f"✅ 期货技术分析工作流执行完成。\n"
        f"以下是 StateGraph 组装的完整上下文（数据摘要+领域知识+决策逻辑+模板），请基于此生成报告。\n\n"
        f"{report}\n\n"
        f"═══════════════════════════════════════════════════════════════\n"
        f"⚠️ 前置检查（先于第5步）：进入生成报告前，先确认 StateGraph 已执行成功且上下文完整（无「执行失败」/缺周期/数据表为空）；数据获取与校验类问题一律在此前置阶段重试本工具解决，不得带入后续流程。\n"
        f"💬 进度反馈：开始生成报告前，先向用户输出一行「[报告生成中] 正在基于上下文生成分析报告，预计 30-60 秒...」。\n"
        f"📌 报告生成流程（第5-6步，按顺序执行）：\n"
        f"5️⃣ 根据「StateGraph完整上下文」+ 即时记忆（系统提示词）+ 长期记忆（规则/偏好），生成分析报告全文\n"
        f"6️⃣ 输出正式报告，然后询问用户是否保存报告文字到文件；审阅由系统统一执行，不要调用 review_report。\n"
        f"❌ 本工具为消费方（S7），只读数据库·因子记忆：**禁止调用 `save_analysis_snapshot` / `save_factor_performance`**，也禁止询问「是否保存本次分析（比赛记录+报告归档）」；如需保存因子结论，请改用 run_factor_analysis。\n"
        f"ℹ️ 领域知识和决策逻辑已由 StateGraph 的 load_knowledge 节点自动注入，无需手动调用工具获取。\n"
        f"❌ 禁止再次调用分析类工具（run_futures_technical_analysis、run_technical_analysis 等）。\n"
        f"ℹ️ 本工具为期货专用；债券分析请使用 run_technical_analysis，禁止改调 run_technical_analysis。\n"
        f"✅ 报告必须包含模板中的所有章节，基于数据摘要中的实际数值进行分析。\n\n"
    )


@tool
def run_intraday_analysis(
    bond_code: str = Field(description="债券代码（纯数字），如 2600002、260205"),
    frequencies: Optional[str] = Field(
        description="数据频率列表（逗号分隔），默认 '5min,30min'。一般留空即可。",
        default=None,
    ),
    price_type: str = Field(
        description="价格类型：yield=收益率（默认）, clean_price=净价",
        default="yield",
    ),
    start_date: Optional[str] = Field(
        description="起始日期（YYYY-MM-DD），可选。日内分析默认当日开盘到最新，一般留空。",
        default=None,
    ),
    end_date: Optional[str] = Field(
        description="结束日期（YYYY-MM-DD），可选。一般留空。",
        default=None,
    ),
    use_cache: bool = Field(
        description=(
            "是否复用 SessionStore 中的缓存数据（LLM 全程统一的刷新开关）。"
            "默认 False：从 API 拉取最新数据，并强制重新清洗与因子计算（安全优先）。"
            "设为 True：复用同会话内已拉取并处理过的 K线数据，跳过 API、清洗与因子计算。"
            "首次判定七则（仅每轮首次调用时参考；同轮内再次调用任何工作流工具一律传 True 复用）："
            "①问「现在/最新/实时/今日」→False；②问「回顾/上周/历史/对比」→可True；"
            "③用户存疑要求复核→可True；④刚分析完同券同频率的追加问题→可True；"
            "⑤跨日再分析同券→False（隔夜必过期）；⑥改了 start_date/end_date→False；⑦不确定→False。"
        ),
        default=False,
    ),
    local_kline_file: Optional[str] = Field(
        description=(
            "数据源开关（可选）：本地K线文件路径（CSV/XLSX，放 Database/raw/ 下可只给文件名）。"
            "传入后 fetch_kline 改为从该本地文件读取债券K线（替代调用 DM API），其余步骤不变。"
            "一次只能分析一个频率（文件频率须与 frequencies 一致，如 frequencies='30min'）；"
            "5min 与 30min 同时分析请分别用对应本地文件运行。不传则默认走 DM API，通常与 data_source='local' 搭配。"
        ),
        default=None,
    ),
    data_source: str = Field(
        description="数据来源：'api'=从 DM API 拉取K线（默认）；'local'=使用本地K线文件（需配合 local_kline_file 传入路径）。",
        default="api",
    ),
) -> str:
    """执行现券日内走势分析 Graph（GraphResult：数据摘要 + intraday.md 模板）。

    支持标的：债券（纯数字代码如 2600002）。国债期货请使用 run_futures_intraday_analysis。
    本工具是 Graph 编排单元，只交付数据与模板，不加载领域知识/准则/历史；
    这些知识由工作流静态文本（load_workflow 返回）引导主 LLM 在 ReAct 中获取。

    数据范围：用户指定 start_date/end_date 时优先使用；否则按日内工作流默认范围
    （5min=当日 08:30 开盘到最新；30min=最近 13 个交易日，28 自然日宽窗口拉取后按交易日裁剪）。
    数据源：默认 DM API；传 data_source='local' + local_kline_file 可改读本地文件（一次一个频率，通常 30min）。
    """
    from bond_quant_agent.workflows.intraday_analysis import prepare_intraday_analysis_state

    ia_graph = _workflow_context.get("ia_graph")
    config = _workflow_context.get("config")

    if ia_graph is None:
        return "执行失败：日内走势分析工作流未初始化"

    # 解析频率列表
    freq_list = None
    if frequencies:
        freq_list = [f.strip() for f in frequencies.split(",") if f.strip()]

    # 本地数据源开关：一个本地文件只能对应一个频率，避免把 30min 数据标成 5min
    local_file = (local_kline_file or "").strip() if data_source == "local" else ""
    if data_source == "local" and not local_file:
        return "执行失败：data_source='local' 需同时提供 local_kline_file（本地K线文件路径）。"

    # 30min 因子槽预检查（整体槽 intraday_analysis，未绑定即拦截，不拉数、不兜底）
    periods = freq_list or ["5min", "30min"]
    if local_file and len(periods) != 1:
        return (
            "执行失败：本地文件模式一次只能分析一个频率（一个文件对应一个频率）。"
            f"当前频率={periods}；现券本地文件通常为 30min，请传 frequencies='30min'，"
            "5min 与 30min 同时分析请分别用对应本地文件运行。"
        )
    if "30min" in periods:
        slot_err = _intraday_slot_precheck("intraday_analysis")
        if slot_err:
            return slot_err

    # 准备状态（日内专用，analysis_type 恒为 "intraday"）
    state = prepare_intraday_analysis_state(
        bond_code=bond_code,
        frequencies=freq_list,
        price_type=price_type,
        start_date=start_date,
        end_date=end_date,
        use_cache=_resolve_round_use_cache(use_cache),
        local_kline_file=local_file or None,
    )

    try:
        result = ia_graph.invoke(state, config=config)
    except Exception as e:
        return _workflow_failure(f"工作流执行异常 - {e}")

    # 检查错误
    error = result.get("error")
    if error:
        return _workflow_failure(error)

    # 提取 GraphResult（数据摘要 + 模板）
    report = result.get("report", "")
    if not report:
        return "执行完成，但未生成 GraphResult"

    from bond_quant_agent.tools.infra.review_tools import set_context_assembled_time
    set_context_assembled_time()

    return (
        f"✅ 现券日内走势分析 Graph 执行完成，以下为 GraphResult"
        f"（5min 时间轴 + Gvn/Tkn 订单流 + 因子IC排名 + intraday.md 模板）。\n"
        f"ℹ️ 30min 已全量重算因子值，历史 IC 经员工通道从因子层自动获取（IC 主来源）；因子层未命中时回退本次重算 IC 评估。\n"
        f"ℹ️ 5min 不做因子计算，仅作K线数据表；Gvn/Tkn 直接从K线原始字段读取。\n"
        f"ℹ️ 本工具只交付数据与模板，报告工序以工作流静态文本为准。\n\n"
        f"{report}"
    )


@tool
def run_futures_intraday_analysis(
    futures_code: str = Field(
        description="国债期货合约代码（字母品种前缀+4位合约月份），如 T2612、TL2612、TF2612、TS2612"
    ),
    frequencies: Optional[str] = Field(
        description="数据频率列表（逗号分隔），默认 '5min,30min'。一般留空即可。",
        default=None,
    ),
    start_date: Optional[str] = Field(
        description="起始日期（YYYY-MM-DD），可选。期货日内默认当日 09:30 开盘到最新，一般留空。",
        default=None,
    ),
    end_date: Optional[str] = Field(
        description="结束日期（YYYY-MM-DD），可选。一般留空。",
        default=None,
    ),
    use_cache: bool = Field(
        description=(
            "是否复用 SessionStore 中的缓存数据（LLM 全程统一的刷新开关）。"
            "默认 False：从 API 拉取最新数据，并强制重新清洗与因子计算（安全优先）。"
            "设为 True：复用同会话内已拉取并处理过的 K线数据，跳过 API、清洗与因子计算。"
            "首次判定七则（仅每轮首次调用时参考；同轮内再次调用任何工作流工具一律传 True 复用）："
            "①问「现在/最新/实时/今日」→False；②问「回顾/上周/历史/对比」→可True；"
            "③用户存疑要求复核→可True；④刚分析完同券同频率的追加问题→可True；"
            "⑤跨日再分析同券→False（隔夜必过期）；⑥改了 start_date/end_date→False；⑦不确定→False。"
        ),
        default=False,
    ),
) -> str:
    """执行国债期货日内走势分析 Graph（GraphResult：数据摘要 + futures_intraday.md 模板）。

    支持标的：国债期货 T/TF/TS/TL 合约（如 T2612、TL2612）。现券请使用 run_intraday_analysis。
    本工具是 Graph 编排单元，只交付数据与模板，不加载期货领域知识/准则/历史；
    这些知识由工作流静态文本（load_workflow 返回）引导主 LLM 在 ReAct 中获取。

    🚨 方向口径（与现券相反）：期货价格上行=偏多、下行=偏空；
    因子信号值>0→价格上行→多，信号值<0→价格下行→空。

    数据范围：5min=当日 09:30 开盘到最新；30min=最近 13 个交易日
    （28 自然日宽窗口拉取后按交易日裁剪）。用户指定 start_date/end_date 时优先使用。
    """
    from bond_quant_agent.workflows.futures_intraday_analysis import (
        prepare_futures_intraday_analysis_state,
    )

    # 期货日内使用独立 StateGraph（fetch_futures_kline 取数节点）
    fia_graph = _workflow_context.get("fia_graph")
    config = _workflow_context.get("config")

    if fia_graph is None:
        return "执行失败：期货日内走势分析工作流未初始化"

    # 解析频率列表
    freq_list = None
    if frequencies:
        freq_list = [f.strip() for f in frequencies.split(",") if f.strip()]

    # 30min 因子槽预检查（整体槽 futures_intraday_analysis，未绑定即拦截；
    # 与现券 run_intraday_analysis 共用 _intraday_slot_precheck，口径完全一致）
    periods = freq_list or ["5min", "30min"]
    if "30min" in periods:
        slot_err = _intraday_slot_precheck("futures_intraday_analysis")
        if slot_err:
            return slot_err

    # 准备状态（期货专用：instrument_type=futures + price_type=net_price + analysis_type=intraday）
    try:
        state = prepare_futures_intraday_analysis_state(
            futures_code=futures_code,
            frequencies=freq_list,
            start_date=start_date,
            end_date=end_date,
            use_cache=_resolve_round_use_cache(use_cache),
        )
    except ValueError as e:
        return f"执行失败：{e}"

    try:
        result = fia_graph.invoke(state, config=config)
    except Exception as e:
        return _workflow_failure(f"工作流执行异常 - {e}")

    # 检查错误
    error = result.get("error")
    if error:
        return _workflow_failure(error)

    # 提取 GraphResult（数据摘要 + 模板）
    report = result.get("report", "")
    if not report:
        return "执行完成，但未生成 GraphResult"

    from bond_quant_agent.tools.infra.review_tools import set_context_assembled_time
    set_context_assembled_time()

    return (
        f"✅ 期货日内走势分析 Graph 执行完成，以下为 GraphResult"
        f"（5min 价格时间轴 + 成交量/持仓量 + 因子IC排名 + futures_intraday.md 模板）。\n"
        f"ℹ️ 30min 已全量重算因子值，历史 IC 经员工通道从因子层自动获取（IC 主来源）；因子层未命中时回退本次重算 IC 评估。\n"
        f"ℹ️ 5min 不做因子计算，仅作价格时间轴；成交量/持仓量直接从K线原始字段读取。\n"
        f"ℹ️ 本工具只交付数据与模板，报告工序以工作流静态文本为准。\n\n"
        f"{report}"
    )


def _record_used_train_params(
    source_desc: str,
    data_source: str,
    start_date: Optional[str],
    end_date: Optional[str],
    target_column: str,
    group_name_used: str,
    group_id_used: str,
    feature_mode: str,
    combo_id: str,
    feature_count: int,
    search_type: str,
    selection_metric: str,
) -> None:
    """回写「训练参数」暂存（status=used）——Web 侧边栏「🧪 训练参数」显示最近一次训练用参

    2026-10-10：纯展示层写入（存 model_groups.json 的 train_params 键），失败静默，
    不影响训练结果与返回块；run_ml 成功返回前调用。
    """
    try:
        from bond_quant_agent.tools.model import model_group_store as _mg_store

        if data_source == "bond_code":
            time_range = f"{start_date or ''} ~ {end_date or ''}".strip(" ~") or "（默认范围）"
        elif data_source == "data_file":
            time_range = "文件内全部"
        else:
            time_range = "沿用缓存数据范围"
        feature_desc = (
            f"因子组合 {combo_id}" if feature_mode == "combo" and combo_id
            else f"用户指定列（{feature_count} 列）" if feature_mode == "manual"
            else "未知"
        )
        group_desc = (
            f"{group_name_used}（{group_id_used}）" if group_name_used
            else (group_id_used or "未指定")
        )
        _mg_store.save_train_params({
            "数据来源": source_desc or data_source,
            "时间范围": time_range,
            "目标列": target_column,
            "模型组": group_desc,
            "特征来源": feature_desc,
            "超参搜索": search_type or "grid_search",
            "评价指标": selection_metric or "accuracy",
        }, status="used")
    except Exception:  # noqa: BLE001 - 展示层暂存失败不影响训练结果
        pass


def _record_fa_params(
    data_source: str,
    local_kline_file: Optional[str],
    start_date: Optional[str],
    end_date: Optional[str],
    combo_used: str,
) -> None:
    """回写「分析参数」暂存（status=used）——Web 侧边栏「🧮 因子分析 → 🧪 分析参数」显示最近一次分析用参

    2026-10-10：纯展示层写入（存 Factorsbase/factor_combinations.json 的 fa_params 键），
    失败静默，不影响分析结果与返回块；run_factor_analysis 成功返回前调用。
    """
    try:
        from bond_quant_agent.tools.factor import factor_combo_store as _cs

        source_desc = (
            f"本地文件 {local_kline_file}（跳过 DM API）"
            if (data_source == "local" and local_kline_file) else "DM API"
        )
        try:
            from bond_quant_agent.workflows.constants import (
                FACTOR_ANALYSIS_RANGES, describe_range_table,
            )
            _default_range_desc = f"按频率默认（{describe_range_table(FACTOR_ANALYSIS_RANGES)}）"
        except Exception:  # noqa: BLE001 - 展示层兜底
            _default_range_desc = "按频率默认"
        time_range = (
            f"{start_date} ~ {end_date}（用户指定）"
            if (start_date and end_date) else _default_range_desc
        )
        _cs.save_fa_params({
            "数据来源": source_desc,
            "时间范围": time_range,
            "分析因子组合": combo_used or "未绑定（回退全部注册因子）",
            "评价指标组合": "IC / Rank IC / 多空收益 / 分布统计（固定四项）",
        }, status="used")
    except Exception:  # noqa: BLE001 - 展示层暂存失败不影响分析结果
        pass


@tool
def run_ml(
    target_column: str = Field(description="目标列名（用户自指定标签列，须存在于数据中；"
        "因子计算会内置产出 target_binary（未来收益率>0）与 target_return 可直接指定）"),
    data_tag: str = Field(
        description="**非数据源**：复用 SessionStore 中已缓存训练数据的 tag（如 'training_data_20260716'），"
        "跳过重复取数；与 data_file / bond_code 互斥",
        default="",
    ),
    data_file: str = Field(
        description="**真实数据源一**：本地数据文件路径（CSV/Excel，K线数据；放 Database/raw/ 下可只给文件名，如 '260205_30min_Total.csv'），"
        "加载后落入会话缓存；与 data_tag / bond_code 互斥",
        default="",
    ),
    bond_code: str = Field(
        description="**真实数据源二**：债券代码（从 DM API 拉取K线作为训练数据，如 '2600002'），"
        "拉取后落入会话缓存；与 data_tag / data_file 互斥。注意：K线原始数据无标签列，"
        "需先用标签工程生成目标列（或指定内置 target_binary），否则训练报错",
        default="",
    ),
    frequency: str = Field(
        description="K线频率（仅 bond_code 模式使用）：1min/5min/15min/30min/60min/daily/weekly/monthly，默认 daily",
        default="daily",
    ),
    start_date: str = Field(
        description="拉取起始日期（仅 bond_code 模式必填，如 '2026-01-01'）",
        default="",
    ),
    end_date: str = Field(
        description="拉取结束日期（仅 bond_code 模式必填，如 '2026-06-30'）",
        default="",
    ),
    feature_columns: str = Field(
        description="用户指定的特征列（逗号分隔，如 'rsi_14,RSV5'），**仅在因子槽 model_training "
        "未绑定组合时生效**：槽为空时工作流会先终止并给出缓存数据可用列清单，你需与用户交互"
        "确认特征指标后带本参数重新调用；槽已绑定组合时组合优先，本参数被忽略",
        default="",
    ),
    use_scaling: bool = Field(
        description="是否对特征列做 StandardScaler 缩放（标签列原样）。默认 True",
        default=True,
    ),
    use_split: bool = Field(
        description="是否按时间顺序切训练/验证/测试三集（默认 70/15/15）：各模型用训练集训练、"
        "训练段做 walk-forward 多折 CV（验证集为独立确认集，不参与调优），"
        "测试集只在报告出一次泛化成绩",
        default=True,
    ),
    split_ratio: str = Field(
        description="三集划分比例（use_split=True 时生效），格式 '训练/验证/测试' 如 '0.7/0.15/0.15'，总和须为 1",
        default="0.7/0.15/0.15",
    ),
    embargo_bars: int = Field(
        description="段间隔离带根数（默认 21 = 最长滚动回看 20 根 + 「下一根」标签前瞻 1 根）："
        "训练/验证两段各削尾该根数，防边界两侧共享滚动窗口与标签前瞻造成轻度泄漏；0 = 关闭隔离带",
        default=21,
    ),
    model_group_id: str = Field(
        description="模型组 ID（如 'group_20261008_001'）：工作流按该组成员逐个循环训练；"
        "留空则用工作流槽 model_group 当前绑定的模型组。"
        "组内仅一个模型 = 单一模型训练，多个模型 = 多模型循环训练",
        default="",
    ),
    selection_metric: str = Field(
        description="各模型超参搜索与训练段 CV 的评分口径：accuracy（默认，准确率）| roc_auc（区分度，"
        "类别不平衡时更稳健）| f1（精确率与召回率的综合）。某模型不支持该指标时自动回退 accuracy",
        default="accuracy",
    ),
    use_cache: bool = Field(
        description="是否复用会话缓存：True=命中 tag 则跳过加载/清洗/因子计算；False（默认）=重新加载计算",
        default=False,
    ),
    search_type: str = Field(
        description="调优搜索方式：grid_search（网格搜索，默认）或 random_search（随机搜索）",
        default="grid_search",
    ),
    param_grid: Optional[dict] = Field(
        description="自定义参数网格（如 {'n_estimators': [50, 100]}）；留空用模型库默认网格",
        default=None,
    ),
) -> str:
    """机器学习全链工作流（ML_SG：模型组双层循环，一条流水线到底）。加载 → **数据质量核验 + 因子组合状态检测** → 清洗 → 因子计算（仅 combo 模式）→ 组装X/Y → 缩放入库 → 三集划分 → 遍历模型组逐个「基线训练 → 评估+超参搜索 → 最优重训 → 保存摘要」→ 逐模型汇总报告。

    ⚠️ **调用前置（硬性）**：仅当用户发出明确的开始/执行指令（如「开始训练」「跑一遍模型」「执行」）时才可调用本工具；
    用户只是在指定/调整训练参数（如「调整模型训练参数：…」，或逐项答复参数确认）时禁止调用——应先复述参数清单并询问是否开始训练，等待用户确认。

    数据来源：真实数据源只有两条（数据必须为K线，含价格列 close_yield / close_net_price / close_price），
    两者取到的数据一律先落缓存（SessionStore 中转）再进工作流；**加载后先做数据质量核验**
    （时序样本：时间列可解析 + 行数下限；原始数据：组合依赖的价格类列齐备），不通过即终止并说明原因：
    1. data_file：本地K线 CSV/Excel 文件路径（真实源一；本地数据文件区为 Database/raw/，可只给文件名），工作流自动加载进缓存
    2. bond_code：债券代码 + frequency + start_date/end_date（真实源二），从 DM API 拉取K线
    3. data_tag：**非数据源**，只是「复用已在 SessionStore 缓存里的数据」的入口，跳过重复取数

    特征来源统一（2026-10-09 起，不再区分本地文件 / API 数据的因子计算差异）：
    - 默认（slot.model_training 已绑定因子组合）：无论数据来源，一律由组合计算值作特征矩阵
      （先用 factor_lifecycle 确认槽绑定；组合依赖列缺失会在核验节点被拦截）；
    - 槽未绑定组合时：工作流会终止并给出缓存可用列清单，Agent 需与用户交互确认特征指标列，
      然后带 feature_columns 参数重新调用（直接取缓存数据列作特征，不跑因子计算）。
    标签为用户自指定目标列（target_column，须存在于数据中，可用内置 target_binary）。
    训练原材料按时间顺序切训练/验证/测试三集（默认 70/15/15），三集各落 SessionStore tag；
    段间再削尾 embargo_bars 根作隔离带（purge + embargo，默认 21，防滚动窗口与标签前瞻跨界泄漏）。

    训练对象为**模型组**（不区分单/多模型模式，组内仅一个模型即等价单模型训练）：
    - 模型组由模型库中的模型选取集合而成，用 model_store 工具 create_group 创建、bind_group 绑定到槽 model_group；
    - 未绑定且未传 model_group_id 时工作流报错并提示先建组绑槽。

    双层循环（模型训练之前的节点不变）：
    - 循环 2（模型循环）：select_next_model 遍历模型组成员，逐个选中 current_model；
    - 循环 1（超参循环）：train_baseline_model（基线训练，落盘 {模型名}_baseline.pkl）
      → search_hyperparams（评估该模型三段指标 + walk-forward CV + 超参搜索）
      → retrain_with_best（最优参数重训，落盘 {模型名}_tuned.pkl）
      → save_model_summary（保存该模型完整训练摘要入缓存）→ 回循环 2。

    流水线终点（不再选冠军）：全部模型各跑完一遍后，汇总为**一份逐模型报告**
    （数据概览 + 模型组总览 + 逐模型明细 + 数据包清单）。

    参数：
    - target_column: 目标列名（自指定标签列）
    - data_file / bond_code: 两条真实数据源（本地文件 / DM API 拉K线），取到的数据先落缓存再进工作流
    - data_tag: **非数据源**，复用已在会话缓存里的数据（跳过重复取数）
    - frequency: K线频率（仅 bond_code 模式）
    - start_date / end_date: 拉取日期区间（仅 bond_code 模式必填）
    - feature_columns: 用户指定的特征列（仅因子槽未绑定组合时生效；交互确认后传入）
    - use_scaling: 是否缩放特征列（默认 True）
    - use_split: 是否三集划分（默认 True）
    - split_ratio: 划分比例（默认 '0.7/0.15/0.15'）
    - embargo_bars: 段间隔离带根数（默认 21，0 = 关闭）
    - model_group_id: 模型组 ID（留空用槽 model_group 绑定）
    - selection_metric: 各模型超参搜索与 CV 的评分口径 accuracy/roc_auc/f1（默认 accuracy）
    - use_cache: 是否复用会话缓存（默认 False 拉新）
    - search_type: 超参搜索方式（默认 grid_search）
    - param_grid: 自定义参数网格（留空用模型库默认网格）

    返回：数据来源与质量核验结果 + 清洗统计 + 特征来源（因子组合 / 用户指定缓存列）+ 缩放状态 + 数据划分 + 模型组与逐模型清单 + 逐模型调优结果 + 数据包暂存 tag + 报告模板与逐模型摘要缓存 tag（非完整报告文本），需基于此生成一份逐模型汇总报告。
    """
    from bond_quant_agent.workflows.ml_workflow import prepare_ml_state

    ml_graph = _workflow_context.get("ml_graph")
    config = _workflow_context.get("config")

    if ml_graph is None:
        return "执行失败：ML 全链工作流未初始化"

    # 数据来源取值校验（两条真实源 data_file / bond_code + 缓存复用 data_tag，恰好取一个）
    has_tag = bool(data_tag and str(data_tag).strip())
    has_file = bool(data_file and str(data_file).strip())
    has_code = bool(bond_code and str(bond_code).strip())
    if not (has_tag or has_file or has_code):
        return (
            "执行失败：请提供数据来源——真实数据源只有两条："
            "data_file（本地K线文件路径，放 Database/raw/ 下可只给文件名）、bond_code（债券代码+frequency+start_date/end_date 从 DM API 拉取）；"
            "若数据已在会话缓存中，可用 data_tag 复用（非数据源）"
        )
    if (has_tag + has_file + has_code) > 1:
        return (
            "执行失败：请只指定一个——两条真实源 data_file / bond_code 取其一，"
            "或 data_tag（复用会话缓存），请勿同时提供多个"
        )
    data_source = "data_tag" if has_tag else ("data_file" if has_file else "bond_code")

    # use_cache 轮内一次性判定门（规范 v2：本轮首次按 LLM 传值，后续强制 True）
    use_cache = _resolve_round_use_cache(use_cache)

    # 准备状态
    state = prepare_ml_state(
        data_tag=data_tag or None,
        target_column=target_column,
        data_source=data_source,
        data_file=data_file or None,
        bond_code=bond_code or None,
        frequency=frequency or None,
        start_date=start_date or None,
        end_date=end_date or None,
        feature_columns=feature_columns,
        use_cache=use_cache,
        use_scaling=use_scaling,
        use_split=use_split,
        split_ratio=split_ratio,
        embargo_bars=embargo_bars,
        model_group_id=model_group_id,
        selection_metric=selection_metric,
        search_type=search_type,
        param_grid=param_grid,
    )

    try:
        result = ml_graph.invoke(state, config=config)
    except Exception as e:
        return _workflow_failure(f"工作流执行异常 - {e}")

    # 检查错误
    error = result.get("error")
    if error:
        return _workflow_failure(error)

    # 提取结果（合并报告：调优对比 + 训练评估）
    report = result.get("tuning_report", "")
    source_desc = result.get("source_desc", "")
    cleaning_stats = result.get("cleaning_stats") or {}
    if cleaning_stats.get("cleaning_skipped"):
        cleaning_line = f"未执行（{cleaning_stats['cleaning_skipped']}），当前为原始数据"
    elif cleaning_stats.get("cache_reused"):
        cleaning_line = "复用缓存清洗结果"
    elif cleaning_stats:
        removed_note = (
            f"，剔除空白行 {cleaning_stats.get('blank_rows_removed', 0)} 行"
            f"（剔除行明细 tag='{cleaning_stats.get('removed_rows_tag', '')}'）"
            if cleaning_stats.get("removed_rows_count")
            else "，无空白行"
        )
        fmt = cleaning_stats.get("format_check") or {}
        if fmt.get("deferred"):
            # 目标列不存在（内置标签由后续因子计算生成）→ 该项延后至准备层校验，如实显示
            fmt_note = (
                f"；ML 格式检查{'通过' if fmt.get('passed') else '未通过'}"
                f"（{len(fmt.get('checks', []))} 项，其中目标列校验延后至准备层：清洗时目标列缺失，"
                f"可能由因子计算生成，真实性由 prepare_training_material 把关）"
            )
        else:
            fmt_note = f"；ML 格式检查{'通过' if fmt.get('passed') else '未通过'}（{len(fmt.get('checks', []))} 项）"
        cleaning_line = f"已执行：仅剔除空白行（IQR 剪裁已关闭）{removed_note}{fmt_note}"
    else:
        cleaning_line = "未执行"

    # 特征来源与数据质量核验（2026-10-09：统一因子组合，槽为空时由用户指定缓存特征列）
    combo_id = result.get("combo_id", "")
    feature_mode = result.get("feature_mode", "")
    feature_names = result.get("feature_names") or []
    use_scaling_used = result.get("use_scaling", True)
    if feature_mode == "manual":
        cols_preview = "、".join(feature_names[:10]) + ("……" if len(feature_names) > 10 else "")
        combo_line = f"用户指定缓存特征列（{len(feature_names)} 个）：{cols_preview}"
    elif combo_id:
        combo_line = f"{combo_id}（实际产出特征 {len(feature_names)} 个）"
    else:
        combo_line = "未知"

    data_quality = result.get("data_quality") or {}
    if data_quality:
        dq_bits = "；".join(
            f"{c.get('check')}：{c.get('actual')}" for c in (data_quality.get("checks") or [])
        )
        quality_line = dq_bits or "通过"
        dq_notes = data_quality.get("notes") or []
        if dq_notes:
            quality_line += f"（备注：{'；'.join(dq_notes)}）"
    else:
        quality_line = "无核验记录"

    scaling_line = (
        "StandardScaler 已缩放特征列（标签原样；scaler 仅用训练集拟合，验证/测试集只做变换），"
        "prep scaler 已随各基线保存"
    ) if use_scaling_used else "未缩放（use_scaling=False）"

    # 三集划分信息
    split_info = result.get("split_info") or {}
    if split_info:
        split_line = (
            f"按时间顺序切（比例 {split_info.get('ratio')}）：训练 {split_info.get('n_train')} / "
            f"验证 {split_info.get('n_val')} / 测试 {split_info.get('n_test')}；"
            f"三集 tag：{split_info.get('train_tag')}（调优请吃此 tag）/ {split_info.get('val_tag')} / {split_info.get('test_tag')}"
        )
        if split_info.get("purged_rows"):
            split_line += (
                f"\n  段间隔离带（purge + embargo）：训练/验证各削尾 {split_info.get('embargo_bars')} 根，"
                f"共剔除 {split_info.get('purged_rows')} 行（剔除行 tag='{split_info.get('purged_tag', '')}'）"
            )
        if split_info.get("time_source"):
            split_line += f"\n  行序依据：按 {split_info.get('time_source')} 升序（已做时序规范化）"
        seg = split_info.get("segments") or {}
        seg_bits = [
            f"{label} 正/负={s.get('n_pos')}/{s.get('n_neg')}（多数类基准 {s.get('majority_baseline')}）"
            for key, label in (("train", "训练"), ("val", "验证"), ("test", "测试"))
            if (s := seg.get(key))
        ]
        if seg_bits:
            split_line += "\n  各段类别比例：" + "；".join(seg_bits) + "（报告须与多数类基准对照）"
    else:
        split_line = "未划分（use_split=False，全量训练，无独立测试集）"

    # 模型组与逐模型清单
    sel_metric = (result.get("selection_metric") or "accuracy").strip().lower()
    group_id_used = result.get("model_group_id", "")
    group_name_used = result.get("group_name", "")
    models = result.get("models") or []

    # 回写「训练参数」暂存：Web 侧边栏「🧪 训练参数」显示最近一次训练用参（2026-10-10）
    _record_used_train_params(
        source_desc=source_desc, data_source=data_source,
        start_date=start_date, end_date=end_date,
        target_column=target_column, group_name_used=group_name_used,
        group_id_used=group_id_used, feature_mode=feature_mode,
        combo_id=combo_id, feature_count=len(feature_names),
        search_type=search_type, selection_metric=sel_metric,
    )

    def _fmt_metrics(m):
        if not m:
            return "未评估"
        return ", ".join(
            f"{k}={float(m[k]):.4f}"
            for k in ("accuracy", "roc_auc", "f1")
            if isinstance(m.get(k), (int, float))
        ) or "无可用指标"

    def _fmt_tuned_cv(m):
        """调优后 CV（best 候选 mean±std，取自搜索 all_results 首位）"""
        all_results = (m.get("search_data") or {}).get("all_results") or []
        best = next((r for r in all_results if isinstance(r.get("mean_score"), (int, float))), None)
        if best is None:
            return "未执行"
        ms, ss = best.get("mean_score"), best.get("std_score")
        return (f"{float(ms):.4f}±{float(ss):.4f}"
                if isinstance(ss, (int, float)) else f"{float(ms):.4f}")

    group_line = f"{group_name_used or '（未命名）'}（{group_id_used}）｜{len(models)} 个模型"

    model_lines = []
    if models:
        for m in models:
            name = m.get("model_name", "")
            if m.get("error"):
                model_lines.append(f"  - {name}：⚠️ 基线训练失败（{m['error']}）")
                continue
            tune_note = (
                f"⚠️ 调优未完成（{m['tune_stage_error']}）"
                if m.get("tune_stage_error")
                else f"最优参数={m.get('best_params')}"
            )
            # 逐模型一行：与报告性能表口径一致（调优后 CV / 调优后三段 / 基线测试；不含产物路径）
            model_lines.append(
                f"  - {name}｜调优后 CV {_fmt_tuned_cv(m)}"
                f"｜训练 {_fmt_metrics(m.get('tuned_metrics'))}"
                f"｜验证 {_fmt_metrics(m.get('tuned_val_metrics'))}"
                f"｜测试 {_fmt_metrics(m.get('tuned_test_metrics'))}"
                f"｜基线测试 {_fmt_metrics(m.get('test_metrics'))}\n"
                f"      {tune_note}"
            )
    else:
        model_lines.append("  - 无（模型组成员均训练失败）")

    # 逐模型摘要 + ML 数据包（写入缓存，报告/落盘素材）
    summary_tags = result.get("model_summary_tags") or []
    export_tag = result.get("export_tag", "")
    summary_line = (
        "、".join(f"tag='{t}'" for t in summary_tags)
        if summary_tags
        else "（无，全部模型训练可能均失败）"
    )

    return (
        f"✅ ML 全链完成（模型组双层循环：逐模型 基线训练 → 评估+超参搜索 → 最优重训 → 保存摘要）\n\n"
        f"📦 数据来源：{source_desc}\n"
        f"🔎 数据质量核验：{quality_line}\n"
        f"🧹 数据清洗：{cleaning_line}\n"
        f"🔗 特征来源：{combo_line}\n"
        f"⚖️ 特征缩放：{scaling_line}\n"
        f"📊 数据划分：{split_line}\n"
        f"🧩 模型组：{group_line}\n"
        f"🎯 评分口径：{sel_metric}（各模型在训练段 walk-forward 5 折 CV 上评分；"
        f"验证段为独立确认集不参与调优；模型不支持该指标时回退 accuracy）\n"
        f"📚 逐模型清单（{len(models)} 个）：\n" + "\n".join(model_lines) + "\n"
        f"📝 逐模型摘要缓存（供报告「逐模型明细」取材）：{summary_line}\n"
        f"📁 ML 数据包（已暂存缓存，保存需你确认）：\n"
        f"  - tag='{export_tag or '（未生成）'}'\n"
        f"  - 内容：顶层 data.csv（清洗后原始数据）+ 每模型一个子文件夹"
        f"（{{模型名}}/predictions.csv、{{模型名}}/confusion_matrix.csv）\n\n"
        f"{'=' * 60}\n"
        f"{report}\n\n"
        f"═══════════════════════════════════════════════════════════════\n"
        f"📌 你的任务：基于上述模板、逐模型摘要和数据统计，生成一份**逐模型汇总报告**："
        f"含「数据概览」「模型组总览」「逐模型明细」「数据包清单」四章。\n"
        f"❌ 禁止在报告前后添加任何自己的话。\n"
        f"❌ 禁止再次调用任何工具（包括 run_ml、predict 等）。\n"
        f"✅ 报告必须包含模板中的所有章节，基于逐模型摘要与上方统计行的实际数值进行分析"
        f"（含数据清洗记录、特征工程、数据划分与逐模型对比；测试集指标是一次性泛化成绩，"
        f"禁止用测试集表现反推调参建议）；逐个模型独立成段，不评选冠军。\n"
        f"✅ 输出报告后，询问用户是否保存「训练报告 + ML 数据包」（双存，一次确认）：\n"
        f"   ① 数据包落盘：model_store action='save_export_bundle'（tag 见📁数据包清单、"
        f"name 传模型组名作文件夹后缀），并把报告全文作为 report_text 一并传入——包内将含 report.md；\n"
        f"   ② 报告库归档：调用 save_report（content=报告全文、report_type='模型训练报告'、"
        f"bond_code 取训练标的代码（从数据来源描述中提取：本地文件名前缀如 260205 / DM API 代码）、"
        f"date=当天 YYYYMMDD）——归档至 Database/models/reports/模型训练报告/{{代码}}/。\n"
        f"   拒绝则两者都跳过，禁止未经同意自动保存。"
    )



