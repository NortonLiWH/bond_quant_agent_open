# -*- coding: utf-8 -*-
"""
Agent 子系统初始化函数

将 Agent.__init__ 的 10 项初始化职责拆分为独立函数，
每个函数负责一个子系统的初始化，可独立测试和 mock。
"""

from typing import Tuple, List
from langchain_openai import ChatOpenAI

from bond_quant_agent.llm_engine.config import AgentConfig
from bond_quant_agent.tools.session_store import SessionStore
from bond_quant_agent.tools.registry import ToolRegistry
from bond_quant_agent.tools.loader import discover_all_tools
from bond_quant_agent.tools.infra.memory_manager import MemoryManager
from bond_quant_agent.tools.infra.langgraph_store import MemoryStoreAdapter

# 初始化信息汇总：各 init_* 填充，供 CLI 启动末尾「四层架构速览」读取
# （与 架构文件/项目全局架构.md 2.1 节四层总览呼应，仅展示层数据，不参与逻辑）
INIT_INFO = {}


def init_tool_system(registry: ToolRegistry,
                     session_store: SessionStore = None) -> Tuple[List, SessionStore]:
    """初始化工具系统：创建/接收 SessionStore + 发现工具 + 注入

    Args:
        registry: 工具注册表
        session_store: 可选的会话级数据仓库（2026-11-18：由会话空间持有，
            组合根传入；不传时内部新建，兼容独立测试）

    Returns:
        (tools_raw, session_store)
    """
    # 先准备 SessionStore，供工厂函数（如 make_csv_writer）闭包捕获
    session_store = session_store or SessionStore()
    discover_all_tools(registry, session_store)

    # 注入 SessionStore 给需要的工具（仅 BaseTool 子类有此属性）
    for tool in registry.get_all():
        # 通过 ToolHandle.raw 访问原始对象
        raw = getattr(tool, 'raw', tool)  # 兼容 ToolHandle 和原始对象
        if hasattr(raw, '_session_store'):
            raw.session_store = session_store

    # csv_writer 已通过工厂函数注册（闭包捕获 session_store，无需模块级注入）
    # 保留 set_csv_writer_session_store 用于向后兼容（模块级 csv_writer 可能被直接 import）
    from bond_quant_agent.tools.output.csv_writer_native import set_csv_writer_session_store
    set_csv_writer_session_store(session_store)

    # 因子记忆模块：save_analysis_snapshot 需从 SessionStore 读取因子 DataFrame（模块级注入，模式同 csv_writer）
    from bond_quant_agent.tools.factor.factor_memory_native import set_factor_memory_session_store
    set_factor_memory_session_store(session_store)

    tools_raw = registry.get_all()
    # 此时尚未注册 StateGraph 单元入口工具，即 Tool 工作单元总数（双轨制 13B+22A=35，含认知导图检索工具）
    INIT_INFO["atomic_tools"] = len(tools_raw)
    return tools_raw, session_store


def init_llm(config: AgentConfig) -> ChatOpenAI:
    """初始化 LLM 实例"""
    return ChatOpenAI(**config.to_llm_kwargs())


def init_memory() -> Tuple[MemoryManager, MemoryStoreAdapter]:
    """初始化长期记忆系统

    base rules 由 RuleMemory._load() 直接从 memory_rules.py 加载，
    无需额外的 seed 填充步骤。

    Returns:
        (memory_manager, store)
    """
    memory_manager = MemoryManager()
    _rule_count = len(memory_manager.rules.list_rules())
    _pref_count = len(memory_manager.preferences.list_all())
    # 记忆加载数量由 CLI 末尾「四层架构就绪速览」④统一展示（INIT_INFO），此处不再重复打印
    INIT_INFO["rules"] = _rule_count
    INIT_INFO["prefs"] = _pref_count

    store = MemoryStoreAdapter(memory_manager)
    return memory_manager, store


def init_workflows(
    registry: ToolRegistry,
    session_store: SessionStore,
    config: AgentConfig,
):
    """初始化 StateGraph 标准流程单元 + 单元入口工具（run_*）

    Returns:
        (ta_graph, fa_graph, fta_graph, ia_graph, fia_graph, combo_graph, ml_graph,
         workflow_tools（run_* 单元入口工具）, node_factory)
    """
    from bond_quant_agent.workflows.nodes import NodeFactory
    from bond_quant_agent.workflows.technical_analysis import build_technical_analysis_graph
    from bond_quant_agent.workflows.factor_analysis import build_factor_analysis_graph
    from bond_quant_agent.workflows.futures_technical_analysis import build_futures_technical_analysis_graph
    from bond_quant_agent.workflows.intraday_analysis import build_intraday_analysis_graph
    from bond_quant_agent.workflows.futures_intraday_analysis import build_futures_intraday_analysis_graph
    from bond_quant_agent.workflows.factor_combo import build_factor_combo_graph
    from bond_quant_agent.workflows.ml_workflow import build_ml_graph
    from bond_quant_agent.workflows.training_nodes import (
        make_load_source_data, make_check_data_quality, make_clean_training_data,
        make_compute_training_factors, make_prepare_training_material,
        make_select_next_model, make_train_baseline_model,
    )
    from bond_quant_agent.workflows.tuning_nodes import (
        make_search_hyperparams, make_retrain_with_best,
        make_save_model_summary, make_assemble_report,
    )
    from bond_quant_agent.tools.workflow_tools import init_workflow_tools

    node_factory = NodeFactory(registry, session_store)
    ta_graph = build_technical_analysis_graph(node_factory)
    fa_graph = build_factor_analysis_graph(node_factory)
    fta_graph = build_futures_technical_analysis_graph(node_factory)
    ia_graph = build_intraday_analysis_graph(node_factory)
    fia_graph = build_futures_intraday_analysis_graph(node_factory)
    combo_graph = build_factor_combo_graph()

    # ML_SG：模型组双层循环流水线（循环1 超参 / 循环2 模型循环，2026-10-08；
    # 2026-10-09 加载后新增数据核验节点，特征来源统一按因子组合分流 combo/manual）
    ml_graph = build_ml_graph({
        # 训练段（模型训练之前）
        "load_source_data": make_load_source_data(registry, session_store),
        "check_data_quality": make_check_data_quality(session_store),
        "clean_training_data": make_clean_training_data(registry, session_store),
        "compute_training_factors": make_compute_training_factors(registry, session_store),
        "prepare_training_material": make_prepare_training_material(session_store),
        # 循环 2（模型循环）：遍历模型组成员
        "select_next_model": make_select_next_model(session_store),
        "train_baseline_model": make_train_baseline_model(),
        # 循环 1（超参循环）：评估基线 → 超参搜索 → 最优重训 → 保存摘要
        "search_hyperparams": make_search_hyperparams(registry, session_store),
        "retrain_with_best": make_retrain_with_best(registry, session_store),
        "save_model_summary": make_save_model_summary(session_store),
        # 汇总：逐模型报告（不选冠军）
        "assemble_report": make_assemble_report(session_store),
    })
    # StateGraph 标准流程单元就绪信息由 CLI 末尾「四层架构就绪速览」③统一展示
    _sg_names = ["技术分析", "因子分析", "期货技术分析", "日内走势分析", "期货日内走势分析", "组合因子", "ML全链"]
    INIT_INFO["sg_count"] = len(_sg_names)
    INIT_INFO["sg_names"] = _sg_names

    # 因子组合与工作流组合槽（slot 模式）加载信息：槽为纲，一段式展示
    try:
        from bond_quant_agent.tools.factor import factor_combo_store as _combo_store
        _combos = _combo_store.list_combos()
        _slot_map = _combo_store.list_slots()
        _combo_by_id = {
            c.get("combo_id"): (c.get("name") or "未命名", len(c.get("roster", [])))
            for c in _combos
        }
        if not _combos and not _slot_map:
            print("[COMBO] 因子组合：无（未创建任何组合，各工作流回退全部注册因子）")
        else:
            _lines = [f"[COMBO] 因子组合 {len(_combos)} 个，槽绑定如下："]
            _entries = [
                f"{slot.ljust(28)}→ {cid or '未绑定（回退全部注册因子）'}"
                + (
                    f"（{_combo_by_id[cid][0]} · {_combo_by_id[cid][1]}因子）"
                    if cid in _combo_by_id
                    else ""
                )
                for slot, cid in (_slot_map or {}).items()
            ]
            _bound = {cid for cid in (_slot_map or {}).values() if cid}
            _free = [
                f"{cid}（{_name} · {_n}因子）"
                for cid, (_name, _n) in _combo_by_id.items()
                if cid not in _bound
            ]
            if _free:
                _entries.append("未入槽：" + "、".join(_free))
            for i, _e in enumerate(_entries):
                _prefix = "  └─" if i == len(_entries) - 1 else "  ├─"
                _lines.append(f"{_prefix} {_e}")
            print("\n".join(_lines))
    except Exception as _e:
        print(f"[WARN] 因子组合加载失败：{_e}")

    # 模型库与模型组槽（slot 模式）加载信息：与 [COMBO] 块形态对齐
    try:
        from bond_quant_agent.tools.model import model_library as _model_lib
        from bond_quant_agent.tools.model import model_group_store as _mg_store

        _models = _model_lib.list_library()
        _groups = _mg_store.list_groups()
        _mg_slots = _mg_store.list_slots()
        _group_by_id = {
            g.get("group_id"): (g.get("name") or "未命名", len(g.get("roster", [])))
            for g in _groups
        }
        if not _models and not _groups:
            print("[MGROUP] 模型组：无（模型库为空且未创建任何模型组）")
        else:
            _lines = [
                f"[MGROUP] 模型库 {len(_models)} 个模型，模型组 {len(_groups)} 个，槽绑定如下："
            ]
            _entries = [
                f"{slot.ljust(28)}→ {gid or '未绑定（ML 工作流将报错提示）'}"
                + (
                    f"（{_group_by_id[gid][0]} · {_group_by_id[gid][1]}模型）"
                    if gid in _group_by_id
                    else ""
                )
                for slot, gid in (_mg_slots or {}).items()
            ]
            _bound = {gid for gid in (_mg_slots or {}).values() if gid}
            _free = [
                f"{gid}（{_name} · {_n}模型）"
                for gid, (_name, _n) in _group_by_id.items()
                if gid not in _bound
            ]
            if _free:
                _entries.append("未入槽：" + "、".join(_free))
            for i, _e in enumerate(_entries):
                _prefix = "  └─" if i == len(_entries) - 1 else "  ├─"
                _lines.append(f"{_prefix} {_e}")
            print("\n".join(_lines))
    except Exception as _e:
        print(f"[WARN] 模型组加载失败：{_e}")

    # 工作流工具封装（注意：config 参数需要 recursion_limit 等，这里用闭包捕获）
    recursion_limit = config.recursion_limit
    import uuid
    thread_id = str(uuid.uuid4())

    # init_workflow_tools 需要 config 字典
    workflow_config = {
        "recursion_limit": recursion_limit,
        "configurable": {"thread_id": thread_id},
    }

    workflow_tools = init_workflow_tools(
        fa_graph=fa_graph,
        ta_graph=ta_graph,
        fta_graph=fta_graph,
        ia_graph=ia_graph,
        fia_graph=fia_graph,
        combo_graph=combo_graph,
        config=workflow_config,
        session_store=session_store,
        ml_graph=ml_graph,
    )

    # 工作流工具注册到统一 registry
    for wt in workflow_tools:
        registry.register_native(wt)

    INIT_INFO["wf_tools"] = len(workflow_tools)
    return (ta_graph, fa_graph, fta_graph, ia_graph, fia_graph,
            combo_graph, ml_graph, workflow_tools, node_factory)


def init_planning(llm=None, system_prompt: str = "", cognitive_directory: str = ""):
    """初始化大脑层·规划分区

    规划分区是大脑层的三个子分区之一（不再是独立层级）。
    职责：任务分解 + 步骤排序 + ReAct/CoT/ToT 策略选择；是否激活由大脑层判定。

    Planner 作为前置规划器，在 Agent.chat_stream 的 ReAct invoke 前调用。
    简单任务跳过规划，复杂任务注入规划提示词；规划器只产出步骤，不绑定工具。

    Args:
        llm: LLM 实例（可选，预留用于未来需要显式 LLM 规划的扩展）
        system_prompt: 主系统提示词（与 ReAct 一致，含行为准则+记忆块），同脑注入
        cognitive_directory: 认知目录文本（工作层/数据库/因子库/知识库四入口），
            规划器据此写计划；规划器不绑定工具

    Returns:
        Planner 实例
    """
    from bond_quant_agent.planning import Planner
    planner = Planner(llm=llm, system_prompt=system_prompt, cognitive_directory=cognitive_directory)
    # 规划分区就绪信息由 CLI 末尾「四层架构就绪速览」②统一展示，此处不再重复打印
    return planner
