# -*- coding: utf-8 -*-
"""
组合因子工作流（slot 模式·建组合名单）

轻量 StateGraph：从「因子库」或「显式因子名清单」生成一个因子组合（只建名单）。
本工作流不拉取 K线、不算因子值、不评 IC、不绑定工作流槽——是否绑定由外层按需用
factor_lifecycle 决定。

硬性约束（2026-09-04）：组合的保存（落库）必须先征得用户同意。confirm_save=False
（默认）时只解析名单并返回预览，不写 factor_combinations.json；用户同意后由工具携带
confirm_save=True 重新调用，本工作流才落库产出 combo_id。

节点（自包含，不占用分析类 8/9 节点，也不复用 fetch_kline/clean_data/compute_factors）：
START → resolve_input → enumerate_factors → create_combo → assemble_context → END
每个节点后挂 NodeFactory.check_error 条件路由：成功→下一节点；失败→END。
"""

from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from bond_quant_agent.workflows.nodes import NodeFactory


class FactorComboState(TypedDict):
    """组合因子工作流共享状态（独立于分析类的 AnalysisState）"""

    library: str                # 因子库名（如 alpha158/native），可选
    factor_names_spec: str      # 显式因子名清单（逗号分隔），可选
    name: str                   # 组合名称，可选（缺省自动生成）
    description: str            # 组合说明，可选
    confirm_save: bool          # 用户确认保存标记（False=仅预览不落库，硬性约束）
    factor_names: List[str]     # 解析后的最终因子名列表（enumerate_factors 填充）
    saved: bool                 # 是否已落库（create_combo 填充）
    combo_id: str               # 创建后的组合 ID（create_combo 填充，预览模式为空）
    combo_result: Dict[str, Any]  # create_combo 返回的组合字典
    resolved_summary: str       # 解析摘要（enumerate_factors 填充）
    skipped: List[str]          # 被跳过的无效因子名（enumerate_factors 填充）
    report: str                 # 组装完成的结果文本（assemble_context 填充）
    error: Optional[str]        # 错误信息（非 None 时工作流提前终止）


def _resolve_input(state: dict) -> dict:
    """节点1：校验输入。要求 library 或 factor_names_spec 至少其一"""
    library = (state.get("library") or "").strip()
    factor_names_spec = (state.get("factor_names_spec") or "").strip()
    if not library and not factor_names_spec:
        return {
            "error": (
                "缺少因子来源：请提供 library（因子库名，如 alpha158，代表该库全部因子）"
                "或 factor_names（显式因子名清单，逗号分隔）。"
            )
        }
    return {"error": None}


def _enumerate_factors(state: dict) -> dict:
    """节点2：把输入展开为最终因子名列表（库展开 + 显式名合并去重 + 校验）"""
    from Factorsbase.factors import discover_factors
    from Factorsbase.factors.registry import get_registry

    registry = get_registry()
    if not registry.list_factor_names():
        # 新进程/新会话中 registry 可能尚未发现因子；组合因子工作流不经过
        # factor_pool.compute，因此必须在这里主动发现一次，避免库/名单全空。
        discover_factors()
    library = (state.get("library") or "").strip()
    factor_names_spec = (state.get("factor_names_spec") or "").strip()

    names: List[str] = []
    skipped: List[str] = []
    summary_lines: List[str] = []

    if library:
        lib_factors = registry.get_by_library(library)
        if not lib_factors:
            libs = "、".join(registry.list_libraries()) or "（空）"
            return {"error": f"因子库 '{library}' 不存在或无因子，可用因子库：{libs}"}
        names = [f.get_meta().name for f in lib_factors]
        summary_lines.append(f"因子库「{library}」：{len(names)} 个因子")

    if factor_names_spec:
        for raw in factor_names_spec.split(","):
            n = raw.strip()
            if not n:
                continue
            if n in names:
                continue
            if registry.get_factor(n) is None:
                skipped.append(n)
            else:
                names.append(n)
        if names or not library:
            summary_lines.append(f"显式因子名清单：{len(factor_names_spec.split(','))} 个（有效「{len(names)}」）")

    if skipped:
        summary_lines.append(f"无效已跳过：{len(skipped)} 个（{', '.join(skipped[:10])}）")

    # 去重保序
    seen: set = set()
    unique_names: List[str] = []
    for n in names:
        if n not in seen:
            seen.add(n)
            unique_names.append(n)

    if not unique_names:
        return {"error": "无可创建组合的因子：解析后因子名为空（因子名可能全部无效）"}

    return {
        "factor_names": unique_names,
        "skipped": skipped,
        "resolved_summary": "；".join(summary_lines),
        "error": None,
    }


def _create_combo(state: dict) -> dict:
    """节点3：建组合。confirm_save=False 时仅预览不落库（硬性约束：保存须用户确认）"""
    name = (state.get("name") or "").strip()
    description = (state.get("description") or "").strip()
    library = (state.get("library") or "").strip()
    if not name:
        name = f"{library or '自定义'}_全量组合"

    # 硬性约束：未经用户确认（confirm_save=True）禁止写入 factor_combinations.json
    if not state.get("confirm_save"):
        return {"combo_id": "", "combo_result": {}, "saved": False, "error": None}

    from bond_quant_agent.tools.factor import factor_combo_store as _cs

    combo = _cs.create_combo(
        name=name,
        description=description,
        factor_names=list(state.get("factor_names") or []),
    )
    return {"combo_id": combo["combo_id"], "combo_result": combo, "saved": True, "error": None}


def _assemble_context(state: dict) -> dict:
    """节点4：组装结果文本。确认模式汇报落库结果；预览模式输出组合预览+保存询问指引"""
    combo_id = state.get("combo_id") or ""
    num = len(state.get("factor_names") or [])
    library = (state.get("library") or "").strip()
    name = (state.get("name") or "").strip()
    skipped = state.get("skipped") or []
    resolved_summary = state.get("resolved_summary") or ""
    confirm_save = bool(state.get("confirm_save"))

    if not combo_id and confirm_save:
        return {"error": "组合保存失败：confirm_save=True 但未生成 combo_id"}

    if not combo_id:
        # 预览模式（未落库）：把预览交给外层 LLM 转达用户，并要求先询问再保存
        preview_name = name or f"{library or '自定义'}_全量组合"
        lines = [
            f"📋 组合预览已生成（尚未保存）。",
            f"拟保存组合：{preview_name}",
            f"组合内因子数量：{num} 个",
            f"因子来源：{library or '显式清单'}",
            f"解析明细：{resolved_summary}",
        ]
        if skipped:
            lines.append(f"无效因子跳过 {len(skipped)} 个，未计入组合。")
        lines.append(
            "⚠️ 硬性约束：因子组合的保存必须先征得用户同意。请向用户展示以上预览并询问是否保存；"
            "用户明确同意后，携带 confirm_save=True 重新调用本工具完成落库。"
        )
        return {"report": "\n".join(lines), "error": None}

    lines = [
        f"✅ 组合因子工作流执行完成。",
        f"已创建因子组合：{combo_id}（{name or '未命名'}）",
        f"组合内因子数量：{num} 个",
        f"因子来源：{library or '显式清单'}",
        f"解析明细：{resolved_summary}",
    ]
    if skipped:
        lines.append(f"无效因子跳过 {len(skipped)} 个，未计入组合。")
    lines.append(f"组合已落库到 data/factors/factor_combinations.json。")
    lines.append(
        f"如需供某个工作流（如 technical_analysis）消费，可继续用 factor_lifecycle 将对应槽绑定到本组合。"
    )
    report = "\n".join(lines)
    return {"report": report, "error": None}


def build_factor_combo_graph() -> StateGraph:
    """构建组合因子 StateGraph（线性 4 节点 + check_error 路由）

    节点：resolve_input → enumerate_factors → create_combo → assemble_context

    Returns:
        编译后的 StateGraph
    """
    graph = StateGraph(FactorComboState)
    graph.add_node("resolve_input", _resolve_input)
    graph.add_node("enumerate_factors", _enumerate_factors)
    graph.add_node("create_combo", _create_combo)
    graph.add_node("assemble_context", _assemble_context)

    graph.add_conditional_edges(
        "resolve_input",
        NodeFactory.check_error,
        {"continue": "enumerate_factors", "error": END},
    )
    graph.add_conditional_edges(
        "enumerate_factors",
        NodeFactory.check_error,
        {"continue": "create_combo", "error": END},
    )
    graph.add_conditional_edges(
        "create_combo",
        NodeFactory.check_error,
        {"continue": "assemble_context", "error": END},
    )
    graph.add_conditional_edges(
        "assemble_context",
        NodeFactory.check_error,
        {"continue": END, "error": END},
    )

    graph.add_edge(START, "resolve_input")
    return graph.compile()


def prepare_factor_combo_state(
    library: str = None,
    factor_names: str = None,
    name: str = None,
    description: str = None,
    confirm_save: bool = False,
) -> dict:
    """准备组合因子 StateGraph 的初始状态

    Args:
        library:        因子库名（如 "alpha158"、"native"）。传入后把该库全部因子并入组合。
        factor_names:   显式因子名清单（逗号分隔，如 "alpha158_KMID,alpha158_RANK30"）。
        name:           组合名称（可选，缺省自动生成）。
        description:    组合说明（可选）。
        confirm_save:   用户确认保存标记（默认 False=仅预览不落库；True=落库，硬性约束）。

    Returns:
        初始 state 字典
    """
    return {
        "library": (library or "").strip(),
        "factor_names_spec": (factor_names or "").strip(),
        "name": (name or "").strip(),
        "description": (description or "").strip(),
        "confirm_save": bool(confirm_save),
        "factor_names": [],
        "saved": False,
        "combo_id": "",
        "combo_result": {},
        "resolved_summary": "",
        "skipped": [],
        "report": "",
        "error": None,
    }