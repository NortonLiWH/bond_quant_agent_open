# -*- coding: utf-8 -*-
"""
量化因子分析结果库四维查询工具（LangChain 原生 @tool，方案B v1.2·D11/D12）

对 Database/factor_analysis/ 快照库按「标的×周期×组合×时间」四维任意筛选组合查询：
- 清单模式（detail=False）：每份快照一行摘要（id/四维/样本量/冠军因子/含报告标记）
- 明细模式（detail=True） ：每份快照渲染 |IC| Top20 + 总数行（上下文保护，D3 口径）

设计要点：
- 只读工具，与 manage_analysis_data（运维：get/delete/save_report）职责分离
- 查询不依赖 factor_memory 索引：扫快照库 meta.json 自描述过滤，未登记索引的快照同样可查
- 分工边界（v1.3 名录制）：factor_memory(query) 只出名录（导航）；翻书（快照明细）统一走本工具
"""

from pathlib import Path
from typing import Optional

from langchain_core.tools import tool
from pydantic import Field

from bond_quant_agent.tools.factor import analysis_data_store as ads


@tool
def query_analysis_data(
    bond_code: Optional[str] = Field(default=None, description="（筛选）标的维度：债券/期货代码，如 260205。不传=不限"),
    frequency: Optional[str] = Field(default=None, description="（筛选）周期维度：5min/30min/60min/daily。不传=不限"),
    combo_id: Optional[str] = Field(default=None, description="（筛选）组合维度：因子组合 ID，如 combo_20260826_003。不传=不限"),
    start_time: Optional[str] = Field(default=None, description="（筛选）时间维度·起：'YYYY-MM-DD HH:MM:SS'。不传=不限"),
    end_time: Optional[str] = Field(default=None, description="（筛选）时间维度·止：'YYYY-MM-DD HH:MM:SS'。不传=不限"),
    detail: bool = Field(default=False, description="False=清单模式（每份快照一行摘要）；True=明细模式（每份快照 IC Top20+总数行）"),
    limit: int = Field(default=20, description="最多返回的快照份数（按创建时间降序截断），默认20"),
) -> str:
    """查询量化因子分析结果库（快照库）：按「标的/周期/组合/时间」四维任意筛选与组合。

    返回历史分析快照清单或明细。四个筛选维度全部可选，任选 1~4 个组合过滤；
    全部不传返回最近的快照（封顶 limit，按时间降序）。
    使用场景：浏览结果库、跨标的/跨周期/跨组合取证对比、查某天的分析档案。
    注意：因子结论概览（最新结论/组合走势梗概）请用 factor_memory(query) 查名录；
    需要因子级 IC 排名/跨期数字对比时用本工具翻书（detail=True）。
    取报告全文用 manage_analysis_data(action='get')。
    """
    # 防御性规范化（直调 .func() 时 pydantic 默认值不注入，可选参数可能传入 FieldInfo）
    detail = detail if isinstance(detail, bool) else False
    limit = limit if isinstance(limit, int) else 20
    bond_code = bond_code if isinstance(bond_code, str) else None
    if bond_code:
        bond_code = bond_code.split(".")[0]  # 快照目录按裸代码存储，剥交易所后缀保持查询口径一致
    frequency = frequency if isinstance(frequency, str) else None
    combo_id = combo_id if isinstance(combo_id, str) else None
    start_time = start_time if isinstance(start_time, str) else None
    end_time = end_time if isinstance(end_time, str) else None
    try:
        items = ads.query_snapshots(
            bond_code=(bond_code or None),
            frequency=(frequency or None),
            combo_id=(combo_id or None),
            start_time=(start_time or None),
            end_time=(end_time or None),
            limit=limit,
        )
    except Exception as e:
        return f"执行失败：{type(e).__name__}: {e}"

    if not items:
        return (
            "执行成功：因子分析结果库中无命中快照（当前筛选条件："
            f"标的={bond_code or '不限'} 周期={frequency or '不限'} "
            f"组合={combo_id or '不限'} 时间=[{start_time or '不限'} ~ {end_time or '不限'}]）。"
            "运行 run_factor_analysis 后会自动归档分析快照。"
        )

    if not detail:
        return _render_list(items)
    return _render_detail(items, combo_id)


def _champion_of(item: dict) -> str:
    """从快照 ic_metrics.json 取冠军因子（保存时已按 |IC| 降序，取第一个）"""
    ic_file = Path(item.get("path", "")) / "ic_metrics.json"
    if not ic_file.exists():
        return ""
    try:
        import json
        ic = json.loads(ic_file.read_text(encoding="utf-8"))
        evals = ic.get("evaluations") or []
        if evals:
            first = evals[0]
            icv = first.get("ic")
            ic_txt = f"{icv:+.4f}" if isinstance(icv, (int, float)) else "N/A"
            return f"{first.get('name', '')}(IC={ic_txt})"
    except (json.JSONDecodeError, OSError):
        pass
    return ""


def _has_report(item: dict) -> bool:
    """快照是否已归档报告文字（v1.2 save_report 补写）"""
    return (Path(item.get("path", "")) / "report.md").exists()


def _render_list(items: list) -> str:
    lines = [f"执行成功：📁 因子分析结果库命中 {len(items)} 份快照（时间降序）："]
    for it in items:
        champ = _champion_of(it)
        flag = " 📄含归档报告" if _has_report(it) else ""
        champ_txt = f" 冠军={champ}" if champ else ""
        lines.append(
            f"  {it['analysis_id']}【{it['bond_code']} {it['frequency']}】"
            f"combo={it.get('combo_id')} 样本={it.get('sample_size')}"
            f"{champ_txt} 创建={it.get('created_at')}{flag}"
        )
    lines.append("ℹ️ 需要某份快照的因子级 IC 明细请带筛选条件传 detail=True；取报告全文用 manage_analysis_data(get)。")
    return "\n".join(lines)


def _render_detail(items: list, combo_filter: Optional[str]) -> str:
    # 按（标的,周期）分组批量读明细（复用数据层 get_metric_series，combo 一致性校验随之生效）
    groups: dict = {}
    order: list = []
    for it in items:
        gk = (it["bond_code"], it["frequency"])
        if gk not in groups:
            groups[gk] = []
            order.append(gk)
        groups[gk].append(it["analysis_id"])

    series_map: dict = {}
    for bc, freq in order:
        ids = groups[(bc, freq)]
        try:
            series = ads.get_metric_series(bc, freq, combo_filter, ids, limit=len(ids))
        except Exception:
            series = []
        for s in series:
            series_map[s["analysis_id"]] = s

    lines = [f"执行成功：📖 因子分析结果库明细（{len(items)} 份，每份 |IC| Top20）："]
    for it in items:
        aid = it["analysis_id"]
        flag = " 📄含归档报告(取全文用 manage get)" if _has_report(it) else ""
        lines.append(
            f"━━━ {aid}【{it['bond_code']} {it['frequency']}】combo={it.get('combo_id')}"
            f" 样本={it.get('sample_size')} 创建={it.get('created_at')}{flag}"
        )
        s = series_map.get(aid)
        if not s:
            lines.append("  （快照明细缺失/已归档/combo 不一致，跳过）")
            continue
        by_name = s.get("evaluations_by_name", {})
        ranked = sorted(by_name.items(), key=lambda kv: abs(kv[1].get("ic") or 0), reverse=True)
        top = ranked[:20]
        for i, (name, ev) in enumerate(top, 1):
            icv = ev.get("ic")
            ic_txt = f"{icv:+.4f}" if isinstance(icv, (int, float)) else "N/A"
            rating = ev.get("rating") or ""
            lines.append(f"  {i:>2}. {name:<18} IC={ic_txt}  {rating}")
        hidden = len(ranked) - len(top)
        if hidden > 0:
            lines.append(f"  （另有 {hidden} 个因子未列出，完整清单见快照 {aid}）")
    return "\n".join(lines)


query_analysis_data.metadata = {"category": "factor", "tags": ["analysis", "persistence", "query"]}
