# -*- coding: utf-8 -*-
"""
因子分析数据管理工具（LangChain 原生 @tool 版本）

管理 Database/factor_analysis/ 目录下的因子分析数据（纯文件操作，不依赖 SessionStore）：
- list   ：按 combo_id / bond_code 列出历史分析数据
- get    ：获取单次分析数据明细（meta + IC 摘要 + 因子表摘要 + 相关矩阵摘要）
- delete ：删除单次历史分析数据

设计原则（见《因子生命周期流程升级指引》v4.0）：
- 因子评价指标（ic_metrics）按组合分槽沉淀到 factor_memory，此处是"分析快照"归档；
- correlation_matrix.csv 是组合层"球队数据"，随分析数据存留。
"""

import json
from pathlib import Path
from typing import Optional

import pandas as pd
from langchain_core.tools import tool
from pydantic import Field

from bond_quant_agent.tools.factor import analysis_data_store as ads


@tool
def manage_analysis_data(
    action: str = Field(description="操作类型：list / get / delete / save_report"),
    combo_id: Optional[str] = Field(default=None, description="（list 时用）按组合 ID 过滤"),
    bond_code: Optional[str] = Field(default=None, description="（list 时用）按债券代码过滤"),
    analysis_id: Optional[str] = Field(default=None, description="（get/delete/save_report 时用）分析数据 ID"),
    report: Optional[str] = Field(default=None, description="（save_report 时用）报告全文文本，写入快照 report.md"),
    data_summary: Optional[str] = Field(default=None, description="（save_report 时用）数据底稿文本，写入快照 data_summary.md"),
) -> str:
    """管理因子分析数据：列出 / 查看 / 删除 / 归档报告。

    使用场景：查询某组合在某债券上的历史因子分析结果、清理过期分析数据，
    或经用户同意后将因子分析报告正文与数据底稿归档到对应快照（方案B v1.2·D10）。
    list 返回分析快照清单；get 返回单次快照的 IC 评估与因子表摘要（含已归档报告全文提取）；
    delete 软删除单次快照（移入 _archived/，可恢复）；save_report 补写报告文字到快照。
    注意：save_report 必须先经用户明确同意才可调用（提示词硬约束）。
    数据落在 Database/factor_analysis/ 目录。
    """
    action = action.strip()
    try:
        if action == "list":
            if bond_code:
                bond_code = bond_code.split(".")[0]  # 快照目录按裸代码存储，剥交易所后缀保持查询口径一致
            items = ads.list_analysis_data(combo_id=combo_id, bond_code=bond_code)
            if not items:
                return "执行成功：暂无因子分析数据。运行 run_factor_analysis 后会自动归档分析快照。"
            lines = [f"  分析 {it['analysis_id']}【{it['bond_code']} {it['frequency']}】"
                     f"combo={it.get('combo_id')} 样本={it.get('sample_size')} 创建={it.get('created_at')}"
                     for it in items]
            return f"执行成功：📁 因子分析数据清单（{len(items)} 条）：\n" + "\n".join(lines)

        elif action == "get":
            if not analysis_id:
                return "执行失败：get 需要提供 analysis_id"
            entry = ads.get_analysis_data(analysis_id)
            if entry is None:
                return f"执行失败：分析数据不存在：{analysis_id}"
            return _render_detail(entry)

        elif action == "delete":
            if not analysis_id:
                return "执行失败：delete 需要提供 analysis_id"
            # 方案B·软删除（D8）：快照移入 _archived/（物理文件保留，可恢复），
            # 并联动摘除索引条目——防悬空引用（读路径踩空）
            ok = ads.archive_snapshot(analysis_id)
            if not ok:
                return f"执行失败：分析数据不存在：{analysis_id}"
            from bond_quant_agent.tools.factor import factor_memory_native as _fmn
            removed = _fmn.remove_index_entry(analysis_id)
            removed_perf = _fmn.remove_factor_perf_by_analysis(analysis_id)  # 分层存档：因子层条目联动摘除
            tail = "，索引条目已同步摘除" if removed else "（该快照未登记索引，无需摘条）"
            if removed_perf:
                tail += f"，因子层档案已同步摘除 {removed_perf} 条"
            return f"执行成功：✅ 分析数据 {analysis_id} 已归档至 _archived/{tail}"

        elif action == "save_report":
            # 方案B v1.2·D10：报告正文+数据底稿经用户同意后补存入快照（不动四件套）
            if not analysis_id:
                return "执行失败：save_report 需要提供 analysis_id（本次分析的快照 ID，见 run_factor_analysis 返回头）"
            if not report or not report.strip():
                return "执行失败：save_report 需要提供 report（报告全文）"
            ok = ads.save_report_text(
                analysis_id,
                report.strip(),
                (data_summary or "").strip(),
            )
            if not ok:
                return f"执行失败：分析数据不存在或写入失败：{analysis_id}"
            return f"执行成功：✅ 报告正文与数据底稿已归档到快照 {analysis_id}（report.md + data_summary.md）"

        else:
            return f"执行失败：未知 action：{action}，仅支持 list / get / delete / save_report"
    except Exception as e:
        return f"执行失败：{type(e).__name__}: {e}"


def _render_detail(entry: dict) -> str:
    """渲染单条分析数据明细"""
    lines = [
        f"执行成功：📌 分析数据详情 {entry['analysis_id']}",
        f"  债券：{entry['bond_code']}  {entry['frequency']}",
        f"  组合：{entry.get('combo_id')}  |  价格：{entry.get('price_type')}",
        f"  样本量：{entry.get('sample_size')}  |  创建：{entry.get('created_at')}",
        f"  文件：{', '.join(k for k, v in entry.get('files', {}).items() if v)}",
    ]
    # IC 摘要
    ic_dir = Path(entry["path"]) / "ic_metrics.json"
    if ic_dir.exists():
        try:
            ic = json.loads(ic_dir.read_text(encoding="utf-8"))
            evals = ic.get("evaluations", [])
            if evals:
                top = evals[:5]
                lines.append(f"  IC Top5：")
                for e in top:
                    lines.append(f"    {e.get('name')} IC={e.get('ic'):+.4f} {e.get('rating','')}")
        except (json.JSONDecodeError, OSError):
            pass
    # 相关矩阵摘要
    corr_file = Path(entry["path"]) / "correlation_matrix.csv"
    if corr_file.exists():
        try:
            corr_df = pd.read_csv(corr_file, index_col=0)
            lines.append(f"  相关性矩阵：{corr_df.shape[0]}×{corr_df.shape[1]} 因子")
        except Exception:
            pass
    return "\n".join(lines)


manage_analysis_data.metadata = {"category": "factor", "tags": ["analysis", "persistence", "query"]}