# -*- coding: utf-8 -*-
"""
报告保存工具（LangChain 原生 @tool 版本）

StateGraph 标准流程单元生成报告后存入 state["report"]，不自动保存。
用户显式指令（如“保存”）触发时，LLM 调用此工具完成落盘。

v3.0.0：迁移为 LangChain 原生 @tool，替代旧版 ReportWriterTool（BaseTool 继承）。
2026-09-11：落盘成功后联动写入历史分析记录（FactMemory/analysis_history.json），
修复"报告归档 ≠ 历史分析记录"断链——此前 query_analysis_history 永远为空，
根因是归档链与历史记录链互不相通且 FactMemory 无任何生产写入方。
"""

import re
import time
from pathlib import Path

from langchain_core.tools import tool
from pydantic import Field


# ── 报告类型归一化（2026-09-11 命名规范）─────────────────────────────
# 标准类型 6 类（对齐 4 个分析工作流 + 2 个建模工作流）：
#   日度技术分析 / 日内走势分析 / 期货技术分析 / 因子分析 / 模型训练报告 / 模型调优报告
# LLM 传入的历史变体一律映射到标准名；频率信息不入文件名（报告首行可见）。
_REPORT_TYPE_ALIAS = {
    # → 日度技术分析（技术分析工作流，含早期"多周期"叫法）
    "日度技术分析": "日度技术分析",
    "日度技术分析报告": "日度技术分析",
    "多周期技术分析": "日度技术分析",
    "技术分析": "日度技术分析",
    # → 日内走势分析（日内工作流）
    "日内走势分析": "日内走势分析",
    "日内分析": "日内走势分析",
    # → 期货技术分析（期货工作流）
    "期货技术分析": "期货技术分析",
    # → 因子分析（因子分析工作流，频率变体统一收敛）
    "因子分析": "因子分析",
    "因子分析报告": "因子分析",
    "因子分析评估报告": "因子分析",
    "日线因子分析": "因子分析",
    "30分钟因子分析": "因子分析",
    "60分钟因子分析": "因子分析",
    "60分钟K线因子分析": "因子分析",
    "三周期量化因子分析": "因子分析",
    # → 建模报告
    "模型训练报告": "模型训练报告",
    "模型训练": "模型训练报告",
    "训练报告": "模型训练报告",
    "模型调优报告": "模型调优报告",
    "模型调优": "模型调优报告",
    "调优报告": "模型调优报告",
    "超参数调优报告": "模型调优报告",
}

# 国债期货主力代码前缀（TL 超长 / T 长 / TF 中 / TS 短）
_FUTURE_CODE_RE = re.compile(r"^(TL|T|TF|TS)\d{3,4}$")

# 报告落盘分区（按工作流产出划分存储区）：
#   分析类报告 → Database/reports/{类型}/{代码}/
#   模型类报告 → Database/models/reports/{类型}/{代码}/
#   因子分析报告 → 不单独落盘，随分析快照归档于 Database/factor_analysis/（manage_analysis_data）
_ANALYSIS_REPORT_TYPES = {"日度技术分析", "日内走势分析", "期货技术分析"}
_MODEL_REPORT_TYPES = {"模型训练报告", "模型调优报告"}


def _normalize_report_type(bond_code: str, report_type: str) -> str:
    """报告类型归一化：别名映射 + 期货代码判定 + 标准名子串兜底

    未知类型保留原文（不阻塞保存，仅文件名不规范）。
    """
    rt = (report_type or "").strip()
    if not rt:
        return "技术分析报告"
    # 期货代码 + 未点名日内 → 期货技术分析（如 TL2609 + "技术分析"）
    if _FUTURE_CODE_RE.match(bond_code) and "日内" not in rt:
        return "期货技术分析"
    if rt in _REPORT_TYPE_ALIAS:
        return _REPORT_TYPE_ALIAS[rt]
    # 子串兜底：非标变体中嵌入标准名（如 "2600002_日内走势分析"）→ 按最长标准名映射
    best_key, best_val = "", ""
    for k, v in _REPORT_TYPE_ALIAS.items():
        if k in rt and len(k) > len(best_key):
            best_key, best_val = k, v
    if best_key:
        return best_val
    return rt  # 未知类型保留原文


def _extract_conclusion(content: str, max_chars: int = 220) -> str:
    """从报告全文抽取「核心结论」段落摘要（供历史分析记录使用）

    定位包含「核心结论」的标题行（行宽 ≤30 字符，避免误匹配正文引用），
    收集其后至下一章节标题/分隔线前的文本；未命中时回退为全文开头截断。
    """
    lines = content.splitlines()
    start = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if "核心结论" in stripped and len(stripped) <= 30:
            start = i + 1
            break
    if start is None:
        body = content.strip()
        return (body[:max_chars] + "…") if len(body) > max_chars else body
    collected = []
    for line in lines[start:]:
        s = line.strip()
        if not s:
            if collected:
                break
            continue
        if re.match(r"^(---|─+|\d+\.\d+\s|[一二三四五六七八九十]+、|【)", s):
            break
        collected.append(s)
        if sum(len(c) for c in collected) > max_chars:
            break
    text = "".join(collected) if collected else content.strip()
    return (text[:max_chars] + "…") if len(text) > max_chars else text


def _record_history(bond_code: str, report_type: str, content: str,
                    file_name: str, file_path: Path) -> str:
    """联动写入历史分析记录（幂等：按 source_file 判重）

    Returns:
        状态说明文本（"历史分析记录已联动写入" / "已存在（幂等跳过）" /
        "联动写入失败：<原因>"）
    """
    try:
        from bond_quant_agent.tools.infra.memory_manager import FactMemory
        fm = FactMemory()
        for r in fm.list_all():
            if (r.get("metadata") or {}).get("source_file") == file_name:
                return "历史分析记录已存在（幂等跳过）"
        mtime = time.strftime(
            "%Y-%m-%d %H:%M:%S", time.localtime(file_path.stat().st_mtime)
        )
        rel_path = file_path.relative_to(file_path.parents[2])  # 报告库根之下
        meta = {
            "source_file": file_name,
            "report_path": str(file_path),
            "relative_path": str(rel_path).replace("\\", "/"),
        }
        fm.add(
            bond_code=bond_code,
            analysis_type=report_type,
            conclusion=_extract_conclusion(content),
            metadata=meta,
            timestamp=mtime,
        )
        return "历史分析记录已联动写入"
    except Exception as e:  # 软联动：写失败不阻塞报告保存
        return f"⚠️ 历史分析记录联动写入失败：{e}"


@tool
def save_report(
    content: str = Field(description="报告的完整 Markdown 文本内容。"),
    bond_code: str = Field(description="债券代码（纯数字或国债期货主力代码，不含交易所后缀），例如 2600002、260205、TL2609。"),
    report_type: str = Field(
        description="报告类型，标准枚举：日度技术分析 / 日内走势分析 / 期货技术分析 / 因子分析 / "
        "模型训练报告 / 模型调优报告。历史变体名（如'多周期技术分析''日线因子分析'）会自动归一到标准名。"
    ),
    date: str = Field(description="报告日期，格式 YYYYMMDD，例如 20260624。"),
    frequency: str = Field(
        description="（已废弃·保留兼容）原因子分析周期字段。因子分析报告已改为随分析快照归档，"
        "不再经本工具落盘，该参数现被忽略。",
        default=None,
    ),
) -> str:
    """保存报告到文件。用户显式指令触发保存，StateGraph 标准流程单元不自动保存。

    命名规范（2026-09-28 按工作流产出分区·类型/代码两级子目录）：
    - 分析类（日度技术分析 / 日内走势分析 / 期货技术分析）：
      存储路径 = Database/reports/{报告类型}/{债券代码}/{报告类型}_{债券代码}_{YYYYMMDD}.md
    - 模型类（模型训练报告 / 模型调优报告）：
      存储路径 = Database/models/reports/{报告类型}/{债券代码}/{报告类型}_{债券代码}_{YYYYMMDD}.md
    - 因子分析：不单独落盘，随分析快照归档于 Database/factor_analysis/（走 manage_analysis_data）
    类型自动归一化（历史变体收敛）；同券同类型同日期已存在时自动追加 _HHMM 后缀避让；
    落盘后联动写入历史分析记录（query_analysis_history 可查）。
    """
    if not content:
        return "执行失败：content 参数不能为空"
    if not bond_code:
        return "执行失败：bond_code 参数不能为空"

    # 类型归一化（别名/期货代码/子串兜底）
    rtype = _normalize_report_type(bond_code, report_type)
    code = bond_code.split(".")[0]

    # 因子分析报告：随快照归档，本工具不落盘（避免与快照目录双写）
    if rtype == "因子分析":
        return (
            "执行失败：因子分析报告不通过本工具落盘。\n"
            "因子分析报告随分析快照归档，请按工作流指引操作：\n"
            "① 用户确认后调用 `save_analysis_snapshot(...)` 保存快照（返回 analysis_id）；\n"
            "② 再调用 `manage_analysis_data(action='save_report', analysis_id=..., report=报告全文, "
            "data_summary=数据摘要)` 将报告写入 `Database/factor_analysis/` 快照目录。"
        )

    # 定位报告库根目录 + 类型/代码两级子目录
    project_root = Path(__file__).parent.parent.parent.parent
    if rtype in _MODEL_REPORT_TYPES:
        reports_root = project_root / "Database" / "models" / "reports"
    else:  # 分析类（含未知类型的兜底）
        reports_root = project_root / "Database" / "reports"
    reports_dir = reports_root / rtype / code
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 文件名：{类型}_{代码}_{日期}.md（类型在前）
    stem = f"{rtype}_{code}_{date}"
    file_name = f"{stem}.md"
    file_path = reports_dir / file_name

    # 同日撞名避让：已存在 → 追加 _HHMM（再撞递增序号），不覆盖旧报告
    if file_path.exists():
        stamp = time.strftime("%H%M")
        file_name = f"{stem}_{stamp}.md"
        file_path = reports_dir / file_name
        seq = 1
        while file_path.exists():
            seq += 1
            file_name = f"{stem}_{stamp}_{seq}.md"
            file_path = reports_dir / file_name

    try:
        file_path.write_text(content, encoding="utf-8")
        file_size_kb = round(file_path.stat().st_size / 1024, 2)
        history_note = _record_history(code, rtype, content, file_name, file_path)
        normalized_note = "" if rtype == report_type.strip() else f"（类型已归一：{report_type.strip()} → {rtype}）"
        return (
            f"执行成功：报告已保存\n\n"
            f"文件路径：{file_path}\n"
            f"文件名：{file_name}{normalized_note}\n"
            f"文件大小：{file_size_kb} KB\n"
            f"字符数：{len(content)}\n"
            f"{history_note}"
        )
    except Exception as e:
        return f"执行失败：保存报告失败：{e}"


save_report.metadata = {"category": "output", "tags": ["file", "report", "write"]}
