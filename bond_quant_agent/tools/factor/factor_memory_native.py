# -*- coding: utf-8 -*-
"""
数据库·因子记忆工具（LangChain 原生 @tool 版本）

按债券代码+数据频率持久化因子IC评估结论。
LLM 在做因子分析前查询历史结论，分析后保存新结论（需用户确认）。

v3.0.0：迁移为 LangChain 原生 @tool，替代旧版 FactorMemoryTool（BaseTool 继承）。
"""

import json
import math
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.tools import tool
from pydantic import Field

from bond_quant_agent.tools.factor import analysis_data_store as ads

# 因子记忆属「数据库·因子记忆分区」（2026-11-18：从因子库 Factorsbase/ 迁入）
_MEMORY_DIR = Path(__file__).parent.parent.parent.parent / "Database" / "factor_memory"
# legacy 因子记忆存储路径（旧 v3/v3.5 结构，只读兜底）
_MEMORY_PATH = _MEMORY_DIR / "factor_memory.json"
# 索引存储路径（方案B：快照为明细真源，此处只存 analysis_id 序列 + 摘要行）
_INDEX_PATH = _MEMORY_DIR / "factor_memory_index.json"
# 因子层存储路径（球员表现档案，分层存档升级 2026-09-08：因子→标的→周期→时间）
_FACTOR_PERF_PATH = _MEMORY_DIR / "factor_performance_index.json"

# ---- 名录/索引常量（方案B v1.3·D13/D14）----
_MAX_ENTRIES = 30            # 每槽保留快照上限（超出软删除归档最旧）
_LATEST_RANK_TOP = 15        # 员工通道最新结论段因子排名渲染条数
_FACTOR_PERF_MAX = 30        # 因子层每槽（因子×标的×周期）保留条数上限（对齐快照层）

# SessionStore 注入点：save_analysis_snapshot 读取因子 DataFrame 用
# （subsystems.init_tool_system 调 set_factor_memory_session_store 注入，模式同 csv_writer）
_SESSION_STORE = None

# 频率→中文标签（save_analysis_snapshot 结论语用；与 workflows.constants.FREQ_DESCRIPTION 同义，
# 本地定义避免 tools→workflows 反向依赖）
_FREQ_LABELS = {
    "1min": "1分钟", "5min": "5分钟", "15min": "15分钟", "30min": "30分钟",
    "60min": "60分钟", "daily": "日线", "weekly": "周线", "monthly": "月线",
}

# 频率别名归一化（与 factor_memory 工具 FREQ_ALIAS 同口径）：save_analysis_snapshot 落盘前
# 必须归一到通用频率代码，防 LLM 传中文频率导致快照目录名/analysis_id 非标准化（存了查不回）
_FREQ_ALIAS = {
    "日K": "daily", "日k": "daily", "日线": "daily", "daily": "daily",
    "1min": "1min", "1分钟": "1min",
    "5min": "5min", "5分钟": "5min", "5分": "5min",
    "15min": "15min", "15分钟": "15min", "15分": "15min",
    "30min": "30min", "30分钟": "30min", "30分": "30min", "半小时": "30min",
    "60min": "60min", "60分钟": "60min", "60分": "60min", "小时": "60min",
    "weekly": "weekly", "周线": "weekly",
    "monthly": "monthly", "月线": "monthly",
}


def set_factor_memory_session_store(store) -> None:
    """注入 SessionStore（subsystems.init_tool_system 启动时调用）"""
    global _SESSION_STORE
    _SESSION_STORE = store


# 待保存白名单（2026-09-23）：仅 run_factor_analysis（生产方）本次产出的
# 「📋 待保存分析」清单中的 factor_tag 可落快照。技术分析/日内走势/期货技术分析为
# 消费方（S1/S2/S7 快照写权限为「—」），其报告后的「保存」不得写快照——此白名单
# 从代码层硬拦截 LLM 误调（此前仅靠提示词软约束，已发生误写）。
_ALLOWED_SNAPSHOT_TAGS: set = set()


def register_pending_saves(pending: list) -> None:
    """登记 run_factor_analysis 本次产出的待保存清单（生产方专用）"""
    for item in pending or []:
        tag = (item or {}).get("factor_tag")
        if isinstance(tag, str) and tag.strip():
            _ALLOWED_SNAPSHOT_TAGS.add(tag.strip())


def _load_memory() -> dict:
    if not _MEMORY_PATH.exists():
        return {}
    try:
        with open(_MEMORY_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def _save_memory(data: dict) -> None:
    _MEMORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_MEMORY_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _rating_from_ic(ic: float) -> str:
    abs_ic = abs(ic)
    if abs_ic >= 0.3:
        return "很强"
    if abs_ic >= 0.2:
        return "较强"
    if abs_ic >= 0.1:
        return "一般"
    return "较弱"


@tool
def factor_memory(
    action: str = Field(description="操作类型：query（查询历史结论）或 save（保存新结论）"),
    bond_code: str = Field(description="债券代码，如 260205、2600002（去除交易所后缀）"),
    frequency: str = Field(description="数据频率", examples=["daily", "60min", "30min", "5min"]),
    combo_id: Optional[str] = Field(
        default=None,
        description="（可选）因子组合ID，如 combo_20260825_002；也可传工作流组合槽名"
        "（如 technical_analysis:daily、technical_analysis:30min、factor_analysis），"
        "自动解析为该槽当前绑定的组合（推荐——查询结论与当前工作流消费的组合保持一致）。"
        "按组合分槽存取历史结论，保证新旧对比在同一组合内部进行；缺省用 native（原生因子槽）"
    ),
    combo_name: Optional[str] = Field(default=None, description="（可选，仅 save）该组合的可读名称，用于展示"),
    analysis_id: Optional[str] = Field(
        default=None,
        description="（可选，仅 save）分析快照 ID（analysis_*）。提供时走「索引登记」模式："
        "从快照 meta/ic_metrics 提取摘要，本槽保留最近30期快照序列（支持IC趋势）；"
        "不提供时走 legacy 单条覆盖写入（旧模式，兼容手动保存）"
    ),
    evaluations: Optional[str] = Field(
        default=None,
        description='（仅 save）JSON 格式的因子评估结果列表，每项包含 name/ic/ic_rank/rating 字段。'
        '示例：[{"name":"ema_26","ic":-0.42,"ic_rank":-0.35,"rating":"很强"}]'
    ),
    conclusion: Optional[str] = Field(default=None, description="（仅 save）一句话总结本次因子评估的核心结论，≤50字"),
    price_type: Optional[str] = Field(default=None, description="（仅 save）价格方向：yield（收益率）或 net_price（净价）"),
    sample_size: Optional[str] = Field(default=None, description="（仅 save）本次因子评估的样本数量（K线根数）"),
) -> str:
    """管理数据库·因子记忆：查询或保存某债券在某数据频率、某因子组合下的因子IC评估结论。
    按「债券代码 + 频率 + 组合(combo_id)」分槽，query 与 save 均须用同一 combo_id 配对。
    方案B v1.3 名录制架构：快照=书本（明细真源在 Database/factor_analysis/），本工具=名录（只出卡片），
    翻书（因子级 IC 明细）统一走 query_analysis_data。

    query：返回名录卡片（每张 = 时间+快照ID+冠军因子IC+评估数+样本量+一句话结论）。
    - 传 combo_id：该组合全部卡片（时间降序，连读即走势梗概）；
    - 不传 combo_id：该债券该频率下所有组合各返回最新一张卡。
    结论概览查名录即可；因子级排名/跨期数字对比须用 query_analysis_data(detail=True) 翻书。
    save 两种模式：
    - 带 analysis_id（推荐，工作流自动保存走此路径）：登记名录，快照序列保留最近30期；
    - 不带 analysis_id（手动保存兼容）：legacy 单条覆盖写入旧因子记忆文件。
    严禁未经用户确认就自动调用 save。"""

    bond_code = bond_code.strip()
    frequency = frequency.strip()

    if not bond_code:
        return "执行失败：必须提供 bond_code（债券代码）"
    if not frequency:
        return "执行失败：必须提供 frequency（数据频率）"

    bond_code = bond_code.split(".")[0]

    # 频率别名映射（统一转换为数据库·因子记忆存储键名）
    FREQ_ALIAS = {
        "日K": "daily", "日k": "daily", "日线": "daily", "daily": "daily",
        "60min": "60min", "60分钟": "60min", "60分": "60min", "小时": "60min",
        "30min": "30min", "30分钟": "30min", "30分": "30min", "半小时": "30min",
        "5min": "5min", "5分钟": "5min", "5分": "5min",
    }
    frequency = FREQ_ALIAS.get(frequency, frequency)

    # 防御性规范化（直调 .func() 时 pydantic 默认值不注入，可选参数可能传入 FieldInfo）
    combo_id = combo_id if isinstance(combo_id, str) else None
    combo_name = combo_name if isinstance(combo_name, str) else None
    analysis_id = analysis_id if isinstance(analysis_id, str) else None
    conclusion = conclusion if isinstance(conclusion, str) else None
    price_type = price_type if isinstance(price_type, str) else None
    sample_size = sample_size if isinstance(sample_size, str) else None
    evaluations = evaluations if isinstance(evaluations, str) else None

    memory = _load_memory()

    if action == "query":
        return _query(memory, bond_code, frequency, combo_id)
    elif action == "save":
        if analysis_id and analysis_id.strip():
            return _register_entry(
                bond_code, frequency, combo_id,
                analysis_id.strip(), conclusion, combo_name,
            )
        return _save(memory, bond_code, frequency, combo_id, combo_name, evaluations, conclusion, price_type, sample_size)
    else:
        return f"执行失败：未知 action：{action}，仅支持 query / save"


factor_memory.metadata = {"category": "factor", "tags": ["memory", "persistence"]}


def _combo_key(combo_id: Optional[str]) -> str:
    """组合槽键：combo_id 为空（未绑定组合）时归入 native（原生因子槽）。"""
    if combo_id:
        cid = combo_id.strip()
        if cid:
            return cid
    return "native"


def _resolve_combo_ref(combo_id: Optional[str]) -> Optional[str]:
    """combo_id 支持传工作流组合槽名（如 technical_analysis:daily / technical_analysis:30min）：
    自动解析为该槽当前绑定的 combo_id（按槽调取数据库·因子记忆结论）；非槽名原样返回。
    槽存在但未绑定（值为空）时按未传 combo_id 处理（返回 None，走跨组合浏览）。"""
    if not combo_id or not isinstance(combo_id, str):
        return combo_id
    cid = combo_id.strip()
    try:
        from bond_quant_agent.tools.factor import factor_combo_store as _cs
        bound = _cs.get_slot_binding(cid)  # 非槽名抛 ValueError → 原样返回
        return bound or None
    except ValueError:
        return cid


def _freq_combos(freq_data):
    """将某频率下的存储结构规范化为 (combos: dict[combo_key -> record], latest_combo)。

    新结构：{latest_combo: <key>, combos: {key: record}}；
    旧结构（v3 单记录，顶层即含 factors 的记录）自动迁移为 {"native": 旧记录}，latest=native。
    """
    if isinstance(freq_data, dict):
        combos = freq_data.get("combos")
        if isinstance(combos, dict):
            return combos, freq_data.get("latest_combo")
        if "factors" in freq_data:
            return {"native": freq_data}, "native"
    return {}, None


def _render_catalog_card(bond_code: str, frequency: str, key: str, entry: Dict[str, Any], source: str = "snapshot") -> str:
    """渲染一张名录卡片（四维 + 冠军 + 一句话结论，单行）"""
    if source == "legacy":
        # entry 为 legacy 记录（含 factors/combo_name/updated_at/conclusion）
        factors = entry.get("factors", [])
        champ = factors[0] if factors else {}
        champ_ic = champ.get("ic")
        champ_txt = f"{champ.get('name', '无')}（IC={champ_ic:+.4f}）" if isinstance(champ_ic, (int, float)) else "无"
        return (
            f"  {entry.get('updated_at', '未知')} | 组合={key}"
            f" | 冠军={champ_txt} | 评估={len(factors)}个 | 样本={entry.get('sample_size', 0)}"
            f" | {entry.get('conclusion', '')} | 来源=legacy因子记忆"
        )
    champ_ic = entry.get("champion_ic")
    champ_ic_txt = f"{champ_ic:+.4f}" if isinstance(champ_ic, (int, float)) else "N/A"
    return (
        f"  {entry.get('created_at', '未知')} | {entry.get('analysis_id')}"
        f" | 组合={key} | 冠军={entry.get('champion', '无')}(IC={champ_ic_txt})"
        f" | 评估={entry.get('evaluated_count', 0)}个 | 样本={entry.get('sample_size', 0)}"
        f" | {entry.get('conclusion', '')}"
    )


_CATALOG_FOOTER = (
    "ℹ️ 以上为名录卡片（导航用）。结论概览到此即可；"
    "需要因子级 IC 排名/跨期数字对比时，请用 query_analysis_data(detail=True) 翻书读取快照明细，"
    "禁止凭一句话结论作答因子级排名。"
)


def _query(memory: dict, bond_code: str, frequency: str, combo_id: Optional[str] = None) -> str:
    """名录查询（v1.3·D13）：每张卡片 = 四维 + 冠军 + 一句话结论，不渲染明细

    - 传 combo_id：该槽全部卡片（时间降序，即该组合的走势梗概）；combo_id 也可传工作流槽名
      （如 technical_analysis:daily），自动解析为该槽当前绑定的组合（按槽调取）
    - 不传 combo_id：该债券该频率下所有组合各返回最新一张卡（跨组合浏览）
    - 名录未命中 → legacy 旧记录生成兜底卡片（兼容 v3/v3.5 结构）→ 均无则提示
    """
    combo_id = _resolve_combo_ref(combo_id)
    key = _combo_key(combo_id)
    index = _load_index()
    freq_map = (index.get(bond_code) or {}).get(frequency) or {}
    explicit = bool(combo_id and combo_id.strip())

    if explicit:
        slot = freq_map.get(key)
        entries = (slot or {}).get("entries") or []
        if entries:
            cname = slot.get("combo_name")
            label = f"{cname}（{key}）" if cname else key
            cards = "\n".join(_render_catalog_card(bond_code, frequency, key, e) for e in entries)
            return (
                f"执行成功：📇 因子结论名录：{bond_code} [{frequency}]（组合：{label}）"
                f"共 {len(entries)} 期（时间降序，连读即走势梗概）：\n{cards}\n{_CATALOG_FOOTER}"
            )
        # 名录该槽无卡片 → legacy 兜底（尽力而为）
        legacy_combos, _ = _freq_combos((memory.get(bond_code) or {}).get(frequency) or {})
        record = legacy_combos.get(key)
        if record is not None:
            card = _render_catalog_card(bond_code, frequency, key, record, source="legacy")
            return (
                f"执行成功：📇 因子结论名录：{bond_code} [{frequency}]（组合：{key}，legacy兜底）共 1 期：\n"
                f"{card}\n{_CATALOG_FOOTER}"
            )
        available = _available_combos(index, memory, bond_code, frequency, exclude=key)
        tail = f"（该频率已保存组合：{available}）" if available else ""
        return (
            f"执行成功：组合 {key} 暂无已保存历史结论{tail}。"
            f"请对该组合执行因子分析并确认保存后，方可做新旧对比。"
        )

    # 未指定组合 → 跨组合浏览：每个组合各取最新一张卡（索引 entries[0] 优先，legacy 补位）
    cards: List[str] = []
    covered: set = set()
    for k, slot in freq_map.items():
        entries = slot.get("entries") or []
        if entries:
            cards.append(_render_catalog_card(bond_code, frequency, k, entries[0]))
            covered.add(k)
        elif slot.get("legacy"):
            cards.append(_render_catalog_card(bond_code, frequency, k, slot["legacy"], source="legacy"))
            covered.add(k)
    legacy_combos, _ = _freq_combos((memory.get(bond_code) or {}).get(frequency) or {})
    for k, record in legacy_combos.items():
        if k not in covered:
            cards.append(_render_catalog_card(bond_code, frequency, k, record, source="legacy"))

    if not cards:
        return f"执行成功：数据库·因子记忆中暂无 {bond_code} [{frequency}] 的历史结论，请从因子分析开始。"

    # 卡片按时间降序排列（卡片首列即时间戳）
    cards.sort(key=lambda c: c.strip().split(" | ")[0], reverse=True)
    return (
        f"执行成功：📇 因子结论名录：{bond_code} [{frequency}]（各组合最新一期，共 {len(cards)} 个组合）：\n"
        + "\n".join(cards)
        + f"\n{_CATALOG_FOOTER}"
    )


def _available_combos(index: dict, memory: dict, bond_code: str, frequency: str, exclude: str = None) -> str:
    """汇总某债券×频率下所有可用组合键（索引 + legacy），供「组合暂无结论」提示列出"""
    keys: List[str] = []
    slot_map = (index.get(bond_code) or {}).get(frequency) or {}
    for k, s in slot_map.items():
        if k != exclude and (s.get("entries") or s.get("legacy")):
            keys.append(k)
    legacy_combos, _ = _freq_combos((memory.get(bond_code) or {}).get(frequency) or {})
    for k in legacy_combos:
        if k != exclude and k not in keys:
            keys.append(k)
    return "、".join(keys)


def _load_index() -> dict:
    if not _INDEX_PATH.exists():
        return {}
    try:
        with open(_INDEX_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def _save_index(index: dict) -> None:
    _INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)


def _register_entry(
    bond_code: str, frequency: str, combo_id: Optional[str],
    analysis_id: str, conclusion: Optional[str], combo_name: Optional[str],
) -> str:
    """save·索引登记模式：从快照 meta/ic_metrics 提取摘要行（单一真源，D5），含软删除 prune（D8）"""
    # 防御性规范化（直调 .func() 时 pydantic 默认值不注入，可能传入 FieldInfo）
    combo_name = combo_name if isinstance(combo_name, str) else None
    conclusion = conclusion if isinstance(conclusion, str) else None
    key = _combo_key(combo_id)
    combo_filter = combo_id.strip() if (combo_id and combo_id.strip()) else None
    series = ads.get_metric_series(bond_code, frequency, combo_filter, [analysis_id], limit=1)
    if not series:
        return (
            f"执行失败：登记索引失败——分析快照 {analysis_id} 不存在、已归档或 combo_id 不一致。"
            f"请先落盘分析快照（save_analysis_data）再登记索引。"
        )
    snap = series[0]
    by_name = snap.get("evaluations_by_name", {})
    if not by_name:
        return f"执行失败：登记索引失败——分析快照 {analysis_id} 中无有效因子评估结果。"

    ranked = sorted(by_name.items(), key=lambda kv: abs(kv[1].get("ic") or 0), reverse=True)
    champion_name, champion = ranked[0]

    index = _load_index()
    slot = index.setdefault(bond_code, {}).setdefault(frequency, {}).setdefault(key, {})
    if combo_name and combo_name.strip():
        slot["combo_name"] = combo_name.strip()
    slot.setdefault("legacy", None)
    entries = slot.setdefault("entries", [])
    entries[:] = [e for e in entries if e.get("analysis_id") != analysis_id]  # 幂等去重
    entries.append({
        "analysis_id": analysis_id,
        "created_at": snap.get("created_at", ""),
        "champion": champion_name,
        "champion_ic": champion.get("ic"),
        "evaluated_count": len(by_name),
        "sample_size": snap.get("sample_size", 0),
        "price_type": snap.get("price_type", "yield"),
        "conclusion": conclusion or "",
    })
    entries.sort(key=lambda e: e.get("created_at", ""), reverse=True)

    # prune（D8 软删除）：超上限摘最旧条目，快照目录归档（物理文件保留在 _archived/）
    pruned: List[str] = []
    while len(entries) > _MAX_ENTRIES:
        old = entries.pop()
        ok = ads.archive_snapshot(old.get("analysis_id", ""))
        pruned.append(old.get("analysis_id", "") + ("" if ok else "(未找到，仅摘条)"))

    _save_index(index)

    ch_ic = champion.get("ic")
    ch_ic_txt = f"{ch_ic:+.4f}" if isinstance(ch_ic, (int, float)) else "N/A"
    msg = (
        f"执行成功：✅ 因子记忆索引已登记：{bond_code} [{frequency}]（组合：{key}）\n"
        f"快照：{analysis_id} | 冠军：{champion_name} IC={ch_ic_txt} | 评估数：{len(by_name)}"
        f" | 样本量：{snap.get('sample_size', 0)} | 结论：{conclusion or '未填写'}\n"
        f"该槽现保留 {len(entries)} 期快照（上限 {_MAX_ENTRIES}），名录已可查询。"
    )
    if pruned:
        msg += f"；超出上限，最旧已归档：{'、'.join(pruned)}"
    return msg


def remove_index_entry(analysis_id: str) -> bool:
    """从索引中摘除指定 analysis_id（供 manage_analysis_data 删除联动，方案B·5.4）

    扫全索引（内存操作，O(槽×条目)）摘除匹配条目；有变更才落盘。

    Returns:
        True=有摘除；False=索引中不存在该 id
    """
    index = _load_index()
    found = False
    for freqs in index.values():
        if not isinstance(freqs, dict):
            continue
        for slots in freqs.values():
            if not isinstance(slots, dict):
                continue
            for slot in slots.values():
                if not isinstance(slot, dict):
                    continue
                entries = slot.get("entries") or []
                kept = [e for e in entries if e.get("analysis_id") != analysis_id]
                if len(kept) != len(entries):
                    slot["entries"] = kept
                    found = True
    if found:
        _save_index(index)
    return found


# ════════════════════════════════════════════════════════════════════
# 因子层：球员表现档案（factor_performance_index.json）
# 分层存档升级（2026-09-08 用户定标）：快照层=比赛记录（明细唯一真源），
# 因子层=球员表现档案（从快照 ic_metrics 提取的派生索引，绝不独立计算）。
# 索引键：因子 → 标的(裸代码) → 周期 → 时间（created_at 降序）
# ════════════════════════════════════════════════════════════════════


def _load_factor_perf() -> dict:
    if not _FACTOR_PERF_PATH.exists():
        return {}
    try:
        with open(_FACTOR_PERF_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def _save_factor_perf(data: dict) -> None:
    _FACTOR_PERF_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_FACTOR_PERF_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _extract_factor_perf_entries(analysis_id: str) -> Optional[Tuple[str, str, str, List[Tuple[str, Dict[str, Any]]]]]:
    """从快照提取逐因子表现条目（单一真源 D5 延伸：只读快照 meta/ic_metrics）

    Returns:
        (bond_code, frequency, created_at, [(因子名, 条目dict), ...])；快照不存在/无有效评估返回 None
    """
    meta_entry = ads.get_analysis_data(analysis_id)
    if meta_entry is None:
        return None
    ic_data = ads.read_ic_metrics(analysis_id)
    if not ic_data or not ic_data.get("evaluations"):
        return None
    bond = (meta_entry.get("bond_code") or "").split(".")[0]
    freq = meta_entry.get("frequency") or ""
    if not bond or not freq:
        return None
    created = ic_data.get("created_at") or meta_entry.get("created_at") or ""
    combo_id = meta_entry.get("combo_id")
    sample = meta_entry.get("sample_size") or 0
    price_type = meta_entry.get("price_type") or "yield"
    entries: List[Tuple[str, Dict[str, Any]]] = []
    for ev in ic_data["evaluations"]:
        name = ev.get("name")
        ic = ev.get("ic")
        if not name or not isinstance(ic, (int, float)) or math.isnan(ic):
            continue  # 跳过无名字/NaN 污染的评估行
        entries.append((name, {
            "created_at": created,
            "analysis_id": analysis_id,
            "combo_id": combo_id,
            "ic": ic,
            "rating": ev.get("rating") or _rating_from_ic(ic),
            "sample_size": sample,
            "price_type": price_type,
        }))
    if not entries:
        return None
    return bond, freq, created, entries


def write_factor_performance(analysis_id: str) -> str:
    """将指定快照的逐因子表现写入因子层（幂等：同 analysis_id 去重；每槽封顶摘最旧）

    供 save_factor_performance 工具与存量回填共用。不归档快照（因子层条目自包含摘要值）。
    """
    extracted = _extract_factor_perf_entries(analysis_id)
    if extracted is None:
        return (
            f"执行失败：分析快照 {analysis_id} 不存在、已归档或无有效因子评估结果，"
            f"无法写入因子层。"
        )
    bond, freq, created, entries = extracted
    data = _load_factor_perf()
    for name, e in entries:
        slot = data.setdefault(name, {}).setdefault(bond, {}).setdefault(freq, [])
        slot[:] = [x for x in slot if x.get("analysis_id") != analysis_id]  # 幂等去重
        slot.append(e)
        slot.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        while len(slot) > _FACTOR_PERF_MAX:
            slot.pop()  # 摘最旧（条目自包含，无需归档联动）
    _save_factor_perf(data)
    print(f"[OK] 因子层已写入：{analysis_id} → {len(entries)} 个因子档案（{bond}/{freq}）")

    ranked = sorted(entries, key=lambda kv: abs(kv[1]["ic"]), reverse=True)
    champ_name, champ = ranked[0]
    factor_count = len({name for name, _ in entries})
    return (
        f"执行成功：✅ 球员表现已存入因子层：{bond} [{freq}] @ {created}\n"
        f"快照：{analysis_id} | 写入 {len(entries)} 条（{factor_count} 个因子）"
        f" | 本场冠军：{champ_name} IC={champ['ic']:+.4f}\n"
        f"每槽（因子×标的×周期）保留最近 {_FACTOR_PERF_MAX} 条，档案可按（因子，标的，周期，时间）查询。"
    )


def remove_factor_perf_by_analysis(analysis_id: str) -> int:
    """删除联动：摘除因子层中来自指定 analysis_id 的全部条目（manage_analysis_data delete 调用）

    Returns:
        摘除条目数（0=因子层中无该快照的记录）
    """
    data = _load_factor_perf()
    removed = 0
    for bond_map in data.values():
        if not isinstance(bond_map, dict):
            continue
        for freq_map in bond_map.values():
            if not isinstance(freq_map, dict):
                continue
            for slot in freq_map.values():
                if not isinstance(slot, list):
                    continue
                kept = [e for e in slot if e.get("analysis_id") != analysis_id]
                removed += len(slot) - len(kept)
                slot[:] = kept
    if removed:
        _save_factor_perf(data)
    return removed


def _collect_latest_rows(
    bond_code: str,
    frequency: str,
    factor_names: Optional[List[str]] = None,
    price_type: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[str], List[str], bool]:
    """逐因子取最新档案（共用取数逻辑，员工通道 2026-09-08 口径）

    返回 (rows, missing, missing_scope, has_any)：
    - rows:          每因子最新档案条目（含 name 键），按|IC|降序（无IC排末尾）
    - missing:       因子层完全无档案的因子名
    - missing_scope: 有档案但 price_type 口径不匹配的因子名
    - has_any:       该标的×周期下因子层是否存在任何档案（未命中提示语区分用）
    """
    bond_code = bond_code.split(".")[0]
    data = _load_factor_perf()

    # 因子层结构：{因子名: {标的: {周期: [条目]}}}——顶层键是因子名（球员），检索按因子逐个下钻
    if factor_names:
        targets = list(factor_names)
    else:
        # native 槽兜底：该标的×周期下因子层的全部因子（扫全索引）
        targets = [
            fname for fname, bm in data.items()
            if isinstance(bm, dict) and isinstance(bm.get(bond_code), dict)
            and isinstance(bm[bond_code].get(frequency), list)
        ]

    rows: List[Dict[str, Any]] = []
    missing: List[str] = []        # 因子层完全无档案
    missing_scope: List[str] = []  # 有档案但 price_type 口径不匹配
    for name in targets:
        slot = ((data.get(name) or {}).get(bond_code) or {}).get(frequency) or []
        candidates = [e for e in slot if (price_type is None or e.get("price_type") == (price_type or None))]
        if not candidates:
            (missing_scope if slot else missing).append(name)
            continue
        latest = candidates[0]  # created_at 降序，首条即最新
        rows.append({"name": name, **latest})

    has_any = any(
        isinstance(bm, dict) and isinstance(bm.get(bond_code), dict)
        and isinstance(bm[bond_code].get(frequency), list) and bm[bond_code][frequency]
        for bm in data.values() if isinstance(bm, dict)
    )
    rows.sort(key=lambda r: abs(r["ic"]) if isinstance(r.get("ic"), (int, float)) else 0.0, reverse=True)
    return rows, missing, missing_scope, has_any


def _render_latest_text(
    bond_code: str,
    frequency: str,
    price_type: Optional[str],
    rows: List[Dict[str, Any]],
    missing: List[str],
    missing_scope: List[str],
    has_any: bool,
) -> str:
    """把取数结果渲染为「最新结论段」文本（Top15+总数行，输出契约与旧版一致）"""
    if not rows:
        return (
            f"执行成功：因子层暂无已保存历史结论（{bond_code} [{frequency}]"
            f"{'，因子层无档案' if not has_any else '，所查因子均无匹配口径档案'}）。"
            f"请对该标的执行因子分析并确认保存后，方可做新旧对比。"
        )

    total = len(rows)
    top = rows[:_LATEST_RANK_TOP]

    ranking_lines = []
    for i, r in enumerate(top, 1):
        ic = r.get("ic")
        ic_txt = f"{ic:+.4f}" if isinstance(ic, (int, float)) else "N/A"
        rating = r.get("rating") or (_rating_from_ic(ic) if isinstance(ic, (int, float)) else "不可测")
        created = (r.get("created_at") or "")[:16]  # YYYY-MM-DD HH:MM
        aid_tail = (r.get("analysis_id") or "")[-6:]
        ranking_lines.append(
            f"  {i:>2}. {r['name']:<18} IC={ic_txt}  {rating}  {created}  id尾={aid_tail}"
        )
    rank_text = "\n".join(ranking_lines) if ranking_lines else "  （无因子档案）"

    hidden = total - len(top)
    extra = f"\n  （另有 {hidden} 个因子未列出，完整档案见因子层 factor_performance_index）" if hidden > 0 else ""
    miss_parts = []
    if missing:
        miss_parts.append(f"暂无档案：{'、'.join(missing[:10])}{' 等' if len(missing) > 10 else ''}")
    if missing_scope:
        miss_parts.append(
            f"有档案但口径不匹配（{price_type}）：{'、'.join(missing_scope[:10])}{' 等' if len(missing_scope) > 10 else ''}"
        )
    missing_txt = f"\n⚠️ 以下因子本次无历史 IC 对比（{'；'.join(miss_parts)}）" if miss_parts else ""

    return (
        f"执行成功：📚 因子表现档案（因子层·球员生涯视角）：{bond_code} [{frequency}]\n"
        f"取数口径：逐因子取最新档案（可跨场次/组合效力期）"
        f"{f' | 口径过滤：{price_type}' if price_type else ''} | 命中 {total} 个因子\n"
        f"因子排名（按 |IC| 降序，Top{len(top)}，共{total}个，每行含档案时间与来源快照尾号）：\n"
        f"{rank_text}{extra}{missing_txt}\n"
        f"🚨 以上为各因子经过验证的最新历史表现，请在本次分析中优先使用排名靠前的因子，"
        f"并注意各行 IC 的档案时间（跨场对比需考虑时效）。"
    )


def render_factors_latest(
    bond_code: str,
    frequency: str,
    factor_names: Optional[List[str]] = None,
    price_type: Optional[str] = None,
) -> str:
    """员工通道（分层存档版）：从因子层逐因子取最新档案渲染「最新结论段」

    取数口径（用户拍板 2026-09-08）：逐因子各自最新（球员生涯视角）——不同因子的最新档案
    可来自不同场比赛，每行带比赛时间与来源快照尾号；price_type 过滤保证 IC 口径可比。
    factor_names=None 时渲染该标的×周期下因子层的全部因子（native 槽兜底语义）。
    输出契约与旧 render_slot_latest 对齐（Top15+总数行文本段），未命中含「暂无」字样。
    """
    rows, missing, missing_scope, has_any = _collect_latest_rows(bond_code, frequency, factor_names, price_type)
    return _render_latest_text(bond_code, frequency, price_type, rows, missing, missing_scope, has_any)


def query_factors_latest(
    bond_code: str,
    frequency: str,
    factor_names: Optional[List[str]] = None,
    price_type: Optional[str] = None,
) -> Tuple[str, Dict[str, float]]:
    """员工通道·一体化查询（2026-09-17，日内信号值链路）：单次读取因子层，
    同时返回「最新结论段」文本与历史IC映射

    供日内工作流 compute_factors 一次查询双料：文本注入 memory_rankings（展示），
    IC映射注入 memory_ic_maps（结构化）——日内数据摘要据此渲染
    信号值 = 历史IC × 因子当前值 信号表。

    Returns:
        (mem_text, ic_map)
        - mem_text: 与 render_factors_latest 输出契约完全一致（未命中含「暂无」字样）
        - ic_map:   {因子名: 最新档案IC}，按|IC|降序（rows 已排序，字典序保持），
                    仅含数值IC的因子
    """
    rows, missing, missing_scope, has_any = _collect_latest_rows(bond_code, frequency, factor_names, price_type)
    mem_text = _render_latest_text(bond_code, frequency, price_type, rows, missing, missing_scope, has_any)
    ic_map = {
        r["name"]: r["ic"]
        for r in rows
        if isinstance(r.get("ic"), (int, float))
    }
    return mem_text, ic_map


@tool
def save_factor_performance(
    analysis_id: str = Field(
        description="分析快照 ID（analysis_*）：来自 save_analysis_snapshot 保存回执，或 query_analysis_data 清单。"
    ),
) -> str:
    """将指定分析快照（比赛记录）的逐因子表现写入因子层（球员表现档案）。

    使用场景：①因子分析报告输出后，用户同意「存入因子层」时调用（依赖：该快照已保存）；
    ②用户主动要求把某份历史分析补录进因子层（传该快照的 analysis_id）。
    幂等：同一快照重复执行不重复写入；每槽（因子×标的×周期）封顶 30 条。
    严禁未经用户确认就自动调用本工具。"""
    analysis_id = analysis_id.strip() if isinstance(analysis_id, str) else ""
    if not analysis_id:
        return "执行失败：必须提供 analysis_id（分析快照 ID）"
    try:
        return write_factor_performance(analysis_id)
    except Exception as e:
        return f"执行失败：写入因子层异常 - {type(e).__name__}: {e}"


save_factor_performance.metadata = {"category": "factor", "tags": ["memory", "persistence", "factor-layer"]}


@tool
def save_analysis_snapshot(
    bond_code: str = Field(description="证券代码（债券纯数字或期货代码，与本次因子分析一致）"),
    frequency: str = Field(description="数据频率（通用频率词汇）：30min/daily/60min/5min 等，与待保存清单一致"),
    factor_tag: str = Field(
        description="SessionStore 中的因子数据 tag：从 run_factor_analysis 返回头「📋 待保存分析」清单中原样复制"
    ),
    combo_id: Optional[str] = Field(
        description="本次分析消费的因子组合 ID（待保存清单中给出）；无槽绑定时传空",
        default=None,
    ),
    price_type: str = Field(description="价格口径：yield=收益率 / clean_price=净价（待保存清单中给出）", default="yield"),
) -> str:
    """保存因子分析的比赛记录（快照层落盘 + 名录登记）——必须先经用户确认。

    从 SessionStore 读取本次因子分析的因子 DataFrame → 按组合花名册独立重算 IC（验证语义）
    → 快照四件套落盘（meta/ic_metrics/factor_values/correlation_matrix）→ 名录索引登记。
    返回 analysis_id，供后续报告归档（manage_analysis_data save_report）与
    因子层保存（save_factor_performance）定位。每周期调用一次（多周期分析逐周期调用）。
    严禁未经用户确认就自动调用；保存成功后应继续询问用户是否存入因子层。"""
    # 防御性规范化（直调 .func() 时 pydantic 默认值不注入，可能传入 FieldInfo；与模块内其他工具同风格）
    bond_code = bond_code if isinstance(bond_code, str) else ""
    frequency = frequency if isinstance(frequency, str) else ""
    factor_tag = factor_tag if isinstance(factor_tag, str) else ""
    price_type = price_type if isinstance(price_type, str) else "yield"
    bond_code = bond_code.strip().split(".")[0]
    frequency_raw = frequency.strip()
    frequency = _FREQ_ALIAS.get(frequency_raw, frequency_raw)  # 频率别名归一化，防非标准目录名
    factor_tag = factor_tag.strip()
    combo_id = combo_id.strip() if isinstance(combo_id, str) else None

    if not bond_code or not frequency or not factor_tag:
        return "执行失败：必须提供 bond_code、frequency、factor_tag（见 run_factor_analysis 返回头待保存清单）"
    # 来源硬拦截（2026-09-23）：只接受 run_factor_analysis 本次登记的待保存清单
    if factor_tag not in _ALLOWED_SNAPSHOT_TAGS:
        return (
            "执行失败：该 factor_tag 不在本次因子分析的「📋 待保存分析」清单内，已拦截写入。\n"
            "本工具仅服务因子分析（生产方）；技术分析/日内走势/期货技术分析为消费方，不写快照与因子层。\n"
            "处理：若确实要保存因子结论，请先运行 run_factor_analysis 产出待保存清单后再保存。"
        )
    if _SESSION_STORE is None:
        return "执行失败：SessionStore 未初始化，无法读取因子数据"

    try:
        if not _SESSION_STORE.exists(factor_tag):
            return f"执行失败：因子数据不存在（tag={factor_tag}）。会话缓存可能已失效，请重新运行因子分析"
        df = _SESSION_STORE.get(factor_tag)
    except Exception as e:
        return f"执行失败：读取因子数据异常 - {type(e).__name__}: {e}"
    if df is None or df.empty or "target_return" not in df.columns:
        return f"执行失败：因子数据为空或缺 target_return 列（tag={factor_tag}），无法保存快照"

    # 花名册（白名单）：优先槽绑定组合的实际计算清单；无绑定回退全部注册因子
    combo_name = None
    white_names = None
    if combo_id:
        from bond_quant_agent.tools.factor import factor_combo_store as _fcs
        combo = _fcs.get_combo(combo_id)
        if combo is not None:
            white_names = {r["name"] for r in combo.get("roster", []) if r.get("name")}
            combo_name = combo.get("name")
    if not white_names:
        from Factorsbase.factors import FactorRegistry, discover_factors
        registry = FactorRegistry()
        if not registry.list_factor_names():
            discover_factors()
        white_names = set(registry.list_factor_names())

    # 独立重算 IC（验证语义，与旧 save_factor_memory 节点完全同源）
    target = df["target_return"]
    factor_cols = [c for c in df.columns if c in white_names]
    evaluations = []
    for col in factor_cols:
        if col not in df.columns:
            continue
        valid = df[[col]].join(target, rsuffix="_t").dropna()
        if len(valid) < 5:
            continue
        # 方差保护：因子值或目标值无变异（std=0）时相关性未定义，跳过该因子
        if valid[col].std() == 0 or valid["target_return"].std() == 0:
            continue
        try:
            ic = float(valid[col].corr(valid["target_return"]))
            # ic_rank 为秩相关（Spearman），与 ic（Pearson）语义区分，此前误用同一值落盘
            ic_rank = float(valid[col].corr(valid["target_return"], method="spearman"))
        except Exception:
            continue
        if not (math.isfinite(ic) and math.isfinite(ic_rank)):
            continue
        ic_abs = abs(ic)
        rating = "很强" if ic_abs >= 0.3 else ("较强" if ic_abs >= 0.2 else ("一般" if ic_abs >= 0.1 else "较弱"))
        evaluations.append({"name": col, "ic": round(ic, 4), "ic_rank": round(ic_rank, 4), "rating": rating})

    if not evaluations:
        return "执行失败：无有效因子评估结果（样本不足或因子值无变异），不保存快照"

    evaluations.sort(key=lambda x: abs(x["ic"]), reverse=True)
    top_name = evaluations[0]["name"]
    top_ic = evaluations[0]["ic"]
    label = _FREQ_LABELS.get(frequency, frequency)
    conclusion = f"{label}周期{top_name}冠军(IC={top_ic:+.3f})，共评估{len(evaluations)}个因子"

    try:
        persisted = ads.save_analysis_data(
            bond_code=bond_code,
            frequency=frequency,
            combo_id=combo_id,
            price_type=price_type,
            df=df,
            evaluations=evaluations,
            sample_size=len(df),
        )
        analysis_id = persisted["analysis_id"]
    except Exception as e:
        return f"执行失败：快照落盘失败 - {type(e).__name__}: {e}"
    print(f"[OK] 分析快照已落盘 {analysis_id} → {persisted['dir']}")

    reg_msg = _register_entry(bond_code, frequency, combo_id, analysis_id, conclusion, combo_name)
    if "执行成功" not in reg_msg:
        # 名录登记失败不回滚快照（快照自描述可被翻书查询），如实透出
        print(f"[WARN] 名录登记失败（快照已落盘）：{reg_msg}")
        return (
            f"执行成功（部分）：快照已落盘 {analysis_id}，但名录登记失败：{reg_msg}"
        )

    return (
        f"执行成功：✅ 比赛记录已保存（快照层）：{analysis_id}\n"
        f"标的={bond_code} 周期={frequency} 组合={combo_id or '无(全部注册因子)'} 口径={price_type}"
        f" | 冠军：{top_name} IC={top_ic:+.4f} | 评估 {len(evaluations)} 个因子 | 样本 {len(df)} 根K线\n"
        f"下一步：①可用该 analysis_id 归档报告（manage_analysis_data save_report）；"
        f"②询问用户后调 save_factor_performance(analysis_id) 存入因子层。"
    )


save_analysis_snapshot.metadata = {"category": "factor", "tags": ["memory", "persistence", "snapshot-save"]}


def _save(
    memory: dict, bond_code: str, frequency: str,
    combo_id: Optional[str], combo_name: Optional[str],
    evaluations_raw: Optional[str], conclusion: Optional[str],
    price_type: Optional[str], sample_size_str: Optional[str],
) -> str:
    if not evaluations_raw:
        return "执行失败：save 操作需要提供 evaluations 参数（JSON 格式的因子评估列表）"

    try:
        evaluations_list = json.loads(evaluations_raw) if isinstance(evaluations_raw, str) else evaluations_raw
    except json.JSONDecodeError as e:
        return f"执行失败：evaluations 参数 JSON 解析失败：{e}"

    if not isinstance(evaluations_list, list) or not evaluations_list:
        return "执行失败：evaluations 必须是非空的 JSON 数组"

    factors = []
    for item in evaluations_list:
        if not isinstance(item, dict) or "name" not in item:
            continue
        ic = float(item.get("ic") or 0)
        ic_rank = float(item.get("ic_rank") or 0)
        factors.append({
            "name": str(item["name"]),
            "ic": round(ic, 4),
            "ic_rank": round(ic_rank, 4),
            "rating": item.get("rating") or _rating_from_ic(ic),
        })
    factors.sort(key=lambda x: abs(x["ic"]), reverse=True)

    try:
        sample_size = int(sample_size_str or "0")
    except (ValueError, TypeError):
        sample_size = 0

    if bond_code not in memory:
        memory[bond_code] = {}

    # 按组合分槽写入：迁移旧单记录结构（若存在）→ {latest_combo, combos: {key: record}}
    key = _combo_key(combo_id)
    freq_slot = memory.setdefault(bond_code, {}).setdefault(frequency, {})
    combos, _ = _freq_combos(freq_slot)
    combos[key] = {
        "combo_id": key,
        "combo_name": (combo_name or "").strip() or None,
        "factors": factors,
        "price_type": price_type or "yield",
        "sample_size": sample_size,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "conclusion": conclusion or "",
    }
    memory[bond_code][frequency] = {"latest_combo": key, "combos": combos}

    try:
        _save_memory(memory)
    except OSError as e:
        return f"执行失败：写入数据库·因子记忆失败：{e}"

    top3 = ", ".join(f["name"] for f in factors[:3]) if factors else "无"
    return (
        f"执行成功：✅ 数据库·因子记忆已更新：{bond_code} [{frequency}]（组合：{key}）\n"
        f"Top3 因子：{top3}  |  样本量：{sample_size}  |  结论：{conclusion or '未填写'}\n"
        f"下次分析该组合时，会自动加载本次结论作为参考（同一组合新旧对比）。"
    )
