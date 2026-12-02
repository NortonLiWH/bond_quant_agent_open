# -*- coding: utf-8 -*-
"""
数据摘要提取函数

从 SessionStore 缓存中的数据表（原始K线、量化因子、分析指标、历史记忆）
按固定规则提取数据，返回结构化摘要文本供 LLM 消费。

data_extractor 是 workflow-agnostic 的数据提取层：
日度/日内/因子分析对它的调用无差别，根据传入的数据表类型
（factor_tags/cleaned_tags/memory_rankings/period_results）
和 analysis_type 决定提取规则。

v2.0.0：合并 extract_data_summary 与 extract_intraday_summary 为统一接口。
"""

import re

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

from bond_quant_agent.workflows.constants import FREQ_DISPLAY_MAP

# alpha158 因子被当作分析对象细粒度输出的列数上限（组合化解耦）：
# 绑定的小型 Alpha158 组合（如 7 因子）即为分析对象，逐因子输出当前值/因子数据表；仅当
# alpha158 列数超过此阈值（如全量 157 因子直灌）时，为控制 LLM 上下文退回 family 聚合摘要。
_ALPHA158_DETAIL_CAP = 12

# 指标 name → 报告显示名映射（用于"评估指标"行的展示文案）
# 新增指标时在此追加一行即可；未命中的 name 退化为原始 name
_METRIC_DISPLAY_NAMES: Dict[str, str] = {
    'ic': 'IC',
    'ic_rank': 'Rank IC',
    'long_short_return': '多空收益',
    'distribution': '分布统计',
}


# ── 公共辅助函数 ──────────────────────────────────────────────

def _pick_yield_series(df: pd.DataFrame) -> Optional[pd.Series]:
    """从 DataFrame 防御性选取收盘价/收益率列（DM API：现券 close_yield / 期货 close_price）"""
    for col in ('close_yield', 'yield', 'close_price', 'close_net_price', 'close'):
        if col in df.columns:
            return pd.to_numeric(df[col], errors='coerce')
    return None


def _pick_ohlc_series(df: pd.DataFrame) -> Optional[Dict[str, pd.Series]]:
    """从 DataFrame 防御性选取 OHLC 四价序列

    DM API 实际列为现券 open_yield/high_yield/low_yield/close_yield、
    期货 open_price/high_price/low_price/close_price。以收盘序列为准
    （复用 _pick_yield_series 口径）；open/high/low 按
    ``{key}_yield`` → ``{key}_price`` → ``{key}_net_price`` → 同名词 的顺序回退选取，
    任一缺失即不在返回字典中出现，由调用方按需降级展示（2026-10-16 用户定标：
    5min 时间轴补四价供形态/振幅研判；2026-10-23 补期货价格列）。
    """
    close = _pick_yield_series(df)
    if close is None:
        return None
    series: Dict[str, pd.Series] = {"close": close}
    for key in ("open", "high", "low"):
        for col in (f"{key}_yield", f"{key}_price", f"{key}_net_price", key):
            if col in df.columns:
                series[key] = pd.to_numeric(df[col], errors="coerce")
                break
    return series


def _pick_time_labels(df: pd.DataFrame) -> List[str]:
    """从 DataFrame 选取 HH:MM 时间标签（优先 issue_time）"""
    for col in ('issue_time', 'date', 'issue_date'):
        if col in df.columns:
            labels = []
            for v in df[col].astype(str):
                m = re.search(r'(\d{2}:\d{2})', v)
                labels.append(m.group(1) if m else "")
            return labels
    return [""] * len(df)


def _bp_line(y1: float, y2: float) -> str:
    """生成 bp 算式文本：差值{X} × 100 = {Y}bp（现券 intraday.md 强制格式）"""
    diff = abs(y1 - y2)
    return f"差值{diff:.4f} × 100 = {diff * 100:.2f}bp"


def _price_line(y1: float, y2: float) -> str:
    """生成期货价格点差文本：差值{X} = {Y}点（期货为价格口径，不用 bp）"""
    diff = abs(y1 - y2)
    return f"差值{diff:.4f} = {diff:.2f}点"


def _fmt_ohlc_cell(v, decimals: int = 4) -> str:
    """OHLC 单元格格式化：有效值保留指定小数位，缺失值降级为 '-'"""
    return f"{v:.{decimals}f}" if pd.notna(v) else "-"


def _sorted_kline(df: pd.DataFrame) -> pd.DataFrame:
    """K线按时间升序做防御性排序（消费侧兜底，2026-10-20）

    源头已在 fetch_kline 入缓存前用 normalize_time_order 排序；此处兜底覆盖
    「use_cache=True 命中修复前的旧缓存」或直接调用方传入降序数据的情况——
    本模块按行序消费 K线（5min 时间轴、30min 高低点时间标注），行序倒置会让
    时间轴逆序、并令「午盘休市」分隔线判断（上一行 12:xx、本行 13:xx）失效。
    排序失败时原样返回（防御：不中断摘要构建）。
    """
    try:
        from bond_quant_agent.tools.data.data_loader import normalize_time_order
        ordered, _info = normalize_time_order(df)
        return ordered
    except Exception:
        return df


# 全景 K线图数据源的缓存别名 tag 前缀（网页端按此定位当日 5min OHLC）
_PANO_CANDLE_TAG_PREFIX = "pano_candles"


def _pano_date_from_df(df: pd.DataFrame) -> Optional[str]:
    """从 5min DataFrame 推导交易日 YYYYMMDD（优先 date 列，兜底 issue_date 毫秒时间戳）

    供网页端按「债券代码+日期」从会话缓存定位当日 5min OHLC 画 K线；数据优先
    （以行情实际日期为准），无可用日期列时返回 None。
    """
    for col in ("date", "issue_date"):
        if col not in df.columns:
            continue
        s = df[col]
        try:
            if pd.api.types.is_numeric_dtype(s):
                v = pd.to_numeric(s, errors="coerce")
                unit = "ms" if v.dropna().gt(1e11).any() else None
                dt = pd.to_datetime(v, unit=unit, errors="coerce")
            else:
                dt = pd.to_datetime(s.astype(str), errors="coerce")
            dt = dt.dropna()
            if not dt.empty:
                return dt.max().strftime("%Y%m%d")
        except Exception:
            continue
    return None


def _stash_pano_candles(bond_code: str, cleaned_tags: Dict[str, str], store) -> None:
    """把当日 5min 完整 OHLC 以确定性别名 tag 存入会话缓存（供网页端画蜡烛图）

    tag = ``pano_candles:{债券代码}:{YYYYMMDD}``，零拷贝引用 cleaned 5min 数据，
    不产生磁盘文件、不改报告正文。网页端按报告里的债券代码+日期定位该 tag，
    命中即用完整时序四价画日内逐根 K线，未命中则回退收盘折线。
    """
    tag5 = (cleaned_tags or {}).get("5min")
    if not tag5 or not store.exists(tag5):
        return
    try:
        df5 = store.get(tag5)
        trade_date = _pano_date_from_df(df5)
        if not trade_date:
            return
        store.put(f"{_PANO_CANDLE_TAG_PREFIX}:{bond_code}:{trade_date}", df5)
    except Exception:
        pass


def _read_factor_current_values(store, factor_tag: Optional[str]) -> Dict[str, float]:
    """从因子 DataFrame 末行取各因子当前值（供 IC 信号表使用）"""
    values: Dict[str, float] = {}
    if not factor_tag or not store.exists(factor_tag):
        return values
    try:
        fdf = store.get(factor_tag)
        if fdf.empty:
            return values
        last = fdf.iloc[-1]
        for col in fdf.columns:
            try:
                if pd.notna(last[col]):
                    values[col] = float(last[col])
            except (ValueError, TypeError):
                continue
    except Exception:
        pass
    return values


def _classify_columns_by_library(
    df_columns: List[str],
    factor_metadata: Optional[List[dict]] = None,
) -> Tuple[List[str], List[str], List[str]]:
    """把 DataFrame 列按因子库归属分类（双库感知，alpha158 上下文治理基础）

    数据源：period_results 的 factor_metadata（含 library 字段，'native'/'alpha158'）。
    双保险：未命中 metadata 的列，用 ``alpha158_`` 前缀兜底识别。

    Returns:
        (base_cols, native_cols, alpha158_cols)
        - base_cols：非因子列（OHLCV/日期/收益率等原始数据列）
        - native_cols：原生库因子列
        - alpha158_cols：Alpha158 库因子列（仅在 LLM 显式计算或组合清单包含时出现）
    """
    lib_map: Dict[str, str] = {}
    for m in factor_metadata or []:
        lib_map[m.get("name", "")] = m.get("library", "native")

    base_cols: List[str] = []
    native_cols: List[str] = []
    alpha158_cols: List[str] = []
    for col in df_columns:
        lib = lib_map.get(col)
        if lib == "alpha158" or (lib is None and col.startswith("alpha158_")):
            alpha158_cols.append(col)
        elif lib == "native" or lib is None:
            # lib is None → 不在因子注册表内，归为基础列（OHLCV/日期等）
            base_cols.append(col) if lib is None else native_cols.append(col)
        else:
            native_cols.append(col)
    return base_cols, native_cols, alpha158_cols


def _render_ic_signal_table(
    evaluations: List[dict],
    current_values: Dict[str, float],
    price_type: str = "yield",
    include_direction_note: bool = True,
    include_vote: bool = False,
) -> str:
    """渲染 IC 信号表（排名/因子/IC值/当前值/信号值/方向）

    信号值 = IC × 因子当前值
    方向映射：
    - yield 模式：信号>0→空, <0→多
    - 净价/期货模式：信号>0→多, <0→空
    - include_vote=True 时（技术分析路径）追加纯投票制汇总块：一因子一票、少数服从
      多数（2026-09-07 用户定标）。不再加总信号值得汇总方向——因子值未标准化，加总
      会被大数值因子支配；投票对量纲天然免疫。票向 = 单因子方向，中性/零信号弃权。
    """
    if not evaluations:
        return ""
    lines: List[str] = []
    lines.append("  排名  因子                IC值      当前值     信号值     方向")
    lines.append("  ─────────────────────────────────────────────────────────────")
    # 全量展示（2026-09-07）：不再截断 Top5——投票制下一因子一票，Agent 必须看到
    # 全部投票者；行数 = 当前绑定组合的已评因子数（组合多大表就多大）
    for i, ev in enumerate(evaluations, 1):
        name = ev.get("name", "")
        ic = ev.get("ic", 0)
        cur = current_values.get(name, 0)
        sig = ic * cur
        if price_type == "yield":
            direction = "空" if sig > 0 else "多" if sig < 0 else "中性"
        else:
            direction = "多" if sig > 0 else "空" if sig < 0 else "中性"
        lines.append(f"  {i}    {name:<16}{ic:+.4f}    {cur:+.4f}    {sig:+.4f}    {direction}")
    if include_direction_note:
        if price_type == "yield":
            lines.append("  📐 方向映射（yield模式）：信号值>0→收益率↑→空 | 信号值<0→收益率↓→多")
        else:
            lines.append("  📐 方向映射（净价/期货模式）：信号值>0→价格↑→多 | 信号值<0→价格↓→空")
    if include_vote:
        # 纯投票制汇总：对本轮全部已评因子计票（信号表全量展示，投票范围=表行数）
        votes_long = votes_short = votes_neutral = 0
        for ev in evaluations:
            ic = ev.get("ic") or 0
            cur = current_values.get(ev.get("name", ""), 0)
            sig = ic * cur
            if price_type == "yield":
                d = "空" if sig > 0 else "多" if sig < 0 else "中性"
            else:
                d = "多" if sig > 0 else "空" if sig < 0 else "中性"
            if d == "多":
                votes_long += 1
            elif d == "空":
                votes_short += 1
            else:
                votes_neutral += 1
        if votes_long == votes_short:
            vote_direction = "中性观望（多空平票）"
        else:
            vote_direction = "多" if votes_long > votes_short else "空"
        lines.append("")
        lines.append(
            f"  🗳️ 因子投票汇总（一因子一票，少数服从多数，共 {votes_long + votes_short + votes_neutral} 票）："
            f"多 {votes_long} 票 | 空 {votes_short} 票 | 中性/不可判 {votes_neutral} 票 → 汇总方向：{vote_direction}"
        )
        lines.append("  （汇总方向以投票结果为准，禁止将信号值加总后另判方向；投票未按 IC 强度加权，强弱因子同票）")
    return "\n".join(lines)


# ── 日内专用辅助函数 ──────────────────────────────────────────

def _prev_close_from_30min(df30) -> Optional[float]:
    """从 30min K线推导昨收：取上一交易日最后一根非 NaN 收盘 yield

    30min 默认近 5 天，已覆盖上一交易日，无需额外拉取 daily K线。
    按 issue_date 分组，取最大日期（当前交易日）之前的那个交易日（即昨收日），
    再取该日最后一根非 NaN 收盘 yield 作为昨收。
    """
    if df30 is None or df30.empty:
        return None
    y = _pick_yield_series(df30)
    if y is None:
        return None
    if "issue_date" not in df30.columns:
        return None
    raw = df30["issue_date"]
    if pd.api.types.is_numeric_dtype(raw):
        dates = pd.to_datetime(raw, unit="ms", errors="coerce")
    else:
        dates = pd.to_datetime(raw.astype(str).str[:10], errors="coerce")
    tmp = pd.DataFrame({"date": dates, "y": y}).dropna(subset=["y"])
    if tmp.empty:
        return None
    days = sorted(tmp["date"].dropna().unique())
    if len(days) < 2:
        return None
    prev_day = days[-2]  # 上一交易日（当前交易日为最大日期）
    prev = tmp[tmp["date"] == prev_day]
    if prev.empty:
        return None
    return float(prev["y"].dropna().iloc[-1])


def _read_trade_total(df5: pd.DataFrame) -> int:
    """5min K线 trade_num 列求和得当日总成交笔数"""
    for col in ('trade_num', 'volume'):
        if col in df5.columns:
            try:
                return int(pd.to_numeric(df5[col], errors='coerce').fillna(0).sum())
            except Exception:
                pass
    return 0


def _read_gvn_tkn_from_kline(df5: pd.DataFrame) -> Optional[Tuple[int, int, str]]:
    """从 5min K线数据表直接读取 Gvn/Tkn 累计与比值

    Gvn/Tkn 是 DM API 返回的原始字段，直接从 K线数据表读取，
    不经过因子计算（5min 不做因子分析）。

    Returns:
        (gvn_total, tkn_total, ratio_str) 或 None
    """
    gvn_col = next((c for c in ('gvn_trade_num', 'gvn') if c in df5.columns), None)
    tkn_col = next((c for c in ('tkn_trade_num', 'tkn') if c in df5.columns), None)
    if not gvn_col or not tkn_col:
        return None
    try:
        gvn_total = int(pd.to_numeric(df5[gvn_col], errors='coerce').fillna(0).sum())
        tkn_total = int(pd.to_numeric(df5[tkn_col], errors='coerce').fillna(0).sum())
        if gvn_total == 0:
            ratio = "∞" if tkn_total > 0 else "N/A"
        else:
            ratio = f"{tkn_total / gvn_total:.2f}"
        return gvn_total, tkn_total, ratio
    except Exception as e:
        print(f"[StateGraph WARN] Gvn/Tkn 读取失败: {e}")
        return None


def _read_volume_oi_from_kline(df5: pd.DataFrame, df30=None):
    """期货量仓口径：当日成交量合计、最新持仓量、较上一交易日增减仓

    期货没有 Gvn/Tkn 订单流，量能改用成交量（volume）与持仓量（open_interest）。
    字段名做防御性回退（DM API 不同数据源可能返回 open_interest / oi / position）。
    增减仓基准取 30min K线上一交易日最后一根持仓量；取不到时返回 None（报告如实省略）。

    Returns:
        (volume_total, open_interest_latest, oi_delta) 任一项不可用为 None
    """
    if df5 is None or df5.empty:
        return None, None, None

    volume_total = None
    for col in ("volume", "vol"):
        if col in df5.columns:
            v = pd.to_numeric(df5[col], errors="coerce").dropna()
            if not v.empty:
                volume_total = int(v.sum())
            break

    oi_col = next((c for c in ("open_interest", "open_int", "oi", "position") if c in df5.columns), None)
    oi_latest = None
    if oi_col:
        vals = pd.to_numeric(df5[oi_col], errors="coerce").dropna()
        if not vals.empty:
            oi_latest = int(vals.iloc[-1])

    oi_delta = None
    if oi_latest is not None and df30 is not None and not df30.empty and "issue_date" in df30.columns:
        oi30_col = next((c for c in ("open_interest", "open_int", "oi", "position") if c in df30.columns), None)
        if oi30_col:
            raw = df30["issue_date"]
            if pd.api.types.is_numeric_dtype(raw):
                dates = pd.to_datetime(raw, unit="ms", errors="coerce")
            else:
                dates = pd.to_datetime(raw.astype(str).str[:10], errors="coerce")
            tmp = pd.DataFrame({
                "date": dates,
                "oi": pd.to_numeric(df30[oi30_col], errors="coerce"),
            }).dropna()
            if not tmp.empty:
                days = sorted(tmp["date"].unique())
                if len(days) >= 2:
                    prev = tmp[tmp["date"] == days[-2]]["oi"].dropna()
                    if not prev.empty:
                        oi_delta = oi_latest - int(prev.iloc[-1])

    return volume_total, oi_latest, oi_delta


# ── 主提取函数 ────────────────────────────────────────────────

def extract_data_summary(
    factor_tags: Dict[str, str],
    bond_code: str,
    session_store,
    registry=None,
    period_results: Optional[List[dict]] = None,
    price_type: str = "yield",
    analysis_type: str = "daily_technical",
    cleaned_tags: Optional[Dict[str, str]] = None,
    memory_rankings: Optional[Dict[str, str]] = None,
    memory_ic_maps: Optional[Dict[str, Dict[str, float]]] = None,
    instrument_type: str = "bond",
) -> str:
    """从 SessionStore 缓存中提取数据摘要（统一接口，workflow-agnostic）

    根据 analysis_type 和传入的数据表按固定规则提取：
    - daily_technical：遍历 factor_tags（3频率）提取因子当前值 + 最近30行因子数据 +
      IC信号表（含信号值/方向，供 LLM 判断多空）+ 历史IC对比
    - intraday：5min K线时间轴（OHLC 四价：开/高/低/收，缺开高低时降级为仅收益率）/Gvn-Tkn/昨日对比 + 30min 因子值 +
      历史IC排名（IC来源为memory，不用本次评估）+ 因子信号表（信号值=历史IC×因子当前值）
    - factor_analysis：**只输出评价指标**（IC/Rank IC/多空收益/评级）+
      因子简介 + 指标说明 + 历史IC对比。不输出因子当前值/最近30行因子表/信号值/方向
      ——因子数值仅作为评价指标的输入，不直接传 LLM（符合"因子数值消费原始数据，
      评价指标消费因子数值"的设计）

    Args:
        factor_tags:      各频率的因子 tag（日度3频率/日内30min/因子分析单频率）
        bond_code:        债券/期货代码
        session_store:    SessionStore 实例
        registry:         ToolRegistry 实例（保留兼容，memory 已由 compute_factors 查询）
        period_results:   各频率处理结果详情（含本次IC评估 evaluations）
        price_type:       "yield" 或 "clean_price"
        analysis_type:    "daily_technical" | "intraday" | "factor_analysis"
        cleaned_tags:     各频率清洗后 K线 tag（日内 5min 时间轴/30min 走势回顾用）
        memory_rankings:  各频率的 factor_memory 历史分析指标文本（compute_factors 查询）
        memory_ic_maps:   各频率的历史IC结构化映射 {因子名: IC}（compute_factors 经员工通道查询；
                          日内据此渲染 信号值 = 历史IC × 因子当前值 信号表）
        instrument_type:  "bond"（现券，默认）| "futures"（国债期货）——日内摘要据此切换
                          价格/收益率口径、点差/bp、成交量持仓量/Gvn-Tkn

    Returns:
        格式化的数据摘要文本
    """
    if analysis_type == "intraday":
        # 把当日 5min 完整 OHLC 以确定性别名 tag 存入会话缓存（供网页端画逐根 K线）
        _stash_pano_candles(bond_code, cleaned_tags or {}, session_store)
        return _extract_intraday(
            factor_tags=factor_tags,
            cleaned_tags=cleaned_tags or {},
            memory_rankings=memory_rankings or {},
            memory_ic_maps=memory_ic_maps or {},
            period_results=period_results or [],
            session_store=session_store,
            price_type=price_type,
            instrument_type=instrument_type,
        )

    # 日度技术分析 / 因子分析：共用因子导向提取逻辑
    return _extract_factor_oriented(
        factor_tags=factor_tags,
        bond_code=bond_code,
        session_store=session_store,
        period_results=period_results or [],
        price_type=price_type,
        memory_rankings=memory_rankings or {},
        analysis_type=analysis_type,
    )


# ── 因子导向提取（日度技术分析 / 因子分析）────────────────────

def _extract_factor_oriented(
    factor_tags: Dict[str, str],
    bond_code: str,
    session_store,
    period_results: List[dict],
    price_type: str,
    memory_rankings: Dict[str, str],
    analysis_type: str = "daily_technical",
) -> str:
    """因子导向数据摘要（日度技术分析 / 因子分析共用，按 analysis_type 分支输出）

    数据流（v2.8.0+ 按工作流区分输出）：
    - 原始数据 → 因子数值（compute_factors 计算）→ 评价指标（IC/Rank IC/多空收益/分布统计）
    - daily_technical 路径：输出因子当前值 + 最近30行因子数据 + IC信号表（含信号值/方向）+
      因子简介 + 指标说明 + 历史IC对比。因子值直接传 LLM 供模板填充当前值、判断信号方向
    - factor_analysis 路径：只输出评价指标（IC/Rank IC/多空收益/评级）+ 因子简介 + 指标说明 +
      因子相关性分析（高相关因子对/冗余提示，多重共线性检查）+ 历史IC对比。
      **不输出因子当前值/最近30行因子表/信号值/方向**——因子数值仅作为评价指标
      的输入，不直接传 LLM（符合"因子数值消费原始数据，评价指标消费因子数值"的设计）

    Args:
        analysis_type: "daily_technical" 输出含因子值+信号方向；"factor_analysis" 仅输出评价指标
    """
    store = session_store
    data_summary_parts = []
    # 因子分析路径只输出评价指标，不需要因子值/信号方向
    is_factor_analysis = (analysis_type == "factor_analysis")

    for freq, factor_tag in factor_tags.items():
        label = FREQ_DISPLAY_MAP.get(freq, freq)
        factor_full = ""
        factor_row_count = 0
        last_row_kv = ""
        date_range = ""
        alpha158_summary_text = ""
        alpha158_col_count = 0
        # 因子分析路径：保留因子 DataFrame 引用，供末尾相关性分析使用
        factor_df_for_corr = None

        try:
            if store.exists(factor_tag):
                df = store.get(factor_tag)
                factor_row_count = len(df)

                if not df.empty:
                    factor_df_for_corr = df
                    # 提取日期范围（两条路径都需要：数据概览 / 时间跨度）
                    for date_col in ('issue_date', 'date', 'trade_date'):
                        if date_col in df.columns:
                            try:
                                col_data = df[date_col].dropna()
                                if col_data.empty:
                                    continue
                                dates = pd.to_datetime(col_data, errors='coerce')
                                if dates.isna().all() and col_data.dtype in ('int64', 'float64'):
                                    dates = pd.to_datetime(col_data, unit='ms', errors='coerce')
                                valid_dates = dates.dropna()
                                if not valid_dates.empty:
                                    date_range = f"{valid_dates.min().strftime('%Y-%m-%d')} ~ {valid_dates.max().strftime('%Y-%m-%d')}"
                                    break
                            except Exception as e:
                                print(f"[StateGraph WARN] 日期提取失败({date_col}): {e}")

                    # daily_technical 路径：提取最后一行因子当前值 + 最近30行因子数据表
                    # factor_analysis 路径：跳过（因子值不直接传 LLM，仅作为 IC 评估输入）
                    if not is_factor_analysis:
                        # 组合化解耦：识别 alpha158 列。绑定的小型 Alpha158 组合（≤上限）
                        # 即为分析对象，逐因子细粒度展示；仅当 alpha158 列数超大（如全量
                        # 157 因子直灌）才抑制明细、退回 family 聚合摘要控制上下文。
                        _fmeta_for_split: List[dict] = []
                        for _pr in period_results:
                            if _pr.get("frequency") == freq:
                                _fmeta_for_split = _pr.get("factor_metadata", [])
                                break
                        _base_cols, _native_cols, _alpha158_cols = _classify_columns_by_library(
                            list(df.columns), _fmeta_for_split
                        )
                        _alpha158_set = set(_alpha158_cols)
                        _alpha158_large = len(_alpha158_cols) > _ALPHA158_DETAIL_CAP
                        # 明细展示列：默认 native + 基础列；小型 alpha158 组合视为分析对象一并纳入
                        _detail_cols = [c for c in df.columns if c not in _alpha158_set]
                        if not _alpha158_large:
                            _detail_cols = list(df.columns)

                        # 提取最后一行的有效因子值（分析对象因子列）
                        last = df.iloc[-1]
                        for date_col in ('issue_date', 'date', 'trade_date'):
                            if date_col in df.columns:
                                try:
                                    col_data = df[date_col].dropna()
                                    if not col_data.empty:
                                        dates = pd.to_datetime(col_data, errors='coerce')
                                        if dates.isna().all() and col_data.dtype in ('int64', 'float64'):
                                            dates = pd.to_datetime(col_data, unit='ms', errors='coerce')
                                        valid = dates.dropna()
                                        if not valid.empty:
                                            latest_idx = valid.idxmax()
                                            last = df.loc[latest_idx]
                                            break
                                except Exception:
                                    pass

                        kvs = []
                        for col in _detail_cols:
                            if col in last.index and pd.notna(last[col]):
                                val = last[col]
                                # 仅数值走 6 位小数；时间/文本列直接字符串化。
                                # datetime.__format__ 会把 '.6f' 原样输出
                                #（曾出现 issue_date=.6f，模板无法读到当前K线日期）
                                if isinstance(val, (int, float, np.integer, np.floating)) \
                                        and not isinstance(val, bool):
                                    kvs.append(f"{col}={val:.6f}")
                                else:
                                    kvs.append(f"{col}={val}")
                        if kvs:
                            last_row_kv = "、".join(kvs)

                        # 渲染数据文本（只保留最近 N 行，分析对象因子列）
                        max_rows = 30
                        df_sorted = df
                        for date_col in ('issue_date', 'date', 'trade_date'):
                            if date_col in df.columns:
                                try:
                                    dates = pd.to_datetime(df[date_col], errors='coerce')
                                    if not dates.isna().all():
                                        df_sorted = df.sort_values(by=date_col)
                                        break
                                except Exception:
                                    pass

                        df_native = df_sorted[_detail_cols] if _detail_cols else df_sorted
                        if len(df_sorted) > max_rows:
                            df_display = df_native.tail(max_rows)
                            _note = "已剔除 alpha158 列" if _alpha158_large else "分析对象组合因子"
                            factor_full = f"（显示最近 {max_rows} 行，共 {len(df_sorted)} 行，{_note}）\n{df_display.to_string(index=False)}"
                        else:
                            factor_full = df_native.to_string(index=False) if not df_native.empty else "(空)"

                        # alpha158 family 聚合摘要（仅当 alpha158 列超大、无法逐因子展示时输出）
                        if _alpha158_cols and _alpha158_large:
                            alpha158_col_count = len(_alpha158_cols)
                            alpha158_summary_text = _render_alpha158_family_summary(
                                df_sorted, _alpha158_cols, _fmeta_for_split
                            )
        except Exception as e:
            factor_full = f"(读取失败: {e})"

        summary = (
            f"## {label}周期\n"
            f"数据行数：{factor_row_count} 条\n"
            f"因子 tag: {factor_tag}\n"
        )
        if date_range:
            summary += f"时间跨度：{date_range}\n"
        if last_row_kv:
            summary += f"最后一行（当前值，用于填充模板）：{last_row_kv}\n"
        if factor_full:
            summary += f"完整因子数据：\n{factor_full}\n"
        if alpha158_summary_text:
            summary += (
                f"\n📦 Alpha158 库摘要（{alpha158_col_count} 个因子按 family 聚合，"
                f"未逐个输出明细以控制上下文）：\n{alpha158_summary_text}\n"
            )

        # 本次 IC 评估表
        if period_results:
            eval_data = next(
                (pr for pr in period_results if pr.get("frequency") == freq and ("evaluations" in pr or "metric_results" in pr)),
                None,
            )
            if eval_data:
                # factor_analysis 路径：输出数据概览统计，供模板"一、数据概览"填充真实值
                if is_factor_analysis:
                    _fmeta = eval_data.get("factor_metadata", [])
                    _mmeta = eval_data.get("metric_metadata", [])
                    # 口径说明：本轮真实口径来自 factor_count/evaluated_count 透传字段；
                    # _fmeta 是因子库注册表全量台账（仅登记数），≠本轮计算/评估对象
                    _total = len(_fmeta)
                    _computed = int(eval_data.get("factor_count") or 0)
                    _ev_cnt = eval_data.get("evaluated_count")
                    _evaluated = (
                        int(_ev_cnt) if _ev_cnt is not None
                        else len(eval_data.get("evaluations") or [])
                    )
                    # 双库分离索引统计（让 LLM 感知 native / alpha158 两个子库）
                    _native_total = sum(1 for m in _fmeta if m.get("library") == "native")
                    _alpha158_total = sum(1 for m in _fmeta if m.get("library") == "alpha158")
                    _metric_count = len(_mmeta)
                    _metric_list = " / ".join(
                        _METRIC_DISPLAY_NAMES.get(m.get("name", ""), m.get("name", ""))
                        for m in _mmeta
                    )
                    summary += (
                        f'\n📋 数据概览统计（填充模板"一、数据概览"各计数项，注意区分口径）：\n'
                        f"  K线数量与时间跨度：见上方数据块\n"
                        f"  因子方向：{price_type}（{'yield=收益率' if price_type == 'yield' else 'net_price/price=价格'}）\n"
                        f"  本轮实际计算因子数：{_computed} 个（槽绑定组合清单）\n"
                        f"  实际完成IC评估：{_evaluated} 个（下方评估表逐行列出，无截断）\n"
                        f"  因子库注册总数（仅台账，≠本轮计算数）：{_total} 个\n"
                        f"    ├─ native 库（原生技术因子）：{_native_total} 个\n"
                        f"    └─ alpha158 库（Qlib Alpha158）：{_alpha158_total} 个\n"
                        f"  评估指标数：{_metric_count}\n"
                        f"  评估指标列表：{_metric_list}\n"
                    )

                # 因子评估失败清单：不得静默跳过，报告必须知道少了哪些因子及原因
                _eval_errors = eval_data.get("evaluation_errors") or []
                if _eval_errors:
                    summary += (
                        "\n[WARN] 因子评估失败清单（未进入下方评估表）：\n"
                    )
                    for _err in _eval_errors[:20]:
                        summary += (
                            f"  - {_err.get('name', '?')}: "
                            f"{_err.get('error', '') or '未知原因'}\n"
                        )
                    if len(_eval_errors) > 20:
                        summary += f"  ...（共 {len(_eval_errors)} 个，仅显示前 20 个）\n"

                evaluations = eval_data.get("evaluations", [])
                if evaluations:
                    if is_factor_analysis:
                        # factor_analysis 路径：只输出评价指标（IC/Rank IC/多空收益/评级）
                        # 不输出当前值/信号值/方向——因子数值仅作为 IC 评估输入，不直接传 LLM
                        ic_table = _render_ic_metrics_table(evaluations, eval_data)
                        summary += f"\n📊 因子评估指标（按|IC|降序，已评 {len(evaluations)} 个=实际完成IC评估数，逐行全量无截断）：\n{ic_table}\n\n"
                    else:
                        # daily_technical 路径：输出含当前值/信号值/方向的 IC 信号表
                        # 信号值 = 本次IC × 因子当前值，供 LLM 判断多空方向
                        # 纯投票制汇总（2026-09-07 用户定标）：include_vote=True 追加
                        # 🗳️ 投票块——汇总方向以投票为准，LLM 禁止自行加总信号值
                        factor_current_values = _read_factor_current_values(store, factor_tag)
                        ic_table = _render_ic_signal_table(evaluations, factor_current_values, price_type, include_vote=True)
                        summary += f"\n📊 因子IC评估（按|IC|降序，共{len(evaluations)}个）：\n{ic_table}\n\n"

                    # 因子简介小节（两条路径都输出：帮助 LLM 解读指标含义）
                    # 全量展示（2026-09-07）：与信号表全量对齐——每个投票者的含义都可查
                    factor_meta = eval_data.get("factor_metadata", [])
                    if factor_meta:
                        meta_map = {m.get("name", ""): m.get("description", "") for m in factor_meta}
                        desc_lines = []
                        for ev in evaluations:
                            fname = ev.get("name", "")
                            desc = meta_map.get(fname, "")
                            if desc:
                                desc_lines.append(f"  {fname:<16} {desc}")
                        if desc_lines:
                            summary += f"📖 因子简介（共{len(desc_lines)}个，通过因子名关联IC评估表）：\n"
                            summary += "\n".join(desc_lines) + "\n\n"

                    # 指标说明小节（两条路径都输出）
                    metric_meta = eval_data.get("metric_metadata", [])
                    if metric_meta:
                        summary += "📐 指标说明（通过指标名关联 metric_results 各字段）：\n"
                        for m in metric_meta:
                            mname = m.get("name", "")
                            mdesc = m.get("description", "")
                            direction = "越大越好" if m.get("higher_is_better") else "无方向"
                            summary += f"  {mname:<20} {mdesc}（{direction}）\n"
                        summary += "\n"
                else:
                    summary += "\n📊 因子IC评估：无有效评估结果（所有因子未通过数据量阈值筛选）\n\n"

        # 🔗 因子相关性分析（仅 factor_analysis 路径；多重共线性检查）
        # 口径与 P2 分析快照落盘的 correlation_matrix.csv 一致（组合因子列 + target 口径，
        # 因子名单取自本轮 IC 评估结果）
        if is_factor_analysis and factor_df_for_corr is not None:
            _corr_factor_names: List[str] = []
            for _pr in period_results:
                if _pr.get("frequency") == freq:
                    _corr_factor_names = [
                        ev.get("name", "") for ev in _pr.get("evaluations", []) if ev.get("name")
                    ]
                    break
            corr_text = _render_correlation_summary(factor_df_for_corr, _corr_factor_names)
            if corr_text:
                summary += f"\n🔗 因子相关性分析（多重共线性检查）：\n{corr_text}\n"

        # 历史分析指标（memory_rankings，由 compute_factors 查询写入）
        mem_text = memory_rankings.get(freq)
        if mem_text:
            summary += f"\n📚 因子记忆历史分析指标：\n{mem_text}\n"
            print(f"[OK] {label}周期：已注入因子记忆历史分析指标")
        else:
            print(f"[INFO] {label}周期：因子记忆暂无历史分析指标")

        data_summary_parts.append(summary)

    data_summary = "\n".join(data_summary_parts)
    print(f"[OK] 数据摘要构建完成（{len(data_summary)} 字符）")
    return data_summary


def _render_correlation_summary(
    df: pd.DataFrame,
    factor_names: List[str],
    max_pairs: int = 20,
    high_threshold: float = 0.7,
) -> str:
    """渲染因子相关性分析文本（factor_analysis 路径专用，多重共线性检查）

    只用组合因子列（IC 评估名单）计算 Pearson 相关矩阵，识别高相关因子对
    （|corr| > 阈值）并给出冗余提示，供 LLM 分析共线性。
    计算口径与 P2 分析快照落盘的 correlation_matrix.csv 保持一致
    （组合因子列 + target 口径；快照为完整矩阵归档，此处为面向 LLM 的高相关对摘要）。

    Args:
        df:             因子结果 DataFrame（因子值 + target_return 等辅助列）
        factor_names:   组合因子名单（取自本轮 IC 评估结果，过滤非数值/缺失列）
        max_pairs:      高相关对最多展示条数（控制 LLM 上下文膨胀）
        high_threshold: 高相关判定阈值（|corr|）

    Returns:
        格式化文本；因子列不足或计算失败时返回空字符串（不阻塞摘要）
    """
    try:
        # 只保留组合因子列（过滤 df 中不存在的列与非数值列，如分类因子）
        numeric_cols = set(df.select_dtypes(include=["number"]).columns)
        cols = [c for c in factor_names if c in numeric_cols]
        if len(cols) < 2:
            return ""

        corr = df[cols].corr()
        vals = corr.to_numpy()
        iu = np.triu_indices_from(vals, k=1)
        tri_vals = vals[iu]
        mask = np.abs(tri_vals) > high_threshold  # NaN 比较为 False，天然过滤常数列

        total_pairs = len(cols) * (len(cols) - 1) // 2
        pair_rows = [
            (cols[i], cols[j], float(v))
            for i, j, v in zip(iu[0][mask], iu[1][mask], tri_vals[mask])
        ]
        if not pair_rows:
            return f"  ✅ 无高度相关因子对（|corr| ≤ {high_threshold}），因子独立性良好"

        pair_rows.sort(key=lambda x: abs(x[2]), reverse=True)
        lines = [
            f"  共检查 {len(cols)} 个因子 {total_pairs} 个因子对，"
            f"高度相关（|corr| > {high_threshold}）共 {len(pair_rows)} 对："
        ]
        shown = pair_rows[:max_pairs]
        lines.extend(f"    {f1} ↔ {f2}: {v:+.4f}" for f1, f2, v in shown)
        if len(pair_rows) > len(shown):
            lines.append(
                f"    （其余 {len(pair_rows) - len(shown)} 对略，"
                f"完整矩阵见 Database/factor_analysis 归档 correlation_matrix.csv）"
            )

        # 冗余度排名：参与高相关对次数最多的因子 Top5
        counts: Dict[str, int] = {}
        for f1, f2, _ in pair_rows:
            counts[f1] = counts.get(f1, 0) + 1
            counts[f2] = counts.get(f2, 0) + 1
        top_redundant = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:5]
        if top_redundant:
            lines.append("  冗余提示（参与高相关对最多，优先考虑精简/降权）：")
            lines.extend(f"    - {name}（参与 {cnt} 对）" for name, cnt in top_redundant)
        return "\n".join(lines)
    except Exception as e:
        print(f"[StateGraph WARN] 相关性分析提取失败: {e}")
        return ""


def _fmt_metric_num(v, spec: str) -> str:
    """指标数值格式化：数值按 spec 输出；None/NaN 等不可测值显示 N/A（禁止伪零）"""
    try:
        f = float(v)
        if f != f:  # NaN
            return "N/A"
        return format(f, spec)
    except (TypeError, ValueError):
        return "N/A"


def _render_ic_metrics_table(evaluations: List[dict], eval_data: dict) -> str:
    """渲染因子评估指标表（factor_analysis 路径专用）

    只输出评价指标：排名/因子/IC值/Rank IC/多空收益/评级
    不输出因子当前值/信号值/方向——因子数值仅作为评价指标的输入，不直接传 LLM

    失败语义（2026-08-27）：多空收益不可测（切组失败/样本不足）时显示 N/A，
    表尾附原因说明；不再渲染为 +0.000000 伪值

    评级标准：
    - |IC| ≥ 0.30 → ★★★ 很强
    - |IC| ≥ 0.20 → ★★ 较强
    - |IC| ≥ 0.10 → ★ 一般
    - |IC| < 0.10 → △ 较弱
    """
    if not evaluations:
        return ""
    # 从 metric_results 提取 Rank IC / 多空收益 / 失败原因（按 factor_name 索引）
    metric_results = eval_data.get("metric_results", []) if eval_data else []
    rank_ic_map = {}
    lsr_map = {}
    lsr_err_map = {}
    for m in metric_results:
        fname = m.get("factor_name", "")
        if "ic_rank" in m:
            rank_ic_map[fname] = m.get("ic_rank", 0)
        if "long_short_return" in m:
            lsr_map[fname] = m.get("long_short_return")
        if m.get("lsr_error"):
            lsr_err_map[fname] = m["lsr_error"]

    lines: List[str] = []
    lines.append("  排名  因子                IC值      Rank IC   多空收益   评级")
    lines.append("  ─────────────────────────────────────────────────────────────")
    na_lsr_names: List[str] = []
    for i, ev in enumerate(evaluations, 1):
        name = ev.get("name", "")
        ic = ev.get("ic", 0)
        rank_ic = rank_ic_map.get(name, 0)
        lsr = lsr_map.get(name)
        abs_ic = abs(ic)
        if abs_ic >= 0.30:
            rating = "★★★ 很强"
        elif abs_ic >= 0.20:
            rating = "★★ 较强"
        elif abs_ic >= 0.10:
            rating = "★ 一般"
        else:
            rating = "△ 较弱"
        if not isinstance(lsr, (int, float)):
            na_lsr_names.append(name)
        lines.append(
            f"  {i}    {name:<16}{_fmt_metric_num(ic, '+.4f')}    "
            f"{_fmt_metric_num(rank_ic, '+.4f')}    "
            f"{_fmt_metric_num(lsr, '+.6f')}    {rating}"
        )
    # N/A 注脚：说明是不可测而非无区分度，避免 LLM 把 N/A 当 0 解读
    if na_lsr_names:
        err_hint = "；".join(
            f"{n}（{lsr_err_map[n][:40]}）" for n in na_lsr_names[:5] if n in lsr_err_map
        ) or "因子取值过度集中导致五分位切组失败"
        lines.append(f"  注：{'、'.join(na_lsr_names)} 多空收益不可测(N/A，非0)——{err_hint}")
    return "\n".join(lines)


def _render_alpha158_family_summary(
    df: pd.DataFrame,
    alpha158_cols: List[str],
    factor_metadata: Optional[List[dict]] = None,
) -> str:
    """渲染 Alpha158 因子按 family（category）聚合的统计摘要（上下文治理）

    Alpha158 共 157 个因子（library='alpha158'）。
    为避免逐个因子当前值/明细倾倒进 LLM 上下文，按 family 聚合统计当前行：
    因子数 / 非NaN数 / 均值 / 标准差 / 极值，压缩为 ~14 行 family 摘要。

    family 归属来自 factor_metadata 的 category 字段；未命中时按因子名去前缀+去窗口数字推导。
    """
    if df.empty or not alpha158_cols:
        return ""

    cat_map: Dict[str, str] = {}
    for m in factor_metadata or []:
        cat_map[m.get("name", "")] = m.get("category", "")

    families: Dict[str, List[str]] = {}
    for col in alpha158_cols:
        cat = cat_map.get(col)
        if not cat:
            # 兜底：alpha158_ROC5 → rolling_trend 不可推，退化用 stripped 名
            cat = "alpha158_other"
        families.setdefault(cat, []).append(col)

    last = df.iloc[-1]
    lines: List[str] = []
    lines.append("  family               因子数  非NaN     均值       标准差      最小        最大")
    lines.append("  " + "─" * 82)
    for cat in sorted(families.keys()):
        cols = [c for c in families[cat] if c in df.columns]
        if not cols:
            continue
        sub = df[cols].apply(pd.to_numeric, errors="coerce")
        last_vals = sub.iloc[-1].dropna()
        n_total = len(cols)
        n_valid = len(last_vals)
        if n_valid > 0:
            mean = float(last_vals.mean())
            std = float(last_vals.std()) if n_valid > 1 else 0.0
            vmin = float(last_vals.min())
            vmax = float(last_vals.max())
            lines.append(
                f"  {cat:<20}{n_total:>6}{n_valid:>7}{mean:>10.4f}{std:>11.4f}"
                f"{vmin:>11.4f}{vmax:>11.4f}"
            )
        else:
            lines.append(f"  {cat:<20}{n_total:>6}{n_valid:>7}{'N/A':>10}{'N/A':>11}{'N/A':>11}{'N/A':>11}")
    return "\n".join(lines)


# ── 日内走势提取（intraday）──────────────────────────────────

def _extract_intraday(
    factor_tags: Dict[str, str],
    cleaned_tags: Dict[str, str],
    memory_rankings: Dict[str, str],
    memory_ic_maps: Dict[str, Dict[str, float]],
    period_results: List[dict],
    session_store,
    price_type: str,
    instrument_type: str = "bond",
) -> str:
    """日内走势分析数据摘要（现券对应 intraday.md，期货对应 futures_intraday.md）

    数据来源：
    - 5min K线数据表（cleaned_tags["5min"]）：时间轴（OHLC 四价：开/高/低/收）/全天区间/
      跨度算式/昨日对比/量能（5min 不做因子计算，无 factor_tag，只能读 cleaned_tag）
      ——open/high/low 缺失时时间轴降级回两列
    - 30min K线表（factor_tags["30min"] 优先，cleaned_tags["30min"] 兜底）：
      factor_tag 是 merged 表（含原始K线列 + 因子列），与日度分支对齐
    - 30min 量化因子表（factor_tags["30min"]）：因子当前值
    - 30min 历史分析指标（memory_rankings["30min"]）：IC来源（信号值=历史IC×因子当前值）
    - 30min 历史IC映射（memory_ic_maps["30min"]）：结构化 {因子名: 历史IC}，
      与因子当前值合成信号表

    标的口径差异（instrument_type，2026-10-23 用户定标·只做逻辑门、不新建工作流）：
    - bond（现券）：收益率%、bp 跨度、Gvn/Tkn + 成交笔数、较昨日收盘 yield
    - futures（国债期货）：价格、价格点差、成交量 + 持仓量（增仓）、较昨日收盘价格
    🚨 方向映射（与现券相反）：期货价格上行=多、下行=空。
    """
    store = session_store
    parts: List[str] = []

    # 标的口径开关（现券=收益率%/bp；期货=价格/点差）
    is_futures = instrument_type == "futures"
    decimals = 3 if is_futures else 4
    value_suffix = "" if is_futures else "%"
    span_line = _price_line if is_futures else _bp_line

    # 预取 30min 数据（供"较昨日收盘"对比 + 30min 走势回顾复用）
    tag_30min = factor_tags.get("30min") or cleaned_tags.get("30min")
    df30 = _sorted_kline(store.get(tag_30min)) if (tag_30min and store.exists(tag_30min)) else None

    # ── 一、5min 时间轴 + 全天区间 + bp 算式 ──────────────────────
    tag_5min = cleaned_tags.get("5min")
    if tag_5min and store.exists(tag_5min):
        df5 = _sorted_kline(store.get(tag_5min))
        ohlc = _pick_ohlc_series(df5)
        labels = _pick_time_labels(df5)

        if ohlc is not None and len(ohlc["close"]) > 0:
            # 时间轴表（OHLC 四价，合并展示，午盘分割线）
            # open/high/low 任一缺失即降级回「时间 / 收益率(%)」两列（2026-10-16 补四价：
            # 供 intraday.md 的「① 振幅」与「③ 找形态」研判，此前只给收盘价导致形态无法辨认）
            has_ohl = all(
                k in ohlc and ohlc[k].notna().any() for k in ("open", "high", "low")
            )
            parts.append("## 5min K线时间轴（当日分时走势）")
            if has_ohl:
                parts.append("  时间       开        高        低        收")
                parts.append("  ───────────────────────────────────────────────")
            else:
                parts.append("  时间     价格" if is_futures else "  时间     收益率(%)")
                parts.append("  ─────────────────────")
            o_list = ohlc["open"].tolist() if has_ohl else []
            h_list = ohlc["high"].tolist() if has_ohl else []
            l_list = ohlc["low"].tolist() if has_ohl else []
            c_list = ohlc["close"].tolist()
            prev_hm = ""
            for i, hm in enumerate(labels):
                y = c_list[i] if i < len(c_list) else float("nan")
                if pd.isna(y):
                    continue
                if prev_hm and prev_hm[:2] == "12" and hm[:2] == "13":
                    parts.append("  ────────────── 午 盘 休 市 ──────────────")
                if has_ohl:
                    parts.append(
                        f"  {hm:<8} "
                        f"{_fmt_ohlc_cell(o_list[i], decimals):>8} "
                        f"{_fmt_ohlc_cell(h_list[i], decimals):>8} "
                        f"{_fmt_ohlc_cell(l_list[i], decimals):>8} "
                        f"{_fmt_ohlc_cell(y, decimals):>8}"
                    )
                else:
                    parts.append(f"  {hm:<8} {y:.{decimals}f}")
                prev_hm = hm
            parts.append("")

            # 全天区间 + 跨度算式（现券 bp / 期货价格点差）
            yv = ohlc["close"].dropna()
            if not yv.empty:
                y_min, y_max = float(yv.min()), float(yv.max())
                parts.append(
                    f"全天区间（收盘口径）：{y_min:.{decimals}f}{value_suffix} ~ "
                    f"{y_max:.{decimals}f}{value_suffix}（跨度{span_line(y_max, y_min)}）"
                )

                # 触及口径：从 OHLC 高/低列取盘中极值（供日内高/低点判断，2026-10-19 补）
                if has_ohl:
                    hi_v = float(ohlc["high"].max())
                    lo_v = float(ohlc["low"].min())
                    parts.append(
                        f"触及口径（开/高/低/收）：盘中最高 {hi_v:.{decimals}f}{value_suffix}、"
                        f"最低 {lo_v:.{decimals}f}{value_suffix}（跨度{span_line(hi_v, lo_v)}）"
                    )

                # 现价（工作流取数时点）：供交易建议表「现价」列直接引用（2026-11-17 新增）
                parts.append(
                    f"现价（5min最新收盘，工作流取数时点）："
                    f"{float(yv.iloc[-1]):.{decimals}f}{value_suffix}"
                )

                # 较昨日收盘对比（从 30min K线推导，上一交易日最后一根收盘）
                prev_close = _prev_close_from_30min(df30)
                first_y = float(yv.iloc[0])
                if prev_close is not None:
                    delta = first_y - prev_close
                    direction = "上行" if delta > 0 else ("下行" if delta < 0 else "持平")
                    parts.append(
                        f"较昨日收盘{prev_close:.{decimals}f}{value_suffix}："
                        f"{direction} {span_line(first_y, prev_close)}"
                    )
                else:
                    parts.append("较昨日收盘：昨日收盘数据不可用")

                # 量能（现券 Gvn/Tkn + 成交笔数；期货 成交量 + 持仓量 + 增减仓）
                if is_futures:
                    volume_total, oi_latest, oi_delta = _read_volume_oi_from_kline(df5, df30)
                    pieces = []
                    if volume_total is not None:
                        pieces.append(f"成交量 {volume_total}手")
                    if oi_latest is not None:
                        pieces.append(f"持仓量 {oi_latest}手")
                    if oi_delta is not None:
                        change = "增" if oi_delta > 0 else ("减" if oi_delta < 0 else "持平")
                        pieces.append(f"较昨{change} {abs(oi_delta)}手")
                    if pieces:
                        parts.append("成交与持仓：" + "，".join(pieces))
                    else:
                        parts.append("成交与持仓：成交量/持仓量数据不可用")
                else:
                    trade_total = _read_trade_total(df5)
                    gvn_tkn = _read_gvn_tkn_from_kline(df5)
                    if gvn_tkn is not None:
                        n_gvn, n_tkn, ratio = gvn_tkn
                        parts.append(
                            f"累计成交：{trade_total}笔（Gvn {n_gvn}/Tkn {n_tkn}={ratio}）"
                        )
                    else:
                        parts.append(f"累计成交：{trade_total}笔（Gvn ?/Tkn ?（数据不可用））")
                parts.append("")
        else:
            parts.append("## 5min K线时间轴：（无有效价格数据）\n" if is_futures else "## 5min K线时间轴：（无有效收益率数据）\n")
    else:
        parts.append("## 5min K线时间轴：（5min K线数据缺失）\n")

    # ── 二、30min 走势回顾 ──────────────────────────────────────
    # 数据源优先级：factor_tags["30min"]（merged 表，含原始K线列 + 因子列）→
    #              cleaned_tags["30min"]（兜底，factor_tag 缺失或未含原始列时）
    # 复用上文预取的 df30（与"较昨日收盘"同一数据源）。
    if df30 is not None:
        y30 = _pick_yield_series(df30)
        labels30 = _pick_time_labels(df30)
        if y30 is not None and y30.notna().sum() > 0:
            parts.append(
                "## 30min K线价格走势回顾（关键高低点）"
                if is_futures else "## 30min K线走势回顾（关键高低点）"
            )
            yv30 = y30.dropna()
            hi_idx = yv30.idxmax()
            lo_idx = yv30.idxmin()
            hi_t = labels30[list(y30.index).index(hi_idx)] if hi_idx in y30.index else "?"
            lo_t = labels30[list(y30.index).index(lo_idx)] if lo_idx in y30.index else "?"
            parts.append(
                f"  最高：{float(yv30.max()):.{decimals}f}{value_suffix}（{hi_t}）  "
                f"最低：{float(yv30.min()):.{decimals}f}{value_suffix}（{lo_t}）  "
                f"波幅{span_line(float(yv30.max()), float(yv30.min()))}"
            )
            # 现价（工作流取数时点）：供交易建议表「现价」列直接引用（2026-11-17 新增）
            parts.append(
                f"  现价（30min最新收盘，工作流取数时点）："
                f"{float(yv30.iloc[-1]):.{decimals}f}{value_suffix}"
            )
            parts.append("")
        else:
            parts.append(
                "## 30min K线价格走势回顾：（无有效价格数据）\n"
                if is_futures else "## 30min K线走势回顾：（无有效收益率数据）\n"
            )

    # ── 三、30min 因子IC排名（IC来源：memory_rankings 历史分析指标）──
    parts.append("## 因子IC排名（30min）")
    freq = "30min"
    label = FREQ_DISPLAY_MAP.get(freq, freq)
    mem_text = memory_rankings.get(freq)
    if mem_text:
        parts.append(f"### {label}（📚 因子记忆历史分析指标）")
        parts.append(mem_text)
        parts.append("")
        # 信号值链路（2026-09-17 补齐，骨架§六"IC来源与信号值计算"）：
        # 信号值 = 历史IC（memory_ic_maps，因子记忆最新档案）× 因子当前值（本次30min现算末行）
        hist_ic = (memory_ic_maps or {}).get(freq) or {}
        if hist_ic:
            factor_current_values = _read_factor_current_values(store, factor_tags.get(freq))
            matched = [
                {"name": name, "ic": ic}
                for name, ic in hist_ic.items()
                if name in factor_current_values
            ]
            if matched:
                parts.append(f"### {label} 因子信号表（信号值 = 历史IC × 当期值，按|历史IC|降序）")
                parts.append("  （IC值列=因子记忆历史档案IC；当前值列=本次30min现算因子值末行）")
                parts.append(_render_ic_signal_table(matched, factor_current_values, price_type))
                unmatched = [n for n in hist_ic if n not in factor_current_values]
                if unmatched:
                    parts.append(
                        f"  ⚠️ {len(unmatched)} 个因子有历史IC但本次无当期值，未入表："
                        f"{'、'.join(unmatched[:10])}{' 等' if len(unmatched) > 10 else ''}"
                    )
                parts.append("")
            else:
                parts.append(
                    "⚠️ 历史IC因子与本次30min因子当期值无交集（因子计算失败或因子名不匹配），"
                    "无法计算 信号值=历史IC×当期值，因子仅作历史IC参考\n"
                )
    else:
        # memory 未命中：回退使用本次 IC 评估（period_results）
        eval_data = next(
            (pr for pr in period_results
             if pr.get("frequency") == freq and pr.get("evaluations")),
            None,
        )
        if eval_data:
            parts.append(f"### {label}（⚠️ memory 未命中，回退本次重算 IC 评估）")
            evaluations = eval_data.get("evaluations", [])
            factor_current_values = _read_factor_current_values(store, factor_tags.get(freq))
            ic_table = _render_ic_signal_table(evaluations, factor_current_values, price_type)
            parts.append(ic_table)
            parts.append("")
        else:
            parts.append(f"### {label}：（无因子记忆结论且未重算，请先跑因子分析）\n")

    summary = "\n".join(parts)
    print(f"[OK] 日内数据摘要构建完成（{len(summary)} 字符）")
    return summary
