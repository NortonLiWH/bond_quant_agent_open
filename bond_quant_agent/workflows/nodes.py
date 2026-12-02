# -*- coding: utf-8 -*-
"""
可复用 StateGraph 节点函数

NodeFactory 持有工具实例和 SessionStore 引用，
生成各节点函数供 StateGraph 使用。

节点内部直接调用 Track B Tool 工作单元（通过 ToolRegistry 获取），
不经过 LLM Function Calling。
"""

from pathlib import Path
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from bond_quant_agent.workflows.constants import (
    FREQ_DISPLAY_MAP,
    FREQ_TO_KLINE_TYPE,
    ANALYSIS_TYPE_RANGE_MAP,
    INTRADAY_30MIN_TRADING_DAYS,
    build_tag,
)
from bond_quant_agent.workflows.state import AnalysisState
from bond_quant_agent.tools.output.data_extractor import (
    extract_data_summary,
)
from bond_quant_agent.tools.factor import factor_combo_store as _combo_store


# analysis_type -> 工作流组合槽名（决定该工作流消费哪份因子组合）
_ANALYSIS_SLOT_MAP = {
    "factor_analysis": "factor_analysis",
    "daily_technical": "technical_analysis",
    "futures_technical": "futures_technical_analysis",
    "intraday": "intraday_analysis",
    "futures_intraday": "futures_intraday_analysis",
}


def resolve_slot_combo(analysis_type: str, freq: str = None):
    """按工作流属性读取其组合槽绑定的因子组合，返回 (combo_id, factor_names)。

    支持按频率分绑（技术分析 / 期货技术分析配置了按频率槽，且为强制绑定语义；不设整体槽）：
    - 按频率槽（如 technical_analysis:daily / futures_technical_analysis:30min）已配置时
      只认该槽，未绑定返回 (None, None)，由工具入口/compute_factors 拦截并提示用户，
      不回退整体槽；
    - 未配置按频率槽的工作流（factor_analysis）沿用整体槽，未绑定回退到全量因子；
    - 现券日内（intraday）与期货日内（futures_intraday）同为整体槽但**强制绑定**，
      未绑定返回 (None, None)，由工具入口/compute_factors 拦截，不兜底。
    """
    slot = _ANALYSIS_SLOT_MAP.get(analysis_type)
    if slot is None:
        return None, None

    def _load(combo_id):
        if not combo_id:
            return None, None
        combo = _combo_store.get_combo(combo_id)
        if combo is None:
            return None, None
        return combo_id, [r["name"] for r in combo.get("roster", [])]

    if freq:
        per_freq = f"{slot}:{freq}"
        try:
            combo_id = _combo_store.get_slot_binding(per_freq)
        except ValueError:
            pass  # 该工作流未配置按频率槽 → 沿用整体槽
        else:
            # 按频率槽已配置：强制绑定语义，未绑定不回退整体槽
            return _load(combo_id)

    try:
        combo_id = _combo_store.get_slot_binding(slot)
    except ValueError:
        return None, None
    return _load(combo_id)


# 模板文件目录
_TEMPLATES_DIR = Path(__file__).parent.parent.parent / "Database" / "templates"

# 模板类型 → 文件名映射
_TEMPLATE_FILES = {
    "daily_technical": "daily_technical.md",
    "intraday": "intraday.md",
    "futures_intraday": "futures_intraday.md",
    "factor_analysis": "factor_analysis.md",
    "futures_technical": "futures_technical.md",
}


def _compute_date_range(
    frequency: str,
    analysis_type: str,
    current_datetime: Optional[str],
    date_range_override: Optional[Dict[str, str]],
    instrument_type: str = "bond",
) -> Tuple[Optional[str], Optional[str]]:
    """计算单个频率的 (start_datetime, end_datetime)

    优先级：
    1. date_range_override（用户指定）→ 所有频率统一使用用户日期
    2. intraday（开盘到最新）→ start = 当日开盘时间, end = current_datetime
       - 现券（bond）：08:30 开盘，收盘兜底 15:00
       - 国债期货（futures）：09:30 开盘，收盘兜底 15:15
    3. 工作流默认范围表 → end = current_datetime, start = end - (N-1) 天（含首尾）
    4. 默认表无该频率 → 返回 (None, None)，由 dm_api 拦截询问用户

    Args:
        frequency:           通用频率（如 "30min"、"daily"）
        analysis_type:       分析类型（用于选择默认范围表）
        current_datetime:    当前时间字符串（YYYY-MM-DD HH:MM:SS）
        date_range_override: 用户指定的 {"start": "...", "end": "..."} 或 None
        instrument_type:     标的类型："bond"（现券，默认）| "futures"（国债期货）

    Returns:
        (start_datetime, end_datetime)，格式 YYYY-MM-DD HH:MM:SS
    """
    # 1. 用户覆盖
    if date_range_override:
        start = date_range_override.get("start") or None
        end = date_range_override.get("end") or None
        # 补全时分秒，便于 dm_api 一致处理
        if start and len(start) == 10:
            start = f"{start} 00:00:00"
        if end and len(end) == 10:
            end = f"{end} 23:59:59"
        return start, end

    # 无当前时间则无法推算默认范围
    if not current_datetime:
        return None, None

    try:
        ref_end = datetime.strptime(current_datetime[:19], "%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError):
        return None, None

    range_table = ANALYSIS_TYPE_RANGE_MAP.get(analysis_type, {})
    spec = range_table.get(frequency)

    # 2. 日内：开盘到最新（现券 08:30 开盘 / 国债期货 09:30 开盘）
    if spec == "intraday":
        is_futures = instrument_type == "futures"
        start = ref_end.replace(
            hour=9 if is_futures else 8,
            minute=30 if is_futures else 30,
            second=0,
            microsecond=0,
        )
        # 防御：如果 ref_end 早于开盘时间（时间解析异常导致 00:00:00），
        # 用当日收盘时间兜底，避免 end < start 返回 0 条数据
        if ref_end <= start:
            ref_end = ref_end.replace(
                hour=15,
                minute=15 if is_futures else 0,
                second=0,
                microsecond=0,
            )
        return start.strftime("%Y-%m-%d %H:%M:%S"), ref_end.strftime("%Y-%m-%d %H:%M:%S")

    # 3. 默认范围（自然日，含首尾）
    if isinstance(spec, int):
        start_dt = ref_end - timedelta(days=spec - 1)
        return start_dt.strftime("%Y-%m-%d %H:%M:%S"), ref_end.strftime("%Y-%m-%d %H:%M:%S")

    # 4. 默认表无该频率
    return None, None


def _trim_to_trading_days(df, n: int):
    """将K线 DataFrame 裁剪为最近 n 个交易日（含最新日）的数据

    交易日 = 数据中实际出现的日期（K线有数据即有交易），不依赖交易日历。
    用于日内工作流 30min K线（2026-09-09 扩容）：先按自然日宽窗口拉取
    （覆盖周末/节假日），再按数据实际交易日裁剪，保证恰好覆盖最近 n 个交易日
    ——旧逻辑按自然日倒推 5 天，遇周末实际仅约 3 个交易日。

    日期列优先级：date（dm_api 标准化列，datetime）→ issue_date（原始列，
    兼容毫秒时间戳/字符串）。无法识别日期列或裁剪异常时返回原 DataFrame
    （防御：裁剪失败不中断工作流，仅打印告警）。
    """
    if df is None or df.empty or not n or n <= 0:
        return df
    import pandas as pd
    try:
        if "date" in df.columns:
            days = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
        elif "issue_date" in df.columns:
            col = df["issue_date"]
            if pd.api.types.is_integer_dtype(col) or pd.api.types.is_float_dtype(col):
                # 毫秒时间戳（UTC）→ 北京时间日期，与 dm_api 标准化口径一致
                days = pd.to_datetime(col, unit="ms", errors="coerce").dt.normalize() + pd.Timedelta(hours=8)
            else:
                days = pd.to_datetime(col, errors="coerce").dt.normalize()
        else:
            return df
        trading_days = sorted(days.dropna().unique())
        if not trading_days:
            return df
        keep = set(trading_days[-n:])
        mask = days.isin(keep).fillna(False)
        trimmed = df[mask].reset_index(drop=True)
        if len(trimmed) < len(df):
            print(f"[StateGraph] 30min 交易日裁剪：保留最近 {len(keep)} 个交易日，"
                  f"{len(df)} 行 → {len(trimmed)} 行")
        return trimmed
    except Exception as e:
        print(f"[WARN] 交易日裁剪失败，保留原始宽窗口数据：{e}")
        return df


def _parse_current_datetime(time_info: str) -> Optional[str]:
    """从 get_current_time 返回的字符串中解析出标准 YYYY-MM-DD HH:MM:SS

    get_current_time 返回的文本格式为「日期：2026-07-29，时间：15:30:00，星期：星期二」，
    日期与时间之间用中文逗号分隔。本函数独立搜索日期和时间模式，不依赖固定分隔符，
    兼容空格、T、中文逗号等任意分隔格式。
    """
    if not time_info:
        return None
    import re
    # 独立搜索日期和时间（兼容中文逗号、空格、T 等任意分隔符）
    m_date = re.search(r'(\d{4}-\d{2}-\d{2})', time_info)
    m_time = re.search(r'(\d{2}:\d{2}(?::\d{2})?)', time_info)
    if not m_date:
        return None
    date_part = m_date.group(1)
    time_part = m_time.group(1) if m_time else "00:00:00"
    if time_part.count(":") == 1:
        time_part += ":00"
    return f"{date_part} {time_part}"


def _load_template(template_type: str) -> str:
    """加载报告模板文件"""
    filename = _TEMPLATE_FILES.get(template_type)
    if not filename:
        raise ValueError(f"未知模板类型: {template_type}，可选: {list(_TEMPLATE_FILES.keys())}")
    filepath = _TEMPLATES_DIR / filename
    if not filepath.exists():
        raise FileNotFoundError(f"模板文件不存在: {filepath}")
    return filepath.read_text(encoding="utf-8")


class NodeFactory:
    """节点工厂 — 持有工具实例和 SessionStore，生成 StateGraph 节点函数

    Usage:
        factory = NodeFactory(registry, session_store)
        graph = build_technical_analysis_graph(factory)
    """

    def __init__(self, registry, session_store):
        """
        Args:
            registry: ToolRegistry 实例（用于获取 Track B 工具）
            session_store: SessionStore 实例
        """
        self.registry = registry
        self.session_store = session_store

    def _get_tool(self, name: str):
        """从 Registry 获取工具实例"""
        tool = self.registry.get(name)
        if tool is None:
            raise RuntimeError(f"Registry 中不存在工具 '{name}'")
        return tool

    # ------------------------------------------------------------------
    # 节点函数
    # ------------------------------------------------------------------

    def resolve_time(self, state: AnalysisState) -> dict:
        """节点：获取当前时间，并解析为 current_datetime 供日期范围计算"""
        try:
            handle = self.registry.get("get_current_time")
            if handle is None:
                # fallback: 直接 import 原始 @tool 并包装为 ToolHandle
                from bond_quant_agent.tools.market.current_time_native import get_current_time
                from bond_quant_agent.tools.base import ToolHandle
                handle = ToolHandle.from_native_tool(get_current_time)
            result = handle.invoke()
            if not result.success:
                return {"error": f"获取时间失败: {result.error or result.message}"}
            # @tool 返回字符串，ToolHandle 包装为 ToolResult，从 message 提取
            time_info = result.message
            # 解析出标准 YYYY-MM-DD HH:MM:SS，供 fetch_kline 计算日期范围
            current_datetime = _parse_current_datetime(time_info)
            return {"time_info": time_info, "current_datetime": current_datetime}
        except Exception as e:
            return {"error": f"获取时间失败: {e}"}

    def fetch_kline(self, state: AnalysisState) -> dict:
        """节点：循环各频率调用 dm_api 获取K线数据，写入 SessionStore

        每个频率按 _compute_date_range 计算 start/end_datetime，并传给 dm_api；
        freq → kline_type 代码的转换仅在此处（DM_API 调用边界）发生。

        缓存策略（use_cache 参数由 LLM 决定）：
        - use_cache=False（默认）：总是调 dm_api 拉最新数据（安全优先）
        - use_cache=True 且 SS 命中带日期范围的 tag：复用缓存，跳过 API 调用
        tag 格式含日期范围后缀，不同范围不命中同一缓存。
        """
        if state.get("error"):
            return {}

        # 标的类型分支：期货合约改走期货K线获取节点（futures_kline 数据源）
        # （prepare_factor_analysis_state 按 is_futures_code 识别期货代码并打 instrument_type 标记）
        if state.get("instrument_type") == "futures":
            return self.fetch_futures_kline(state)

        bond_code = state["bond_code"]
        frequencies = state["frequencies"]
        analysis_type = state.get("analysis_type", "")
        current_dt = state.get("current_datetime")
        override = state.get("date_range_override")
        use_cache = state.get("use_cache", False)
        store = self.session_store
        dm_api = self._get_tool("dm_api")

        data_tags = dict(state.get("data_tags", {}))
        period_results = list(state.get("period_results", []))

        # 数据源开关：local_kline_file 非空时，K线从本地文件读取而非调用 dm_api
        local_kline_file = state.get("local_kline_file")
        local_kline_df = None
        if local_kline_file:
            try:
                from bond_quant_agent.core.path_guard import resolve_read_path
                from bond_quant_agent.tools.data import data_loader as _dl
                local_kline_file = str(resolve_read_path(local_kline_file))
                local_kline_df = _dl.DataLoader().load_kline_local(local_kline_file)
                print(f"[StateGraph] 数据源=本地文件（{local_kline_file}），{len(local_kline_df)} 行")
            except Exception as e:
                return {"error": f"读取本地K线文件失败: {e}"}

        for freq in frequencies:
            label = FREQ_DISPLAY_MAP.get(freq, freq)
            # 计算日期范围（用户覆盖 > intraday > 工作流默认）
            dt_start, dt_end = _compute_date_range(
                freq, analysis_type, current_dt, override, state.get("instrument_type", "bond")
            )
            # tag 含日期范围后缀，确保不同范围不命中同一缓存
            kline_tag = build_tag(bond_code, freq, "bond_kline", date_range=(dt_start, dt_end))

            # 数据源开关分支：本地文件直接写缓存 tag，跳过 DM API 调用
            if local_kline_df is not None:
                if use_cache and store.exists(kline_tag):
                    print(f"[StateGraph CACHE] 本地数据源，LLM 声明复用缓存，{label} K线 tag='{kline_tag}'")
                else:
                    local_df = _trim_to_trading_days(
                        local_kline_df, INTRADAY_30MIN_TRADING_DAYS
                    ) if (analysis_type == "intraday" and freq == "30min") else local_kline_df
                    store.put(kline_tag, local_df, source="local_file", data_type="bond_kline", rows=len(local_df))
                    print(f"[StateGraph] 本地数据源，{label} K线写入 tag='{kline_tag}'")
                data_tags[freq] = kline_tag
                period_results.append({
                    "frequency": freq, "label": label,
                    "success": True, "kline_tag": kline_tag, "source": "local_file",
                })
                continue

            # 缓存判定：use_cache=True 且 SS 命中才复用
            if use_cache and store.exists(kline_tag):
                print(f"[StateGraph CACHE] LLM 声明复用缓存，{label} K线 tag='{kline_tag}'")
            else:
                # use_cache=False 或 SS 未命中 → 调 dm_api 拉最新
                # 通用频率 → DM_API kline_type 代码（仅此处转换）
                kt_code = FREQ_TO_KLINE_TYPE.get(freq, freq)
                print(f"[StateGraph] {label}K线 日期范围: {dt_start} ~ {dt_end}")
                try:
                    result = dm_api.invoke(
                        data_type="bond_kline",
                        security_id_list=[bond_code],
                        kline_type=kt_code,
                        start_datetime=dt_start or "",
                        end_datetime=dt_end or "",
                    )
                    if not result.success:
                        err = f"获取{label}K线失败：{result.error or result.message}"
                        period_results.append({
                            "frequency": freq, "label": label,
                            "success": False, "error": err,
                        })
                        continue
                    # dm_api 内部用旧格式 tag put 了数据，取出后用带日期范围的新 tag 重新 put
                    if result.data and isinstance(result.data, dict):
                        actual_tag = result.data.get("data_tag", "")
                        if actual_tag and actual_tag != kline_tag and store.exists(actual_tag):
                            df = store.get(actual_tag)
                            # 时序规范化（2026-10-20）：DM API 返回 K 线为**降序**（最新在前），
                            # 原样入缓存会让下游「按行序消费」的环节整体逆序——日内 5min 时间轴
                            # 与网页全景 K线图倒序、30min 高低点时间标注错位、摘要「午盘休市」
                            # 分隔线失效（其判断依赖"上一行 12:xx、本行 13:xx"）。统一在入缓存前
                            # 按时间升序（复用 resolve_time_series：issue_date+issue_time 合成）
                            from bond_quant_agent.tools.data.data_loader import normalize_time_order
                            df, _tinfo = normalize_time_order(df)
                            if _tinfo["status"] == "unsorted_fixed":
                                print(f"[StateGraph] {label}K线按时间升序重排（{_tinfo['time_source']}）")
                            # 日内工作流 30min：宽窗口拉取后按交易日裁剪（2026-09-09 扩容，
                            # 2026-10-26 扩至最近 13 个交易日，保证 60 根窗口因子可用）
                            if analysis_type == "intraday" and freq == "30min":
                                df = _trim_to_trading_days(df, INTRADAY_30MIN_TRADING_DAYS)
                            store.put(kline_tag, df, source="dm_api", data_type="bond_kline", rows=len(df))
                except Exception as e:
                    period_results.append({
                        "frequency": freq, "label": label,
                        "success": False, "error": str(e),
                    })
                    continue

            data_tags[freq] = kline_tag
            period_results.append({
                "frequency": freq, "label": label,
                "success": True, "kline_tag": kline_tag,
            })

        # 健壮性守卫：全部频率均拉数失败时显式报错终止，避免"空成功"误导下游
        # （此前拉数失败仅记入 period_results 不中止工作流，下游组装空摘要仍返回成功，
        #   曾致 Agent 连续 3 次空转后才定位到数据源问题，2026-09-04）
        if not data_tags and any(not p.get("success") for p in period_results):
            errors = "；".join(p.get("error", "") for p in period_results if not p.get("success"))
            return {
                "data_tags": data_tags,
                "period_results": period_results,
                "error": f"K线数据获取全部失败：{errors}",
            }

        return {
            "data_tags": data_tags,
            "period_results": period_results,
        }

    def fetch_futures_kline(self, state: AnalysisState) -> dict:
        """节点（期货专用）：循环各频率调用 futures_kline API 获取K线数据

        缓存策略（use_cache 参数由 LLM 决定）：
        - use_cache=False（默认）：总是调 dm_api 拉最新数据（安全优先）
        - use_cache=True 且 SS 命中带日期范围的 tag：复用缓存，跳过 API 调用
        tag 格式含日期范围后缀，不同范围不命中同一缓存。
        """
        if state.get("error"):
            return {}

        futures_code = state["bond_code"]  # state 中复用 bond_code 字段
        frequencies = state["frequencies"]
        analysis_type = state.get("analysis_type", "")
        current_dt = state.get("current_datetime")
        override = state.get("date_range_override")
        use_cache = state.get("use_cache", False)
        store = self.session_store
        dm_api = self._get_tool("dm_api")

        data_tags = dict(state.get("data_tags", {}))
        period_results = list(state.get("period_results", []))

        for freq in frequencies:
            label = FREQ_DISPLAY_MAP.get(freq, freq)
            # 计算日期范围（用户覆盖 > intraday > 工作流默认）
            dt_start, dt_end = _compute_date_range(
                freq, analysis_type, current_dt, override, state.get("instrument_type", "futures")
            )
            # tag 含日期范围后缀，确保不同范围不命中同一缓存
            kline_tag = build_tag(futures_code, freq, "futures_kline", date_range=(dt_start, dt_end))

            # 缓存判定：use_cache=True 且 SS 命中才复用
            if use_cache and store.exists(kline_tag):
                print(f"[StateGraph CACHE] LLM 声明复用缓存，{label} 期货K线 tag='{kline_tag}'")
            else:
                # use_cache=False 或 SS 未命中 → 调 dm_api 拉最新
                kt_code = FREQ_TO_KLINE_TYPE.get(freq, freq)
                print(f"[StateGraph] {label}期货K线 日期范围: {dt_start} ~ {dt_end}")
                try:
                    result = dm_api.invoke(
                        data_type="futures_kline",
                        security_id_list=[futures_code],
                        kline_type=kt_code,
                        start_datetime=dt_start or "",
                        end_datetime=dt_end or "",
                    )
                    if not result.success:
                        err = f"获取{label}期货K线失败：{result.error or result.message}"
                        period_results.append({
                            "frequency": freq, "label": label,
                            "success": False, "error": err,
                        })
                        continue
                    # dm_api 内部用旧格式 tag put 了数据，取出后用带日期范围的新 tag 重新 put
                    if result.data and isinstance(result.data, dict):
                        actual_tag = result.data.get("data_tag", "")
                        if actual_tag and actual_tag != kline_tag and store.exists(actual_tag):
                            df = store.get(actual_tag)
                            # 时序规范化（与债券 fetch_kline 同口径，2026-10-22 补齐期货分支）：
                            # DM API 返回 K 线为降序，原样入缓存会让 5min 时间轴/全景图逆序、
                            # 30min 高低点时间标注错位；入缓存前统一按时间升序重排
                            from bond_quant_agent.tools.data.data_loader import normalize_time_order
                            df, _tinfo = normalize_time_order(df)
                            if _tinfo["status"] == "unsorted_fixed":
                                print(f"[StateGraph] {label}期货K线按时间升序重排（{_tinfo['time_source']}）")
                            # 期货日内 30min：宽窗口拉取后按交易日裁剪到最近 13 个交易日
                            if analysis_type == "intraday" and freq == "30min":
                                df = _trim_to_trading_days(df, INTRADAY_30MIN_TRADING_DAYS)
                            store.put(kline_tag, df, source="dm_api", data_type="futures_kline", rows=len(df))
                except Exception as e:
                    period_results.append({
                        "frequency": freq, "label": label,
                        "success": False, "error": str(e),
                    })
                    continue

            data_tags[freq] = kline_tag
            period_results.append({
                "frequency": freq, "label": label,
                "success": True, "kline_tag": kline_tag,
            })

        # 健壮性守卫：全部频率均拉数失败时显式报错终止（同 fetch_kline，2026-09-04）
        if not data_tags and any(not p.get("success") for p in period_results):
            errors = "；".join(p.get("error", "") for p in period_results if not p.get("success"))
            return {
                "data_tags": data_tags,
                "period_results": period_results,
                "error": f"期货K线数据获取全部失败：{errors}",
            }

        return {"data_tags": data_tags, "period_results": period_results}

    def clean_data(self, state: AnalysisState) -> dict:
        """节点：循环各周期调用 data_cleaner 清洗数据，写入 SessionStore"""
        if state.get("error"):
            return {}

        store = self.session_store
        cleaner = self._get_tool("data_cleaner")
        data_tags = state.get("data_tags", {})
        cleaned_tags = dict(state.get("cleaned_tags", {}))
        o_tags = dict(state.get("o_tags", {}))
        period_results = list(state.get("period_results", []))
        # 缓存复用策略由 LLM 通过 use_cache 统一决定（与 fetch_kline 一致）
        use_cache = state.get("use_cache", False)

        from bond_quant_agent.tools.data import o_layer_store

        code = str(state.get("bond_code", "") or "").split('.')[0]
        price_type = state.get("price_type", "net_price") or "net_price"

        for freq, kline_tag in data_tags.items():
            label = FREQ_DISPLAY_MAP.get(freq, freq)
            cleaned_tag = f"{kline_tag}:cleaned"

            # 缓存复用：仅当 LLM 声明复用缓存（use_cache=True）且 SS 命中时复用；
            # use_cache=False（用户要最新）时，即使缓存存在也强制重洗，读取上游新拉的原始数据
            cached = bool(use_cache and store.exists(cleaned_tag))
            if cached:
                print(f"[StateGraph CACHE] {label} 清洗数据已存在，tag='{cleaned_tag}'")
            else:
                try:
                    # clip_outliers=False（2026-10-12 用户定标·方案A）：行情价格/收益率是市场
                    # 事实，IQR 剪裁会把趋势高低点（真实成交）压回边界成常数（曾致日K收盘价
                    # 多日僵在同一值），分析类清洗仅做空白行剔除/列名清理/类型转换，
                    # 异常值只检测记录、不改写数值（与 ML 侧 2026-09-18 定标口径一致）
                    result = cleaner.invoke(data_tag=kline_tag, clip_outliers=False)
                    if result.success and result.data and isinstance(result.data, dict):
                        actual_cleaned = result.data.get("data_tag", "")
                        if actual_cleaned:
                            cleaned_tag = actual_cleaned
                    elif not result.success:
                        print(f"[StateGraph WARN] {label} 清洗失败，使用原始数据: {result.error}")
                        cleaned_tag = kline_tag
                except Exception as e:
                    print(f"[StateGraph WARN] {label} 清洗异常，使用原始数据: {e}")
                    cleaned_tag = kline_tag

            # ── O 层落盘（所有工作流共用；C/F 只从 O 读取）──────────────
            try:
                raw_df = store.get(cleaned_tag)
                o_df, validation, persist_info = o_layer_store.prepare_dataframe(
                    raw_df, price_type=price_type,
                    code=code or None, period=freq,
                    required_rows=None, persist=bool(code), source='clean_data',
                )
                if validation['status'] == 'reject':
                    _bad = [f"[{c['rule']}] {c['name']}：{c['detail']}"
                            for c in validation.get('checks', []) if c['status'] == 'reject']
                    return {
                        "error": (
                            f"{label} 周期数据检验未通过（O 层）：" + "；".join(_bad)
                            + ("；建议：" + "；".join(validation.get('notes', [])) if validation.get('notes') else "")
                        )
                    }
                if validation['status'] == 'warn':
                    print(f"[StateGraph WARN] {label} O 层检验有警告，已记录并继续")
                o_tag = o_layer_store.dataset_tag(code, freq, price_type) if code else f"o:{freq}:{price_type}"
                store.put(o_tag, o_df, source='o_layer', validation=validation.get('status'))
                cleaned_tags[freq] = cleaned_tag
                o_tags[freq] = o_tag
                if persist_info and persist_info.get('persisted'):
                    print(f"[StateGraph O] {label} 原始数据落盘：{persist_info.get('rows')} 行，"
                          f"批次 {persist_info.get('dataset_id')}")
            except Exception as e:
                print(f"[StateGraph WARN] {label} O 层落盘失败，回退清洗数据继续：{e}")
                cleaned_tags[freq] = cleaned_tag

        return {"cleaned_tags": cleaned_tags, "o_tags": o_tags, "period_results": period_results}

    def compute_factors(self, state: AnalysisState) -> dict:
        """节点：循环各周期调用 factor_pool 计算因子 + 查询 factor_memory 获取历史分析指标

        统一处理日度/日内/因子分析三种场景：
        - 日度（daily_technical）：3 频率全量重算因子值+IC，查 memory 获取历史IC供对比。
          extract_data_summary 走 _extract_factor_oriented(daily_technical) 路径，
          输出因子当前值 + IC信号表（含信号值/方向，信号值 = IC × 因子当前值）
        - 日内（intraday）：跳过 5min（仅取K线数据），30min 全量重算因子值+IC，
          查 memory 获取历史IC作为分析指标来源（日内不使用本次IC）
        - 因子分析（factor_analysis）：默认单周期（30min，30天范围）全量重算，查 memory 供对比。
          extract_data_summary 走 _extract_factor_oriented(factor_analysis) 路径，
          **只输出评价指标**（IC/Rank IC/多空收益/评级），不输出因子值/信号值/方向
          ——因子数值仅作为评价指标的输入，不直接传 LLM

        factor 计算与 IC 评估已与原生因子组合解耦（组合化）：按 analysis_type + 频率读槽绑定的组合
        （技术分析/期货技术分析按频率分绑，各自 :daily / :30min，强制绑定、未绑定即报错不兜底；
        其余工作流沿用整体槽），以该组合为分析对象计算因子值并统一评 IC
        （所有被计算的因子均评 IC，原生/Alpha158 一视同仁）；
        无槽绑定回退 factor_pool 默认（"all"=全部注册因子，向后兼容，仅限非技术分析工作流）。
        memory 查询结果写入 memory_rankings（文本）与 memory_ic_maps（历史IC结构化映射，按|IC|降序），
        供 extract_data_summary 做新旧对比 / 日内信号值计算（信号值 = 历史IC × 因子当前值）。

        日内 5min 不做因子计算：5min 仅作为K线数据表供 data_extractor 提取时间轴/Gvn-Tkn，
        量化因子分析只针对 30min。
        """
        if state.get("error"):
            return {}

        bond_code = state.get("bond_code", "")
        analysis_type = state.get("analysis_type", "")
        instrument_type = state.get("instrument_type", "bond")
        store = self.session_store
        factor_tool = self._get_tool("factor_pool")
        cleaned_tags = state.get("cleaned_tags", {})
        o_tags = state.get("o_tags", {})
        factor_tags = dict(state.get("factor_tags", {}))
        memory_rankings = dict(state.get("memory_rankings", {}))
        memory_ic_maps = dict(state.get("memory_ic_maps", {}))
        price_type = state.get("price_type", "yield")
        period_results = list(state.get("period_results", []))
        # 缓存复用策略由 LLM 通过 use_cache 统一决定（与 fetch_kline 一致）
        use_cache = state.get("use_cache", False)

        # 日内分析：5min 不做因子计算（仅 30min 做量化因子分析）
        skip_freqs = {"5min"} if analysis_type == "intraday" else set()

        # 因子槽的标的判别门：期货日内使用**独立整体槽** futures_intraday_analysis
        # （2026-10-23 与期货技术分析解耦）；现券日内仍用整体槽 intraday_analysis。
        # 两者均为强制绑定语义（与工具入口预检查一致），不改 analysis_type，避免扩散分支
        slot_analysis_type = (
            "futures_intraday"
            if analysis_type == "intraday" and instrument_type == "futures"
            else analysis_type
        )

        for freq, cleaned_tag in cleaned_tags.items():
            if freq in skip_freqs:
                continue

            label = FREQ_DISPLAY_MAP.get(freq, freq)
            # C/F 只从 O 层读取；O tag 缺失时回退清洗数据（兼容旧 state）
            compute_tag = o_tags.get(freq, cleaned_tag)

            # 工作流组合槽：按 analysis_type + 频率读槽绑定的组合（P1 槽化）
            # 技术分析/期货技术分析按频率分绑（各自 :daily / :30min）且为强制绑定语义：
            # 未绑定时报错终止（工具入口已预检查，此处为直接调图的防御），不做任何兜底
            combo_id, combo_factor_names = resolve_slot_combo(slot_analysis_type, freq)
            if analysis_type == "daily_technical" and not combo_factor_names:
                return {
                    "error": (
                        f"技术分析 {label} 周期未绑定因子组合（槽 technical_analysis:{freq}）。"
                        f"请先调用 factor_lifecycle(action='switch_combo', slot='technical_analysis:{freq}', "
                        f"combo_id=<组合ID>) 绑定组合后重试，本工作流不做兜底运行。"
                    )
                }
            if analysis_type == "futures_technical" and not combo_factor_names:
                return {
                    "error": (
                        f"期货技术分析 {label} 周期未绑定因子组合（槽 futures_technical_analysis:{freq}）。"
                        f"请先调用 factor_lifecycle(action='switch_combo', slot='futures_technical_analysis:{freq}', "
                        f"combo_id=<组合ID>) 绑定组合后重试，本工作流不做兜底运行。"
                    )
                }
            # 日内分析（现券/期货）：整体槽均为强制绑定，未绑定报错终止（不兜底）
            if analysis_type == "intraday" and not combo_factor_names:
                slot_name = (
                    "futures_intraday_analysis"
                    if instrument_type == "futures"
                    else "intraday_analysis"
                )
                return {
                    "error": (
                        f"日内分析 {label} 周期未绑定因子组合（槽 {slot_name}）。"
                        f"请先调用 factor_lifecycle(action='switch_combo', slot='{slot_name}', "
                        f"combo_id=<组合ID>) 绑定组合后重试，本工作流不做兜底运行。"
                    )
                }
            # 组合化解耦：只要绑定了组合，就以该组合为分析对象（native/alpha158 一视同仁），
            # 不再区分工作流类型；无绑定仅 factor_analysis 回退全量（日内工作流已在上方拦截）
            # 缓存 tag 纳入槽身份，组合切换后新组合从零计算、不发散到旧缓存
            _slot_tag = f"{_ANALYSIS_SLOT_MAP.get(slot_analysis_type) or 'default'}:{combo_id or 'default'}"

            factor_tag = f"{compute_tag}:factors:{_slot_tag}"

            # 缓存复用：仅当 LLM 声明复用缓存（use_cache=True）且 SS 命中时复用；
            # use_cache=False（用户要最新）时，即使缓存存在也强制重算
            if use_cache and store.exists(factor_tag):
                print(f"[StateGraph CACHE] {label} 因子已存在，tag='{factor_tag}'")
                factor_tags[freq] = factor_tag
            else:
                try:
                    # 组合化：按槽解析的因子清单显式计算（含依赖闭包）；
                    # 无槽绑定回退到 factor_pool 默认（all=全部注册因子），保持向后兼容
                    compute_kwargs = {
                        "action": "compute",
                        "price_type": price_type,
                        "data_tag": compute_tag,
                    }
                    if combo_factor_names:
                        compute_kwargs["factor_names"] = ",".join(combo_factor_names)
                    result = factor_tool.invoke(**compute_kwargs)
                    if result.success and result.data:
                        factor_tag = result.data.get("data_tag", factor_tag)
                        factor_tags[freq] = factor_tag
                        # 将因子 IC 评估结果存入 period_results，供报告生成使用
                        evaluations = result.data.get("evaluations", [])
                        period_results.append({
                            "frequency": freq,
                            "label": label,
                            "metric_results": result.data.get("metric_results", []),
                            "factor_metadata": result.data.get("factor_metadata", []),
                            "metric_metadata": result.data.get("metric_metadata", []),
                            "evaluations": evaluations,
                            # 真实计数透传：factor_count=本轮实际计算数、evaluated_count=
                            # 实际完成IC评估数。factor_metadata 是注册表全量台账（175），
                            # 不能拿来冒充本轮口径；概览统计靠这两个字段区分真伪
                            "factor_count": result.data.get("factor_count", 0),
                            "evaluated_count": result.data.get("evaluated_count", 0),
                            "evaluation_errors": result.data.get("evaluation_errors", []),
                            "combo_id": combo_id,
                        })
                    else:
                        return {
                            "error": f"{label} 周期因子计算失败：{result.error or result.message}"
                        }
                except Exception as e:
                    return {"error": f"{label} 周期因子计算异常：{e}"}

            # 查询因子层获取历史分析指标（IC），写入 memory_rankings（文本）+ memory_ic_maps（结构化）
            # 日度：历史IC用于与本次IC新旧对比
            # 日内：历史IC作为分析指标来源（信号值 = 历史IC × 因子当前值，memory_ic_maps 供摘要渲染信号表）
            # 分层存档（2026-09-08）：员工通道改从因子层逐因子取最新档案（球员生涯视角，
            # 按当前绑定组合的因子清单检索 + price_type 口径过滤），不再经名录→快照链；
            # 输出契约不变（Top15+总数行文本段）。factor_names 为空（无绑定兜底）时渲染因子层全部因子
            try:
                from bond_quant_agent.tools.factor import factor_memory_native as _fmn
                mem_text, hist_ic_map = _fmn.query_factors_latest(bond_code, freq, combo_factor_names, price_type)
                if "暂无" not in mem_text:
                    memory_rankings[freq] = mem_text
                    if hist_ic_map:
                        # 历史IC结构化映射：日内摘要据此渲染 信号值 = 历史IC × 因子当前值（2026-09-17 补齐）
                        memory_ic_maps[freq] = hist_ic_map
                    print(f"[OK] {label} 因子层历史档案已获取（员工通道·逐因子最新，数值IC {len(hist_ic_map)} 个）")
                else:
                    print(f"[INFO] {label} 因子层暂无历史档案")
            except Exception as e:
                print(f"[StateGraph WARN] {label} 因子层查询失败 - {e}")

        return {
            "factor_tags": factor_tags,
            "period_results": period_results,
            "memory_rankings": memory_rankings,
            "memory_ic_maps": memory_ic_maps,
        }

    def load_template(self, state: AnalysisState) -> dict:
        """节点：根据 analysis_type 加载报告模板"""
        if state.get("error"):
            return {}

        analysis_type = state.get("analysis_type", "daily_technical")
        # 标的判别门：期货日内与现券日内共用 analysis_type="intraday"，
        # 模板按 instrument_type 切换（价格口径/成交量持仓量/期货方向映射）
        template_type = (
            "futures_intraday"
            if analysis_type == "intraday" and state.get("instrument_type") == "futures"
            else analysis_type
        )
        try:
            template = _load_template(template_type)
            print(f"[OK] 已加载报告模板：{template_type}")
            return {"template": template}
        except Exception as e:
            print(f"[StateGraph WARN] 加载模板失败: {e}")
            return {"error": f"加载模板失败: {e}"}

    def extract_data_summary_node(self, state: AnalysisState) -> dict:
        """节点（第1步）：从 SessionStore 缓存中提取数据摘要

        统一处理日度/日内/因子分析三种场景，由 extract_data_summary 根据
        analysis_type 和传入的数据表（factor_tags/cleaned_tags/
        memory_rankings/period_results）按固定规则提取：
        - 日度：遍历 factor_tags 提取因子值 + 本次IC评估表 + 历史IC对比
        - 日内：5min K线时间轴（OHLC 四价）/Gvn-Tkn/昨日对比 + 30min 因子值 + 历史IC排名
        - 因子分析：因子评估表（默认单周期 30min）+ 历史IC对比
        """
        if state.get("error"):
            return {}

        bond_code = state["bond_code"]
        analysis_type = state.get("analysis_type", "daily_technical")
        factor_tags = state.get("factor_tags", {})
        cleaned_tags = state.get("cleaned_tags", {})
        period_results = state.get("period_results", [])
        memory_rankings = state.get("memory_rankings", {})
        memory_ic_maps = state.get("memory_ic_maps", {})
        price_type = state.get("price_type", "yield")
        instrument_type = state.get("instrument_type", "bond")

        print(f"[INFO] 开始构建报告数据摘要（{analysis_type}，共 {len(factor_tags)} 个因子周期）...")

        data_summary = extract_data_summary(
            factor_tags=factor_tags,
            bond_code=bond_code,
            session_store=self.session_store,
            registry=self.registry,
            period_results=period_results,
            price_type=price_type,
            analysis_type=analysis_type,
            cleaned_tags=cleaned_tags,
            memory_rankings=memory_rankings,
            memory_ic_maps=memory_ic_maps,
            instrument_type=instrument_type,
        )

        return {"data_summary": data_summary}

    def load_knowledge(self, state: AnalysisState) -> dict:
        """节点（第2步）：加载领域知识、决策逻辑、跨会话历史分析

        对应全节点流程第2步：_inject_domain_knowledge + get_decision_logic + 历史分析。
        一次性加载第2层（准则层）、第3层（专业知识层）与跨会话历史分析
        （外部知识库，不挂层号）的全部内容，写入 state。
        """
        if state.get("error"):
            return {}

        from bond_quant_agent.memory.knowledge.knowledge import get_domain_knowledge
        from bond_quant_agent.memory.knowledge.guidelines import get_decision_logic

        bond_code = state["bond_code"]
        analysis_type = state.get("analysis_type", "daily_technical")

        # --- 第3层：领域知识 ---
        if analysis_type == "futures_technical" or state.get("instrument_type") == "futures":
            domain_knowledge = get_domain_knowledge("futures")
            print("[OK] 已加载期货领域知识（第3层·专业知识层）")
        else:
            domain_knowledge = get_domain_knowledge("bonds")
            print("[OK] 已加载债券领域知识（第3层·专业知识层）")

        # --- 第2层：决策逻辑（准则层）---
        decision_logic = get_decision_logic()
        print("[OK] 已加载决策逻辑（第2层·准则层）")

        # --- 跨会话历史分析（外部知识库，不挂层号）---
        analysis_history = self._load_analysis_history(bond_code)

        return {
            "domain_knowledge": domain_knowledge,
            "decision_logic": decision_logic,
            "analysis_history": analysis_history,
        }

    def _load_analysis_history(self, bond_code: str) -> str:
        """加载跨会话历史分析记录（外部知识库，不挂层号）

        从 FactMemory 查询该债券的历史分析记录。
        FactMemory 是持久化的分析历史，与 factor_memory（数据库·因子记忆）不同。
        """
        try:
            from bond_quant_agent.tools.infra.memory_manager import FactMemory
            fm = FactMemory()
            records = fm.query(bond_code=bond_code, limit=5)
            if not records:
                print("[INFO] 跨会话历史分析：暂无记录")
                return "（暂无跨会话历史分析记录）"

            lines = [f"📋 共 {len(records)} 条历史分析记录：\n"]
            for i, r in enumerate(records, 1):
                code = r.get("bond_code", "?")
                atype = r.get("analysis_type", "?")
                conclusion = r.get("conclusion", "")
                timestamp = r.get("timestamp", "")
                lines.append(f"{i}. {code} {atype} ({timestamp})")
                lines.append(f"   结论：{conclusion}")
                lines.append("")
            print(f"[OK] 已加载跨会话历史分析（{len(records)} 条记录）")
            return "\n".join(lines)
        except Exception as e:
            print(f"[StateGraph WARN] 跨会话历史分析加载失败: {e}")
            return f"（历史分析加载失败: {e}）"

    def assemble_context(self, state: AnalysisState) -> dict:
        """节点（第4步）：组装 StateGraph 完整上下文，返回给外层 LLM

        对应全节点流程第4步：将数据和数据摘要（数据表）、领域和准则知识（文本）、
        模板（Template）组装为"StateGraph的完整上下文"。

        本节点为纯组装，不调用任何工具或 LLM，仅将前序节点写入 state 的各字段
        拼装为完整上下文文本，写入 state["report"]。
        """
        if state.get("error"):
            return {}

        template = state.get("template", "")
        data_summary = state.get("data_summary", "")
        domain_knowledge = state.get("domain_knowledge", "")
        decision_logic = state.get("decision_logic", "")
        analysis_history = state.get("analysis_history", "")
        time_info = state.get("time_info", "")

        report_input = (
            f"## 报告模板（Template）\n{template}\n\n"
            f"## 数据摘要（数据表）\n{data_summary}\n\n"
            f"## 领域知识（第3层·专业知识层）\n{domain_knowledge}\n\n"
            f"## 跨会话历史分析（外部知识库·经验档案）\n{analysis_history}\n\n"
            f"## 决策逻辑（第2层·准则层）\n{decision_logic}\n\n"
            f"## 时间信息\n{time_info}\n"
        )

        print(f"[OK] StateGraph 完整上下文组装完成（{len(report_input)} 字符）")
        return {"report": report_input}

    def assemble_data_context(self, state: AnalysisState) -> dict:
        """节点：组装 GraphResult（数据摘要 + 报告模板 + 时间信息）

        日内 Graph 专用：Graph 只交付数据与模板，不加载领域知识/准则/历史，
        不再组装“完整报告上下文”。知识由工作流静态文本引导主 LLM 在 ReAct 中获取。
        """
        if state.get("error"):
            return {}

        template = state.get("template", "")
        data_summary = state.get("data_summary", "")
        time_info = state.get("time_info", "")

        graph_result = (
            f"## 报告模板（Template）\n{template}\n\n"
            f"## 数据摘要（数据表）\n{data_summary}\n\n"
            f"## 时间信息\n{time_info}\n"
        )

        print(f"[OK] GraphResult 组装完成（数据摘要 + 模板，{len(graph_result)} 字符）")
        return {"report": graph_result}

    def prepare_factor_save(self, state: AnalysisState) -> dict:
        """节点：产出因子分析的「待保存清单」（只登记不落盘，分层存档升级 2026-09-08）

        仅在 analysis_type == 'factor_analysis' 时生效。
        快照层保存改为需用户确认：本节点只校验各周期数据的可保存性，产出待保存清单
        （bond/frequency/factor_tag/combo_id/price_type），经 run_factor_analysis 返回头
        透传给外层 LLM；用户同意后由 LLM 调 save_analysis_snapshot 工具完成
        「快照落盘 + 名录登记」（IC 独立重算逻辑移入该工具），再按需调
        save_factor_performance 将逐因子表现写入因子层。
        """
        if state.get("error"):
            return {}

        analysis_type = state.get("analysis_type", "")
        if analysis_type != "factor_analysis":
            return {}

        # 数据库·因子记忆域统一约定：债券代码剥掉交易所后缀（2600004.IB → 2600004），
        # 与快照目录/因子层索引的裸代码口径一致
        bond_code = state.get("bond_code", "").split(".")[0]
        factor_tags = state.get("factor_tags", {})
        price_type = state.get("price_type", "yield")

        if not factor_tags:
            return {}

        # 组合槽：factor_analysis 整体槽（单一组合消费；无绑定回退全部注册因子）
        _combo_id, _ = resolve_slot_combo("factor_analysis")

        # factor_tags 已按通用频率为键；逐周期校验可保存性并登记待保存项
        pending = []
        for freq, factor_tag in factor_tags.items():
            label = FREQ_DISPLAY_MAP.get(freq, freq)
            try:
                if not self.session_store.exists(factor_tag):
                    print(f"[WARN] {label}周期：因子数据不存在，跳过待保存登记")
                    continue
                df = self.session_store.get(factor_tag)
                if df.empty or "target_return" not in df.columns:
                    print(f"[WARN] {label}周期：因子数据为空或缺 target_return，跳过待保存登记")
                    continue
                pending.append({
                    "bond_code": bond_code,
                    "frequency": freq,
                    "factor_tag": factor_tag,
                    "combo_id": _combo_id,
                    "price_type": price_type,
                    "sample_size": len(df),
                })
            except Exception as e:
                print(f"[WARN] {label}周期：待保存登记异常 - {e}")

        if pending:
            print(f"[INFO] 因子分析完成，待保存清单 {len(pending)} 项（未落盘，等待用户确认后保存）")
        else:
            print("[INFO] 因子分析完成，无可保存数据，待保存清单为空")
        return {"pending_factor_saves": pending}

    # ------------------------------------------------------------------
    # 错误检查路由
    # ------------------------------------------------------------------

    @staticmethod
    def check_error(state: AnalysisState) -> str:
        """条件路由：检查是否有错误，有则跳转 END"""
        if state.get("error"):
            return "error"
        return "continue"
