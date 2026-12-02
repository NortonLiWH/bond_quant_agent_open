# -*- coding: utf-8 -*-
"""
数据检验工具（O 层合同校验）
============================

- 模块级 @tool：file 模式（从 CSV/XLSX 读取）
- 工厂版 make_validate_market_data(store)：session 模式（读 SessionStore tag）
- 校验规则与数据门槛来自 Factorsbase/o_layer.py 与 o_layer_store.py
"""

from pathlib import Path
from typing import Optional

import pandas as pd
from langchain_core.tools import tool
from pydantic import Field

from Factorsbase.o_layer import CORE_REQUIRED
from bond_quant_agent.tools.data.o_layer_store import adapt_to_o, validate_o_data


def _load_data(store, data_tag: str, file_path: str) -> pd.DataFrame:
    if data_tag and store is not None and store.exists(data_tag):
        return store.get(data_tag)
    if file_path:
        from bond_quant_agent.core.path_guard import resolve_read_path
        p = resolve_read_path(file_path)
        if not p.exists():
            raise FileNotFoundError(f"文件不存在：{file_path}")
        if p.suffix.lower() in ('.xlsx', '.xls'):
            return pd.read_excel(p)
        return pd.read_csv(p, encoding='utf-8-sig')
    raise ValueError("需要提供 data_tag（session 模式）或 file_path（file 模式）")


def _combo_requirements(combo_id: str, forward_periods: int = 1):
    """从组合名单反推数据门槛与所需 O 字段。失败返回 (None, CORE_REQUIRED, False)。"""
    if not combo_id:
        return None, list(CORE_REQUIRED), False
    try:
        from Factorsbase.factors.registry import get_registry
        from bond_quant_agent.tools.factor.factor_combo_store import get_combo

        combo = get_combo(combo_id) or {}
        raw = combo.get('factors') or combo.get('roster') or []
        names = [x.get('name') if isinstance(x, dict) else x for x in raw]
        registry = get_registry()
        max_lookback = 1
        required = set(CORE_REQUIRED)
        need_gvn = False
        for n in names:
            f = registry.get_factor(n)
            if f is None:
                continue
            meta = f.get_meta()
            max_lookback = max(max_lookback, int(meta.lookback or 1))
            for key in (meta.inputs or []):
                if key.startswith('o_'):
                    required.add(key)
                if key in ('o_gvn_trade_num', 'o_tkn_trade_num'):
                    need_gvn = True
        required_rows = max_lookback + forward_periods + 5
        return required_rows, sorted(required), need_gvn
    except Exception:
        return None, list(CORE_REQUIRED), False


def _format_report(result: dict, label: str) -> str:
    status = result.get('status', 'reject')
    icon = {'pass': '✅ 通过', 'warn': '⚠ 警告', 'reject': '❌ 拒绝'}.get(status, status)
    lines = [f"数据检验（{label}）：{icon}"]
    req = result.get('requirements') or {}
    if req.get('required_rows') is not None:
        lines.append(f"  数据量：实际 {req.get('rows')} 行 / 需要 {req.get('required_rows')} 行")
    for c in result.get('checks', []):
        if c['status'] == 'pass':
            continue
        lines.append(f"  [{c['rule']}] {c['name']}：{c['status']} — {c['detail']}")
    for n in result.get('notes', []):
        lines.append(f"  建议：{n}")
    return "\n".join(lines)


def _validate_body(store, data_tag: str, file_path: str, code: str, period: str,
                   price_type: str, combo_id: str, forward_periods: int,
                   required_rows: Optional[int]) -> str:
    try:
        df = _load_data(store, data_tag, file_path)
    except Exception as e:
        return f"执行失败：{e}"
    required, required_keys, need_gvn = _combo_requirements(combo_id, forward_periods)
    need_rows = required_rows if required_rows is not None else required
    o_df = adapt_to_o(df, price_type=price_type, code=code or None, period=period or None)
    result = validate_o_data(o_df, price_type=price_type, required_rows=need_rows,
                             required_keys=required_keys, need_gvn=need_gvn)
    return _format_report(result, f"{code or '未指定代码'} {period or ''} {price_type}".strip())


@tool
def validate_market_data(
    data_tag: str = Field(default="", description="SessionStore 中的 K 线 tag（session 模式优先）"),
    file_path: str = Field(default="", description="K 线 CSV/XLSX 路径（必须位于 Database/raw 下，file 模式）"),
    code: str = Field(default="", description="证券代码（如 2600004 / T2612）"),
    period: str = Field(default="", description="周期（5min/30min/daily 等）"),
    price_type: str = Field(default="net_price", description="价格口径：net_price / yield / price"),
    combo_id: str = Field(default="", description="因子组合 ID；提供后按组合最大 lookback 计算数据门槛"),
    forward_periods: int = Field(default=1, description="前瞻期（IC 标签前移期数）"),
    required_rows: Optional[int] = Field(default=None, description="显式指定最少行数（优先于 combo 推导）"),
) -> str:
    """按 O 层合同检验原始 K 线数据：字段齐全、时间唯一/升序、价格口径、OHLC 关系、
    缺失率、数据量门槛、Gvn/Tkn 条件必填等。返回通过/警告/拒绝与缺口说明。"""
    return _validate_body(None, data_tag, file_path, code, period, price_type,
                          combo_id, forward_periods, required_rows)


def make_validate_market_data(store):
    """创建支持 SessionStore 的 validate_market_data 工具（闭包注入 store）。"""

    @tool("validate_market_data")
    def validate_market_data_session(
        data_tag: str = Field(default="", description="SessionStore 中的 K 线 tag（session 模式优先）"),
        file_path: str = Field(default="", description="K 线 CSV/XLSX 路径（必须位于 Database/raw 下，file 模式）"),
        code: str = Field(default="", description="证券代码（如 2600004 / T2612）"),
        period: str = Field(default="", description="周期（5min/30min/daily 等）"),
        price_type: str = Field(default="net_price", description="价格口径：net_price / yield / price"),
        combo_id: str = Field(default="", description="因子组合 ID；提供后按组合最大 lookback 计算数据门槛"),
        forward_periods: int = Field(default=1, description="前瞻期（IC 标签前移期数）"),
        required_rows: Optional[int] = Field(default=None, description="显式指定最少行数（优先于 combo 推导）"),
    ) -> str:
        """按 O 层合同检验原始 K 线数据（支持 SessionStore）。"""
        return _validate_body(store, data_tag, file_path, code, period, price_type,
                              combo_id, forward_periods, required_rows)

    return validate_market_data_session


make_validate_market_data._IS_TOOL_FACTORY = True
