# -*- coding: utf-8 -*-
"""
O 层数据存储与检验（行为层内部库，不直接暴露给 LLM）
====================================================

- 定义来源：Factorsbase/o_layer.py 的 O_FIELDS
- 数据落点：Database/o_layer/o_layer.db（SQLite 单文件）
- 主表 o_bars：按 (code, period, price_type, o_time) 唯一，增量 upsert
- 索引表 o_datasets：批次、区间、行数、校验摘要、checksum、血缘
"""

import hashlib
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from Factorsbase.o_layer import CORE_REQUIRED, O_CONTRACT_VERSION, O_FIELDS
from bond_quant_agent.tools.data.data_loader import resolve_time_series

_PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
_O_DB = _PROJECT_ROOT / "Database" / "o_layer" / "o_layer.db"

_O_COLUMNS = [
    'o_open', 'o_high', 'o_low', 'o_close', 'o_volume', 'o_trade_num',
    'o_gvn_trade_num', 'o_tkn_trade_num', 'o_trade_method', 'o_amount',
    'o_open_interest', 'o_oi_change', 'o_volume_change', 'o_settlement_price',
]

_PRICE_TYPES = {'net_price', 'clean_price', 'yield', 'price'}


def _norm_price_type(price_type: str) -> str:
    """clean_price 与 net_price 同义，统一按 net_price 落盘。"""
    return 'net_price' if (price_type or '').lower() == 'clean_price' else (price_type or 'net_price')


def _resolve_price_type(price_type: str, df: pd.DataFrame) -> str:
    """按数据实际列名纠正口径：期货工作流传 net_price，但列名是 *_price。"""
    pt = _norm_price_type(price_type)
    if pt == 'net_price':
        cols = set(df.columns)
        if not any(c.endswith('_net_price') for c in cols) and any(c.endswith('_price') for c in cols):
            return 'price'
    return pt


def o_db_path() -> Path:
    return _O_DB


def _connect() -> sqlite3.Connection:
    _O_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(_O_DB))
    ensure_schema(conn)
    return conn


def ensure_schema(conn: Optional[sqlite3.Connection] = None) -> None:
    own = conn is None
    if own:
        _O_DB.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(_O_DB))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS o_bars (
            code TEXT NOT NULL,
            period TEXT NOT NULL,
            price_type TEXT NOT NULL,
            o_time TEXT NOT NULL,
            o_open REAL, o_high REAL, o_low REAL, o_close REAL,
            o_volume REAL, o_trade_num REAL,
            o_gvn_trade_num REAL, o_tkn_trade_num REAL,
            o_trade_method TEXT, o_amount REAL,
            o_open_interest REAL, o_oi_change REAL,
            o_volume_change REAL, o_settlement_price REAL,
            source TEXT, source_time TEXT, contract_version TEXT,
            validation_status TEXT, batch_id TEXT,
            PRIMARY KEY (code, period, price_type, o_time)
        )
    """)
    # 兼容旧库：增量补列（幂等）
    existing = {row[1] for row in conn.execute("PRAGMA table_info(o_bars)").fetchall()}
    for col in ['o_open_interest', 'o_oi_change', 'o_volume_change', 'o_settlement_price']:
        if col not in existing:
            conn.execute(f"ALTER TABLE o_bars ADD COLUMN {col} REAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS o_datasets (
            dataset_id TEXT PRIMARY KEY,
            code TEXT, period TEXT, price_type TEXT,
            time_start TEXT, time_end TEXT, row_count INTEGER,
            source TEXT, source_time TEXT, contract_version TEXT,
            validation_summary TEXT, checksum TEXT
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_o_bars_key ON o_bars(code, period, price_type, o_time)")
    conn.commit()
    if own:
        conn.close()


def _first_present(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _infer_price_type(df: pd.DataFrame) -> str:
    cols = set(df.columns)
    if any(c.endswith('_yield') for c in cols):
        return 'yield'
    if any(c.endswith('_net_price') for c in cols):
        return 'net_price'
    if any(c.endswith('_price') for c in cols):
        return 'price'
    return 'net_price'


def adapt_to_o(df: pd.DataFrame, price_type: str = 'net_price',
               code: Optional[str] = None, period: Optional[str] = None) -> pd.DataFrame:
    """把任意来源的 K 线 DataFrame 适配为 O 键（o_*）表。

    - 时间：复用 data_loader.resolve_time_series（transact_time/datetime/日期+时间）
    - 价格：按 price_type 选择 *_net_price / *_yield / *_price
    - 成交量：volume 缺失时用 trade_num 代理
    - 只保留 O 字段列（C/F 不再接触原始列名）
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=['o_time'] + _O_COLUMNS)
    price_type = _resolve_price_type(price_type, df)
    out = pd.DataFrame(index=df.index)

    ts, _source = resolve_time_series(df)
    if ts is None and isinstance(df.index, pd.DatetimeIndex):
        ts = pd.Series(df.index, index=df.index)
    out['o_time'] = ts

    for key in ['o_open', 'o_high', 'o_low', 'o_close']:
        spec = O_FIELDS[key]
        cands = spec.get('aliases_by_price_type', {}).get(price_type, [])
        col = _first_present(df, cands)
        out[key] = pd.to_numeric(df[col], errors='coerce') if col else np.nan

    vol_col = _first_present(df, O_FIELDS['o_volume'].get('aliases', []))
    if vol_col is None:
        vol_col = _first_present(df, O_FIELDS['o_volume'].get('fallback', []))
    out['o_volume'] = pd.to_numeric(df[vol_col], errors='coerce') if vol_col else np.nan

    for key in ['o_trade_num', 'o_gvn_trade_num', 'o_tkn_trade_num', 'o_amount',
                'o_open_interest', 'o_oi_change', 'o_volume_change', 'o_settlement_price']:
        col = _first_present(df, O_FIELDS[key].get('aliases', []))
        out[key] = pd.to_numeric(df[col], errors='coerce') if col else np.nan

    tm_col = _first_present(df, O_FIELDS['o_trade_method'].get('aliases', []))
    out['o_trade_method'] = df[tm_col].astype(str) if tm_col else None

    if code is not None:
        out['o_code'] = code
    else:
        code_col = _first_present(df, O_FIELDS['o_code'].get('aliases', []))
        out['o_code'] = df[code_col].astype(str) if code_col else 'unknown'

    if period is not None:
        out['o_period'] = period
    else:
        p_col = _first_present(df, O_FIELDS['o_period'].get('aliases', []))
        out['o_period'] = df[p_col].astype(str) if p_col else 'unknown'

    # 时间升序（mergesort 稳定），并去除完全重复行
    if out['o_time'].notna().any():
        out = out.sort_values('o_time', kind='mergesort').reset_index(drop=True)
    out = out.drop_duplicates(subset=['o_time'], keep='last').reset_index(drop=True)
    return out


def _add_check(checks: List[Dict[str, Any]], rule: str, name: str,
               status: str, detail: str = '', actual: Any = None, threshold: Any = None):
    checks.append({
        'rule': rule, 'name': name, 'status': status,
        'detail': detail, 'actual': actual, 'threshold': threshold,
    })


def validate_o_data(df: pd.DataFrame, price_type: str = 'net_price',
                    required_rows: Optional[int] = None,
                    required_keys: Optional[List[str]] = None,
                    need_gvn: bool = False) -> Dict[str, Any]:
    """按 O 合同校验原始数据，返回 pass/warn/reject 与逐条检查结果。"""
    checks: List[Dict[str, Any]] = []
    notes: List[str] = []
    required_keys = list(required_keys or CORE_REQUIRED)
    raw_price_type = price_type
    price_type = _norm_price_type(price_type)

    if df is None or df.empty:
        _add_check(checks, 'R1', '数据非空', 'reject', 'DataFrame 为空')
        return {'status': 'reject', 'checks': checks, 'requirements': {}, 'notes': ['数据为空']}

    # R1 必备字段
    missing = [k for k in required_keys if k not in df.columns]
    if missing:
        _add_check(checks, 'R1', '必备 O 字段', 'reject', f'缺少：{missing}', actual=missing)
    else:
        _add_check(checks, 'R1', '必备 O 字段', 'pass', '齐全')

    # R2 唯一时间
    if 'o_time' in df.columns:
        dup = int(df['o_time'].duplicated().sum())
        _add_check(checks, 'R2', '时间唯一', 'reject' if dup else 'pass',
                   f'{dup} 个重复时间戳', actual=dup, threshold=0)
    else:
        _add_check(checks, 'R2', '时间唯一', 'reject', '缺少 o_time')

    # R3 时序
    if 'o_time' in df.columns and df['o_time'].notna().any():
        ts = pd.to_datetime(df['o_time'], errors='coerce')
        if ts.isna().all():
            _add_check(checks, 'R3', '时间可解析', 'reject', '全部无法解析')
        elif not ts.is_monotonic_increasing:
            _add_check(checks, 'R3', '时间升序', 'warn', '已自动重排', actual='unsorted')
            notes.append('时间列非升序，已在适配阶段重排')
        else:
            _add_check(checks, 'R3', '时间升序', 'pass', '')
    else:
        _add_check(checks, 'R3', '时间可解析', 'reject', '缺少有效时间')

    # R4 价格口径
    if price_type not in _PRICE_TYPES:
        _add_check(checks, 'R4', '价格口径', 'reject', f'未知口径：{price_type}')
    else:
        _add_check(checks, 'R4', '价格口径', 'pass', price_type)

    # R5 OHLC 关系
    if all(c in df.columns for c in ['o_open', 'o_high', 'o_low', 'o_close']):
        o, h, l, c = (pd.to_numeric(df[k], errors='coerce') for k in ['o_open', 'o_high', 'o_low', 'o_close'])
        bad_high = int(((h < o) | (h < c)).sum())
        bad_low = int(((l > o) | (l > c)).sum())
        bad_zero = 0
        if price_type in ('net_price', 'price'):
            bad_zero = int(((c <= 0) | (o <= 0) | (h <= 0) | (l <= 0)).sum())
        bad = bad_high + bad_low + bad_zero
        _add_check(checks, 'R5', 'OHLC 关系', 'reject' if bad else 'pass',
                   f'越界 {bad} 行（最高 {bad_high} / 最低 {bad_low} / 非正 {bad_zero}）',
                   actual=bad, threshold=0)
    else:
        _add_check(checks, 'R5', 'OHLC 关系', 'reject', '四价字段不完整')

    # R6 缺失率（只检查本次消费真正需要的字段，避免可选字段误伤）
    for col in ['o_open', 'o_high', 'o_low', 'o_close', 'o_volume']:
        if col not in df.columns or col not in required_keys:
            continue
        ratio = float(df[col].isna().mean() * 100)
        status = 'reject' if ratio > 50 else ('warn' if ratio > 10 else 'pass')
        _add_check(checks, 'R6', f'{col} 缺失率', status, f'{ratio:.1f}%', actual=round(ratio, 2), threshold=10)

    # R7 数据量门槛：低于需求 80% 拒绝；不足需求或余量不足 20% 警告
    rows = len(df)
    if required_rows is not None:
        if rows < required_rows * 0.8:
            status = 'reject'
        elif rows < required_rows * 1.2:
            status = 'warn'
        else:
            status = 'pass'
        _add_check(checks, 'R7', '数据量门槛', status,
                   f'实际 {rows} 行 / 需要 {required_rows} 行', actual=rows, threshold=required_rows)
        if rows < required_rows:
            notes.append(f'数据不足：需要 {required_rows} 行，实际 {rows} 行，缺口 {required_rows - rows} 行')

    # R8 Gvn/Tkn 条件必填
    if need_gvn:
        missing_gvn = [c for c in ('o_gvn_trade_num', 'o_tkn_trade_num')
                       if c not in df.columns or df[c].isna().all()]
        _add_check(checks, 'R8', 'Gvn/Tkn 字段', 'reject' if missing_gvn else 'pass',
                   f'缺失：{missing_gvn}' if missing_gvn else '齐全', actual=missing_gvn)
    else:
        _add_check(checks, 'R8', 'Gvn/Tkn 字段', 'pass', '本次组合未使用，跳过')

    # R9 时间连续性（简单间隔预警）
    if 'o_time' in df.columns and df['o_time'].notna().sum() > 3:
        ts = pd.to_datetime(df['o_time'], errors='coerce').dropna().sort_values()
        diffs = ts.diff().dropna().dt.total_seconds()
        if not diffs.empty:
            median = float(diffs.median())
            if median > 0:
                gaps = int((diffs > median * 3).sum())
                ratio = gaps / len(diffs) * 100
                _add_check(checks, 'R9', '时间连续性', 'warn' if ratio > 20 else 'pass',
                           f'{gaps} 个异常间隔（{ratio:.1f}%）', actual=gaps, threshold='>20% 警告')
    else:
        _add_check(checks, 'R9', '时间连续性', 'pass', '样本过少，跳过')

    # R10 inf / 极端值（只记录不改写）
    numeric_cols = [c for c in _O_COLUMNS if c in df.columns]
    inf_count = int(np.isinf(df[numeric_cols].to_numpy(dtype=float, copy=False)).sum()) if numeric_cols else 0
    _add_check(checks, 'R10', '数值有效性', 'warn' if inf_count else 'pass',
               f'{inf_count} 个 inf', actual=inf_count, threshold=0)

    statuses = {c['status'] for c in checks}
    status = 'reject' if 'reject' in statuses else ('warn' if 'warn' in statuses else 'pass')

    requirements = {
        'rows': rows,
        'required_rows': required_rows,
        'required_keys': required_keys,
        'price_type': raw_price_type,
        'contract_version': O_CONTRACT_VERSION,
    }
    return {'status': status, 'checks': checks, 'requirements': requirements, 'notes': notes}


def _checksum(df: pd.DataFrame) -> str:
    cols = [c for c in _O_COLUMNS if c in df.columns]
    if not cols:
        return ''
    h = pd.util.hash_pandas_object(df[cols], index=False).values.tobytes()
    return hashlib.md5(h).hexdigest()


def persist_o_data(df: pd.DataFrame, code: str, period: str, price_type: str,
                   source: str = 'session', validation: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """把已适配的 O 数据 upsert 进库，并登记批次覆盖。返回批次信息。"""
    if df is None or df.empty:
        return {'persisted': False, 'rows': 0, 'reason': 'empty'}

    price_type = _norm_price_type(price_type)
    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    batch_id = f"o_{code}_{period}_{price_type}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    validation_status = (validation or {}).get('status', 'pass')
    checksum = _checksum(df)

    # 幂等：同一主键 + 同一 checksum 已存在时不再重复登记批次
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT dataset_id FROM o_datasets WHERE code=? AND period=? AND price_type=? AND checksum=? "
            "ORDER BY source_time DESC LIMIT 1",
            (code, period, price_type, checksum),
        ).fetchone()
        if row:
            return {
                'persisted': True, 'dataset_id': row[0], 'rows': len(df),
                'checksum': checksum, 'validation_status': validation_status, 'dedup': True,
            }
    finally:
        conn.close()

    conn = _connect()
    try:
        rows = []
        for _, r in df.iterrows():
            t = pd.to_datetime(r.get('o_time'), errors='coerce')
            if pd.isna(t):
                continue
            rows.append((
                code, period, price_type, t.strftime('%Y-%m-%d %H:%M:%S'),
                _num(r.get('o_open')), _num(r.get('o_high')), _num(r.get('o_low')), _num(r.get('o_close')),
                _num(r.get('o_volume')), _num(r.get('o_trade_num')),
                _num(r.get('o_gvn_trade_num')), _num(r.get('o_tkn_trade_num')),
                _str(r.get('o_trade_method')), _num(r.get('o_amount')),
                _num(r.get('o_open_interest')), _num(r.get('o_oi_change')),
                _num(r.get('o_volume_change')), _num(r.get('o_settlement_price')),
                source, now, O_CONTRACT_VERSION, validation_status, batch_id,
            ))
        conn.executemany(
            """INSERT OR REPLACE INTO o_bars
               (code, period, price_type, o_time, o_open, o_high, o_low, o_close,
                o_volume, o_trade_num, o_gvn_trade_num, o_tkn_trade_num,
                o_trade_method, o_amount, o_open_interest, o_oi_change,
                o_volume_change, o_settlement_price, source, source_time, contract_version,
                validation_status, batch_id)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            rows,
        )
        tmin = df['o_time'].min()
        tmax = df['o_time'].max()
        conn.execute(
            """INSERT OR REPLACE INTO o_datasets
               (dataset_id, code, period, price_type, time_start, time_end, row_count,
                source, source_time, contract_version, validation_summary, checksum)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (batch_id, code, period, price_type,
             _ts_str(tmin), _ts_str(tmax), len(rows),
             source, now, O_CONTRACT_VERSION,
             json.dumps(validation or {}, ensure_ascii=False), checksum),
        )
        conn.commit()
    finally:
        conn.close()

    return {
        'persisted': True, 'dataset_id': batch_id, 'rows': len(rows),
        'time_start': _ts_str(df['o_time'].min()), 'time_end': _ts_str(df['o_time'].max()),
        'checksum': checksum, 'validation_status': validation_status,
    }


def read_o_data(code: str, period: str, price_type: str,
                start: Optional[str] = None, end: Optional[str] = None) -> pd.DataFrame:
    """按主键区间读取 O 数据（时间升序）。"""
    conn = _connect()
    try:
        q = "SELECT * FROM o_bars WHERE code=? AND period=? AND price_type=?"
        params: List[Any] = [code, period, price_type]
        if start:
            q += " AND o_time>=?"
            params.append(str(start))
        if end:
            q += " AND o_time<=?"
            params.append(str(end))
        q += " ORDER BY o_time"
        df = pd.read_sql_query(q, conn, params=params)
    finally:
        conn.close()
    if df.empty:
        return df
    df['o_time'] = pd.to_datetime(df['o_time'], errors='coerce')
    return df.reset_index(drop=True)


def coverage(code: Optional[str] = None, period: Optional[str] = None) -> List[Dict[str, Any]]:
    """查看 O 数据覆盖情况（供迁移报告/运维排查）。"""
    conn = _connect()
    try:
        q = "SELECT * FROM o_datasets"
        params: List[Any] = []
        if code or period:
            conds = []
            if code:
                conds.append("code=?")
                params.append(code)
            if period:
                conds.append("period=?")
                params.append(period)
            q += " WHERE " + " AND ".join(conds)
        q += " ORDER BY source_time DESC"
        df = pd.read_sql_query(q, conn, params=params)
    finally:
        conn.close()
    return df.to_dict(orient='records') if not df.empty else []


def dataset_tag(code: str, period: str, price_type: str,
                start: Optional[str] = None, end: Optional[str] = None) -> str:
    price_type = _norm_price_type(price_type)
    s = (start or '')[:10].replace('-', '') if start else ''
    e = (end or '')[:10].replace('-', '') if end else ''
    tail = f":{s}_{e}" if (s or e) else ''
    return f"o:{code}:{period}:{price_type}{tail}"


def _num(v):
    try:
        f = float(v)
        return None if pd.isna(f) else f
    except Exception:
        return None


def _str(v):
    return None if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)


def _ts_str(v):
    t = pd.to_datetime(v, errors='coerce')
    return None if pd.isna(t) else t.strftime('%Y-%m-%d %H:%M:%S')


def prepare_dataframe(df: pd.DataFrame, price_type: str, code: Optional[str] = None,
                      period: Optional[str] = None, required_rows: Optional[int] = None,
                      required_keys: Optional[List[str]] = None, need_gvn: bool = False,
                      persist: bool = False, source: str = 'session'
                      ) -> Tuple[pd.DataFrame, Dict[str, Any], Optional[Dict[str, Any]]]:
    """一步完成：适配 O → 校验 →（可选）落盘。返回 (o_df, validation, persist_info)。"""
    o_df = adapt_to_o(df, price_type=price_type, code=code, period=period)
    validation = validate_o_data(o_df, price_type=price_type, required_rows=required_rows,
                                 required_keys=required_keys, need_gvn=need_gvn)
    persist_info = None
    if persist and validation['status'] != 'reject' and code and period:
        persist_info = persist_o_data(o_df, code, period, price_type, source=source, validation=validation)
    return o_df, validation, persist_info


def migrate_legacy_sources(dry_run: bool = True, include_test: bool = False) -> Dict[str, Any]:
    """迁移存量原始数据（Database/raw 本地 CSV + 旧 SQLite 动态 K 线表）。

    - 幂等：按主键 upsert，重复执行不重复入库
    - 只读源文件，不删除原文件
    - 识别失败的文件跳过并列入报告
    """
    import re

    report = {'scanned': 0, 'imported': 0, 'rows': 0, 'skipped': [], 'errors': [], 'dry_run': dry_run}

    # 1) 本地 CSV（默认跳过 test 目录与 __repro）
    raw_dir = _PROJECT_ROOT / 'Database' / 'raw'
    files = []
    if raw_dir.exists():
        for p in raw_dir.rglob('*.csv'):
            if not include_test and ('test' in p.parts or p.name.startswith('__repro')):
                continue
            files.append(p)

    for p in files:
        report['scanned'] += 1
        m = re.match(r'^([0-9A-Za-z]+)_(5min|15min|30min|60min|daily|weekly|monthly)', p.stem)
        if not m:
            report['skipped'].append({'file': str(p), 'reason': '文件名无法识别代码/周期'})
            continue
        code, period = m.group(1), m.group(2)
        try:
            df = pd.read_csv(p)
        except Exception as e:
            report['errors'].append({'file': str(p), 'error': str(e)})
            continue
        price_type = _infer_price_type(df)
        try:
            o_df, val, info = prepare_dataframe(
                df, price_type=price_type, code=code, period=period,
                persist=not dry_run, source='migrate',
            )
        except Exception as e:
            report['errors'].append({'file': str(p), 'error': str(e)})
            continue
        if val['status'] == 'reject':
            report['skipped'].append({'file': str(p), 'reason': '校验拒绝', 'checks': val['checks']})
            continue
        report['imported'] += 1
        report['rows'] += len(o_df)

    # 2) 旧 SQLite 动态 K 线表
    old_db = Path(__file__).parent.parent.parent / 'data' / 'quant_platform.db'
    if old_db.exists():
        try:
            conn = sqlite3.connect(str(old_db))
            tables = [r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'kline_%'").fetchall()]
            for t in tables:
                report['scanned'] += 1
                rest = t[len('kline_'):]
                parts = rest.rsplit('_', 1)
                if len(parts) != 2:
                    report['skipped'].append({'file': t, 'reason': '表名无法识别代码/周期'})
                    continue
                code, period = parts
                try:
                    df = pd.read_sql_query(f"SELECT * FROM {t}", conn)
                    price_type = _infer_price_type(df)
                    o_df, val, info = prepare_dataframe(
                        df, price_type=price_type, code=code, period=period,
                        persist=not dry_run, source='migrate_sqlite',
                    )
                    if val['status'] == 'reject':
                        report['skipped'].append({'file': t, 'reason': '校验拒绝'})
                        continue
                    report['imported'] += 1
                    report['rows'] += len(o_df)
                except Exception as e:
                    report['errors'].append({'file': t, 'error': str(e)})
            conn.close()
        except Exception as e:
            report['errors'].append({'file': str(old_db), 'error': str(e)})

    return report


if __name__ == '__main__':
    import sys
    apply = '--apply' in sys.argv
    print(json.dumps(migrate_legacy_sources(dry_run=not apply), ensure_ascii=False, indent=2))
