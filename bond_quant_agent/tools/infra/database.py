# -*- coding: utf-8 -*-
"""
基础设施 - SQLite 统一数据持久化层

四类数据表：
- kline_{bond_code}_{kline_type}：K线原始数据（仅用户显式要求时存档）
- factors：因子计算结果（自动存档）
- model_results：模型训练结果（自动存档）
- analysis_history：分析历史记录（自动存档）

数据库文件：data/quant_platform.db
"""

import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


class Database:
    """SQLite 统一数据持久化层

    零配置、文件级、Python 内置 sqlite3 + pandas 无缝兼容。
    """

    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            # __file__ 在 tools/infra/，需 3 层 parent 到 bond_quant_agent 包根（数据库随包内化）
            package_root = Path(__file__).parent.parent.parent
            db_path = str(package_root / "data" / "quant_platform.db")
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[sqlite3.Connection] = None
        self._init_tables()

    def _get_conn(self) -> sqlite3.Connection:
        """延迟获取连接"""
        if self._conn is None:
            self._conn = sqlite3.connect(str(self._db_path))
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # -----------------------------------------------------------------------
    # 初始化
    # -----------------------------------------------------------------------
    def _init_tables(self) -> None:
        """初始化固定表（K线表按 bond_code 动态创建）"""
        conn = self._get_conn()
        cur = conn.cursor()

        # 因子结果表
        cur.execute("""
            CREATE TABLE IF NOT EXISTS factors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                bond_code TEXT NOT NULL,
                kline_type TEXT NOT NULL,
                factor_name TEXT,
                ic REAL,
                rating TEXT,
                price_type TEXT,
                metadata_json TEXT,
                created_at TEXT NOT NULL
            )
        """)

        # 模型训练结果表
        cur.execute("""
            CREATE TABLE IF NOT EXISTS model_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                bond_code TEXT NOT NULL,
                kline_type TEXT,
                accuracy REAL,
                metrics_json TEXT,
                predictions_json TEXT,
                created_at TEXT NOT NULL
            )
        """)

        # 分析历史记录表
        cur.execute("""
            CREATE TABLE IF NOT EXISTS analysis_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_type TEXT NOT NULL,
                bond_code TEXT NOT NULL,
                conclusion TEXT,
                metadata_json TEXT,
                created_at TEXT NOT NULL
            )
        """)

        conn.commit()

    # -----------------------------------------------------------------------
    # K线数据（动态表名 kline_{bond_code}_{kline_type}）
    # -----------------------------------------------------------------------
    def save_kline(self, bond_code: str, kline_type: str, df: pd.DataFrame) -> int:
        """保存 K 线数据（仅用户显式要求时调用）

        Returns: 保存的行数
        """
        table_name = f"kline_{bond_code}_{kline_type}"
        conn = self._get_conn()
        df.to_sql(table_name, conn, if_exists="replace", index=False)
        conn.commit()
        return len(df)

    def load_kline(self, bond_code: str, kline_type: str,
                   start_date: Optional[str] = None,
                   end_date: Optional[str] = None) -> pd.DataFrame:
        """加载 K 线数据"""
        table_name = f"kline_{bond_code}_{kline_type}"
        conn = self._get_conn()
        # 检查表是否存在
        cur = conn.cursor()
        cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,)
        )
        if cur.fetchone() is None:
            return pd.DataFrame()

        query = f"SELECT * FROM [{table_name}]"
        conditions = []
        params: list = []
        if start_date:
            conditions.append("issue_date >= ?")
            params.append(start_date)
        if end_date:
            conditions.append("issue_date <= ?")
            params.append(end_date)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        return pd.read_sql_query(query, conn, params=params)

    # -----------------------------------------------------------------------
    # 因子结果
    # -----------------------------------------------------------------------
    def save_factors(self, bond_code: str, kline_type: str,
                     df: pd.DataFrame, metadata: Optional[Dict] = None) -> int:
        """保存因子计算结果（自动存档）

        Returns: 保存的行数
        """
        import json
        conn = self._get_conn()
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)

        records = []
        for _, row in df.iterrows():
            records.append((
                bond_code, kline_type,
                row.get("factor_name", ""),
                float(row.get("ic", 0)),
                row.get("rating", ""),
                row.get("price_type", "yield"),
                meta_json,
                now,
            ))

        if records:
            conn.executemany(
                """INSERT INTO factors
                   (bond_code, kline_type, factor_name, ic, rating, price_type, metadata_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                records
            )
            conn.commit()
        return len(records)

    def load_factors(self, bond_code: str, kline_type: str,
                     latest_only: bool = True) -> pd.DataFrame:
        """加载因子结果"""
        conn = self._get_conn()
        if latest_only:
            # 只取最新一批
            query = """
                SELECT * FROM factors
                WHERE bond_code = ? AND kline_type = ?
                ORDER BY created_at DESC
                LIMIT 100
            """
            # 先找最新的 created_at
            cur = conn.cursor()
            cur.execute(
                "SELECT MAX(created_at) FROM factors WHERE bond_code=? AND kline_type=?",
                (bond_code, kline_type)
            )
            row = cur.fetchone()
            if row and row[0]:
                latest_ts = row[0]
                query = """
                    SELECT * FROM factors
                    WHERE bond_code = ? AND kline_type = ? AND created_at = ?
                """
                return pd.read_sql_query(query, conn, params=(bond_code, kline_type, latest_ts))
            return pd.DataFrame()
        else:
            query = "SELECT * FROM factors WHERE bond_code = ? AND kline_type = ? ORDER BY created_at DESC"
            return pd.read_sql_query(query, conn, params=(bond_code, kline_type))

    # -----------------------------------------------------------------------
    # 模型训练结果
    # -----------------------------------------------------------------------
    def save_model_result(self, model_name: str, bond_code: str,
                          metrics: Dict, predictions: Optional[Dict] = None,
                          kline_type: str = "") -> int:
        """保存模型训练结果（自动存档）"""
        import json
        conn = self._get_conn()
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        accuracy = float(metrics.get("accuracy", metrics.get("r2", 0)))
        cur = conn.execute(
            """INSERT INTO model_results
               (model_name, bond_code, kline_type, accuracy, metrics_json, predictions_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (model_name, bond_code, kline_type, accuracy,
             json.dumps(metrics, ensure_ascii=False),
             json.dumps(predictions or {}, ensure_ascii=False),
             now)
        )
        conn.commit()
        # rowcount 为该条 INSERT 影响行数；conn.total_changes 是连接累计值，会导致返回值虚高
        return cur.rowcount

    def load_model_results(self, bond_code: Optional[str] = None,
                           model_name: Optional[str] = None,
                           limit: int = 20) -> List[Dict]:
        """加载模型训练结果"""
        conn = self._get_conn()
        cur = conn.cursor()
        conditions = []
        params: list = []
        if bond_code:
            conditions.append("bond_code = ?")
            params.append(bond_code)
        if model_name:
            conditions.append("model_name = ?")
            params.append(model_name)
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        query = f"SELECT * FROM model_results{where} ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        cur.execute(query, params)
        columns = [desc[0] for desc in cur.description]
        return [dict(zip(columns, row)) for row in cur.fetchall()]

    # -----------------------------------------------------------------------
    # 分析历史
    # -----------------------------------------------------------------------
    def save_analysis(self, analysis_type: str, bond_code: str,
                      conclusion: str, metadata: Optional[Dict] = None) -> int:
        """保存分析历史（自动存档）"""
        import json
        conn = self._get_conn()
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            """INSERT INTO analysis_history
               (analysis_type, bond_code, conclusion, metadata_json, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (analysis_type, bond_code, conclusion,
             json.dumps(metadata or {}, ensure_ascii=False),
             now)
        )
        conn.commit()
        return conn.total_changes

    def query_history(self, bond_code: Optional[str] = None,
                      analysis_type: Optional[str] = None,
                      limit: int = 20) -> List[Dict]:
        """查询分析历史"""
        conn = self._get_conn()
        cur = conn.cursor()
        conditions = []
        params: list = []
        if bond_code:
            conditions.append("bond_code = ?")
            params.append(bond_code)
        if analysis_type:
            conditions.append("analysis_type = ?")
            params.append(analysis_type)
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        query = f"SELECT * FROM analysis_history{where} ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        cur.execute(query, params)
        columns = [desc[0] for desc in cur.description]
        return [dict(zip(columns, row)) for row in cur.fetchall()]

    # -----------------------------------------------------------------------
    # 通用 DataFrame 操作
    # -----------------------------------------------------------------------
    def save_dataframe(self, table_name: str, df: pd.DataFrame,
                       if_exists: str = "replace") -> int:
        """通用 DataFrame 保存"""
        conn = self._get_conn()
        df.to_sql(table_name, conn, if_exists=if_exists, index=False)
        conn.commit()
        return len(df)

    def load_dataframe(self, table_name: str,
                       query: Optional[str] = None) -> pd.DataFrame:
        """通用 DataFrame 加载"""
        conn = self._get_conn()
        if query:
            return pd.read_sql_query(query, conn)
        # 检查表是否存在
        cur = conn.cursor()
        cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,)
        )
        if cur.fetchone() is None:
            return pd.DataFrame()
        return pd.read_sql_query(f"SELECT * FROM [{table_name}]", conn)

    # -----------------------------------------------------------------------
    # 编目
    # -----------------------------------------------------------------------
    def catalog(self) -> Dict[str, Any]:
        """返回数据库中所有表和记录数"""
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        tables = [row[0] for row in cur.fetchall()]
        result: Dict[str, Any] = {}
        for table in tables:
            try:
                cur.execute(f"SELECT COUNT(*) FROM [{table}]")
                count = cur.fetchone()[0]
                result[table] = {"rows": count}
            except Exception as e:
                result[table] = {"error": str(e)}
        result["_total_tables"] = len(tables)
        return result
