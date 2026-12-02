"""
数据加载器
============
负责从各种数据源加载数据
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Union, List, Optional, Dict, Any
import os

from bond_quant_agent.core.config import global_config
from bond_quant_agent.tools.base import BaseTool, ToolMeta, ToolParameter, ToolResult


# ---------------------------------------------------------------------------
# 时序行序规范化（ML_SG / 因子计算共用，2026-09-21）
# ---------------------------------------------------------------------------
# 时间列候选：完整时间戳列 → 日期列 + 时间列两列合成 → 纯日期列（仅到日）
_TS_COLS = ("transact_time", "datetime")
_DATE_COLS = ("issue_date", "date", "trade_date")
_TIME_COLS = ("issue_time", "time")


def _parse_time_col(df: pd.DataFrame, col: str):
    """解析单列为 datetime，全空返回 None"""
    if col not in df.columns:
        return None
    s = pd.to_datetime(df[col], errors="coerce")
    return None if s.isna().all() else s


def resolve_time_series(df: pd.DataFrame):
    """解析出可用于排序的时间序列（不修改 df）

    优先级：
      ① transact_time / datetime（完整时间戳）
      ② 日期列（issue_date / date / trade_date）+ 时间列（issue_time / time）合成完整时间戳
         —— K线原始文件常见「date 只有日期、时间另存 issue_time」，只按 date 排会丢日内顺序
      ③ 纯日期列（仅到日，日内多行无法区分先后）

    Returns:
        (series | None, 来源描述字符串)
    """
    for col in _TS_COLS:
        s = _parse_time_col(df, col)
        if s is not None:
            return s, col

    for dcol in _DATE_COLS:
        d = _parse_time_col(df, dcol)
        if d is None:
            continue
        for tcol in _TIME_COLS:
            if tcol not in df.columns:
                continue
            t_raw = df[tcol].astype(str).str.strip()
            t = pd.to_datetime(t_raw, format="%H:%M:%S", errors="coerce")
            if t.isna().all():
                t = pd.to_datetime(t_raw, format="%H:%M", errors="coerce")
            if t.isna().all():
                continue
            combined = pd.to_datetime(
                d.dt.strftime("%Y-%m-%d") + " " + t.dt.strftime("%H:%M:%S"),
                errors="coerce",
            )
            if not combined.isna().all():
                return combined, f"{dcol}+{tcol}"
        return d, f"{dcol}（仅日期，日内多行无法区分先后）"

    return None, ""


def normalize_time_order(df: pd.DataFrame):
    """按时间升序做**稳定**排序（mergesort），供时序工作流前置规范化

    滚动/EMA 类因子（RSV5、rsi_14、RANK20 等）按行序回看 N 根计算，标签也常是
    「下一根」；行序错乱会让因子值与标签整体错位。pandas 默认 quicksort 不稳定，
    同日多行会被打乱，故统一用 mergesort。

    Returns:
        (DataFrame, info)：info = {status, time_source, note}
        status: "ok"（原本已升序，仅重置索引）
              / "unsorted_fixed"（原行序乱序，已重排）
              / "no_time_col"（未找到时间列，原样返回，调用方需自己告警）
    """
    ts, source = resolve_time_series(df)
    if ts is None:
        return df, {
            "status": "no_time_col",
            "time_source": "",
            "note": "未找到可用时间列（transact_time/datetime/date+issue_time 等），行序未规范化",
        }
    if ts.is_monotonic_increasing:
        return df.reset_index(drop=True), {
            "status": "ok",
            "time_source": source,
            "note": "行序已为时间升序",
        }
    ordered = (
        df.assign(__tsp_order=ts)
        .sort_values("__tsp_order", kind="mergesort")
        .drop(columns="__tsp_order")
        .reset_index(drop=True)
    )
    return ordered, {
        "status": "unsorted_fixed",
        "time_source": source,
        "note": "原行序非时间升序，已按 mergesort 稳定重排",
    }


class DataLoader:
    """数据加载器类"""
    
    def __init__(self, data_dir: Optional[str] = None):
        """
        初始化数据加载器

        Args:
            data_dir: 数据目录，如果为 None 则默认 Database/raw（本地数据文件区）
        """
        self.data_dir = Path(data_dir) if data_dir else global_config.DATABASE_RAW_DIR
        self.loaded_data: Dict[str, pd.DataFrame] = {}
    
    def load_csv(self, file_path: str, encoding: str = 'utf-8-sig', **kwargs) -> pd.DataFrame:
        """
        从 CSV 文件加载数据
        
        Args:
            file_path: 文件路径
            encoding: 文件编码
            **kwargs: pandas.read_csv 的其他参数
        
        Returns:
            加载的 DataFrame
        """
        file_path = Path(file_path)
        if not file_path.is_absolute():
            file_path = self.data_dir / file_path
        
        print(f"[INFO] 正在加载 CSV 文件：{file_path}")
        
        # 尝试不同的编码
        encodings = [encoding, 'utf-8', 'gbk', 'gb2312']
        df = None
        
        for enc in encodings:
            try:
                df = pd.read_csv(file_path, encoding=enc, **kwargs)
                print(f"[OK] 文件加载成功 (编码：{enc})")
                break
            except UnicodeDecodeError:
                continue
            except Exception as e:
                print(f"[ERROR] 加载失败：{e}")
                raise
        
        if df is None:
            raise ValueError(f"无法解析文件编码：{file_path}")
        
        # 存储加载的数据
        file_name = file_path.stem
        self.loaded_data[file_name] = df
        
        print(f"[OK] 数据形状：{df.shape}")
        return df
    
    def load_kline_local(self, file_path: str, frequency: str = "") -> pd.DataFrame:
        """从本地 CSV/XLSX 加载并标准化为工作流下游可消费的 K 线 DataFrame

        数据源开关（local）的取数函数：让 fetch_kline 节点可从本地文件而非 DM API
        读取债券 K 线，供清洗/因子计算等下游复用。

        对齐 DM API 收益率口径：保留 open_yield/high_yield/low_yield/close_yield/volume；
        transact_time 统一为 datetime 索引并升序（EMA/滚动类因子按行序计算）。

        Args:
            file_path:  CSV 或 XLSX 文件路径
            frequency:  对应频率（5min/30min/60min/daily，仅用于日志/元信息，可选）

        Returns:
            标准化后的 K 线 DataFrame（DatetimeIndex 命名为 datetime + OHLC收益率 + volume）
        """
        file_path = Path(file_path)
        if not file_path.is_absolute():
            file_path = self.data_dir / file_path
        if file_path.suffix.lower() in (".xlsx", ".xls"):
            df = self.load_excel(str(file_path))
        else:
            df = self.load_csv(str(file_path))

        # 时间列解析（2026-12-02 修复）：
        # 旧实现只取单列且偏好 "date"，而 K 线原始文件的 date 只有日期（部分还是
        # Excel 序列号），30min/5min 数据会被压成「每天一个时间戳」并丢掉无法解析的行
        # （260205 实测 2096 行 → 1687 行 / 97 个时间戳，O 层再按时间唯一去重只剩 97 行）。
        # 统一复用 resolve_time_series：优先完整时间戳，其次 issue_date+issue_time 合成。
        ts, ts_source = resolve_time_series(df)
        if ts is None:
            raise ValueError(
                "本地K线缺少可解析的时间列（transact_time/datetime 或 issue_date+issue_time）"
            )

        df = df.copy()
        df = df.assign(transact_time=ts).dropna(subset=["transact_time"])
        df = df.sort_values("transact_time", kind="mergesort").reset_index(drop=True)

        keep = [c for c in ("open_yield", "high_yield", "low_yield", "close_yield", "volume") if c in df.columns]
        df = df[["transact_time"] + keep].set_index("transact_time")
        df.index.name = "datetime"
        # 保留 datetime 列：下游 data_cleaner 会 reset_index(drop=True)，
        # 仅靠索引会在清洗后丢失时间，导致 O 层 R3「缺少有效时间」。
        df["datetime"] = df.index

        if frequency:
            print(f"[数据源=本地] {frequency} 加载 K 线：{len(df)} 行（时间列：{ts_source}），"
                  f"{df.index.min()} ~ {df.index.max()}")
        return df

    def load_excel(self, file_path: str, sheet_name: Union[str, int] = 0, **kwargs) -> pd.DataFrame:
        """
        从 Excel 文件加载数据
        
        Args:
            file_path: 文件路径
            sheet_name: 工作表名称或索引
            **kwargs: pandas.read_excel 的其他参数
        
        Returns:
            加载的 DataFrame
        """
        file_path = Path(file_path)
        if not file_path.is_absolute():
            file_path = self.data_dir / file_path
        
        print(f"[INFO] 正在加载 Excel 文件：{file_path}")
        
        df = pd.read_excel(file_path, sheet_name=sheet_name, **kwargs)
        
        # 存储加载的数据
        file_name = file_path.stem
        self.loaded_data[file_name] = df
        
        print(f"[OK] 数据形状：{df.shape}")
        return df
    
    def load_multiple_csv(self, file_paths: List[str], **kwargs) -> Dict[str, pd.DataFrame]:
        """
        批量加载多个 CSV 文件
        
        Args:
            file_paths: 文件路径列表
            **kwargs: pandas.read_csv 的其他参数
        
        Returns:
            加载的 DataFrame 字典
        """
        result = {}
        for file_path in file_paths:
            try:
                df = self.load_csv(file_path, **kwargs)
                result[Path(file_path).stem] = df
            except Exception as e:
                print(f"[WARN] 跳过文件 {file_path}: {e}")
        
        return result
    
    def get_loaded_data(self, name: str) -> Optional[pd.DataFrame]:
        """获取已加载的数据"""
        return self.loaded_data.get(name)
    
    def list_available_files(self, pattern: str = "*.csv") -> List[Path]:
        """列出数据目录中可用的文件"""
        return list(self.data_dir.glob(pattern))
    
    def get_data_info(self, df: pd.DataFrame) -> Dict[str, Any]:
        """获取数据基本信息"""
        info = {
            'shape': df.shape,
            'columns': list(df.columns),
            'dtypes': df.dtypes.astype(str).to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'memory_usage': df.memory_usage(deep=True).sum() / 1024**2,  # MB
        }
        return info
    
    def print_data_summary(self, df: pd.DataFrame) -> None:
        """打印数据摘要"""
        print("=" * 80)
        print("数据摘要")
        print("=" * 80)
        print(f"形状：{df.shape[0]} 行 × {df.shape[1]} 列")
        print(f"\n列名:")
        for i, col in enumerate(df.columns, 1):
            print(f"  {i}. {col}")
        
        print(f"\n数据类型:")
        print(df.dtypes)
        
        print(f"\n缺失值统计:")
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if len(missing) > 0:
            for col, count in missing.items():
                pct = count / len(df) * 100
                print(f"  {col}: {count} ({pct:.2f}%)")
        else:
            print("  无缺失值")
        
        print(f"\n内存使用：{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        print("=" * 80)


class DataLoaderTool(BaseTool):
    """数据加载工具（供 LLM 调用）"""

    meta = ToolMeta(
        name="data_loader",
        version="2.1.0",
        category="data",
        description="从 CSV 或 Excel 文件加载债券数据到 SessionStore，返回 data_tag。"
                    "使用 session_store(action='inspect', tag='...') 查看完整数据。",
        author="core",
    )

    def __init__(self, data_loader: Optional[DataLoader] = None):
        super().__init__()
        self.loader = data_loader or DataLoader()

    @property
    def parameters(self):
        return [
            ToolParameter(
                name="file_path",
                description="Database/raw 下的文件名或路径（本地数据文件区，如 '260205_30min_Total.csv'）；禁止 Database/raw 之外的绝对路径",
                type="string",
                required=True,
            ),
            ToolParameter(
                name="file_type",
                description="文件类型",
                type="string",
                required=False,
                enum=["csv", "excel"],
            ),
        ]

    def execute(self, **kwargs) -> ToolResult:
        file_path = kwargs.get("file_path") or ""
        file_type = kwargs.get("file_type") or "csv"

        try:
            from bond_quant_agent.core.path_guard import resolve_read_path
            file_path = str(resolve_read_path(file_path))

            if file_type == "excel":
                df = self.loader.load_excel(file_path)
            else:
                df = self.loader.load_csv(file_path)

            info = self.loader.get_data_info(df)

            # 生成数据时间范围提示
            time_range_hint = ""
            date_cols = [c for c in df.columns if any(k in c.lower() for k in ['date', 'time', 'datetime'])]
            if date_cols:
                first_date = str(df[date_cols[0]].iloc[0])[:19]
                last_date = str(df[date_cols[0]].iloc[-1])[:19]
                time_range_hint = f"数据时间范围：{first_date} ~ {last_date}（共{len(df)}行）"

            # 根据列名自动提示下一步可用工具
            next_steps = []
            if any(kw in df.columns for kw in ['open', 'high', 'low', 'close']):
                next_steps.append("• 绘制K线图 → chart_tool")
            if any(kw in df.columns for kw in ['close_net_price', 'close_yield']):
                next_steps.append("• 绘制K线图(净价/收益率) → chart_tool(file_path=...)")
            if any(kw in df.columns for kw in ['macd', 'rsi', 'ma']):
                next_steps.append("• 技术指标分析 → 已有指标可直接分析")

            hint = ""
            if next_steps:
                hint = "\n建议下一步：\n" + "\n".join(next_steps[:3])

            # 存入 SessionStore
            data_tag = ""
            if self._session_store is not None:
                from pathlib import Path as _Path
                stem = _Path(file_path).stem if file_path else "data"
                data_tag = f"user:{stem}"
                self._session_store.put(data_tag, df, source="data_loader", file=file_path)
                print(f"[OK] 数据已存入 SessionStore，tag='{data_tag}'")

            inspect_hint = f"。调用 session_store(action='inspect', tag='{data_tag}') 查看完整数据" if data_tag else ""
            return ToolResult(
                success=True,
                message=f"成功加载数据，形状 {df.shape[0]} 行 × {df.shape[1]} 列。{time_range_hint}{hint}{inspect_hint}",
                data={
                    "shape": info["shape"],
                    "columns": info["columns"],
                    "dtypes": info["dtypes"],
                    "missing_values": info["missing_values"],
                    "memory_mb": round(info["memory_usage"], 2),
                    "time_range_hint": time_range_hint,
                    "data_tag": data_tag,
                },
            )
        except Exception as e:
            return ToolResult(
                success=False,
                message="",
                error=f"加载数据失败：{str(e)}",
            )
