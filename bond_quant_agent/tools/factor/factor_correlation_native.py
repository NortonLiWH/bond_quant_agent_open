# -*- coding: utf-8 -*-
"""
因子相关性计算工具（LangChain 原生 @tool 版本）

计算量化因子之间的相关性矩阵，帮助 LLM 识别多重共线性问题。
支持从 CSV 文件或 SessionStore 数据源读取因子数据。

v1.0.0：初始版本，基于 correlation.py 脚本封装为原子工具
v2.0.0：抽取核心逻辑 _run_correlation；新增 make_factor_correlation(store) 工厂，
        SessionStore 模式从"暂未集成"改为可用（loader 优先注册工厂版，注入 store 闭包）。
"""

from pathlib import Path
from typing import Optional, List

import pandas as pd
from langchain_core.tools import tool
from pydantic import Field


def _load_df(source_type: str, data_source: str, store) -> Optional[pd.DataFrame]:
    """按数据源类型加载 DataFrame（file=CSV；session=SessionStore tag）

    Args:
        source_type: file / session
        data_source: CSV 路径 或 SessionStore tag
        store:       SessionStore 实例（session 模式必需；file 模式可传 None）

    Returns:
        DataFrame 或 None（错误信息通过异常/返回 None 由调用方提示）
    """
    if source_type == "file":
        file_path = Path(data_source)
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在：{data_source}")
        return pd.read_csv(file_path)
    if source_type == "session":
        if store is None:
            raise RuntimeError("SessionStore 未注入，无法使用 session 模式（需通过 make_factor_correlation 创建实例）")
        if not store.exists(data_source):
            raise KeyError(f"SessionStore 中不存在 tag='{data_source}'")
        return store.get(data_source)
    raise ValueError(f"未知的 source_type：{source_type}，仅支持 file / session")


def _run_correlation(
    df: pd.DataFrame,
    data_source: str,
    factor_columns: Optional[str],
    output_path: Optional[str],
) -> str:
    """核心逻辑：计算相关性矩阵并格式化输出（两版 @tool 共用）"""
    # 确定因子列
    if factor_columns:
        cols = [c.strip() for c in factor_columns.split(",")]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            return f"执行失败：以下列在数据中不存在：{missing}\n可用列：{list(df.columns)}"
        factor_cols = cols
    else:
        # 自动检测数值列（排除常见非因子列）
        exclude_cols = {"date", "datetime", "time", "timestamp", "code", "symbol", "name",
                       "target", "label", "return", "price", "open", "high", "low", "close",
                       "volume", "amount"}
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        factor_cols = [c for c in numeric_cols if c.lower() not in exclude_cols]

        if not factor_cols:
            return f"执行失败：未检测到数值型因子列。数据列：{list(df.columns)}"

    # 计算相关性矩阵
    try:
        corr_matrix = df[factor_cols].corr()
    except Exception as e:
        return f"执行失败：计算相关性矩阵时出错：{e}"

    # 格式化输出
    result_lines = [
        f"执行成功：因子相关性分析完成",
        f"数据源：{data_source}",
        f"因子数量：{len(factor_cols)}",
        f"样本量：{len(df)}",
        "",
        "📊 相关性矩阵（上三角）："
    ]

    # 上三角矩阵展示（避免重复）
    n = len(factor_cols)
    if n <= 20:
        for i in range(n):
            row_vals = []
            for j in range(i + 1, n):
                corr_val = corr_matrix.iloc[i, j]
                row_vals.append(f"{factor_cols[j]}={corr_val:+.3f}")
            if row_vals:
                result_lines.append(f"  {factor_cols[i]}: {', '.join(row_vals)}")
    else:
        result_lines.append(f"  （因子数 {n} 较多，仅展示高度相关对）")

    # 识别高度相关因子对（|corr| > 0.7）
    high_corr_pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) > 0.7:
                high_corr_pairs.append((factor_cols[i], factor_cols[j], corr_val))

    if high_corr_pairs:
        result_lines.append("")
        result_lines.append(f"⚠️ 高度相关因子对（|corr| > 0.7，共 {len(high_corr_pairs)} 对）：")
        for f1, f2, val in sorted(high_corr_pairs, key=lambda x: abs(x[2]), reverse=True):
            result_lines.append(f"  {f1} ↔ {f2}: {val:+.4f}")

        result_lines.append("")
        result_lines.append("💡 多重共线性建议：")
        result_lines.append("  以下因子与其他因子高度相关，可考虑剔除以降低冗余：")

        corr_count = {}
        for f1, f2, _ in high_corr_pairs:
            corr_count[f1] = corr_count.get(f1, 0) + 1
            corr_count[f2] = corr_count.get(f2, 0) + 1

        for factor, count in sorted(corr_count.items(), key=lambda x: x[1], reverse=True)[:5]:
            result_lines.append(f"    - {factor}（参与 {count} 个高相关对）")
    else:
        result_lines.append("")
        result_lines.append("✅ 无高度相关因子对（|corr| ≤ 0.7），因子独立性良好")

    # 可选：保存到文件
    if output_path:
        try:
            out_path = Path(output_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            corr_matrix.to_csv(out_path, index=True, encoding="utf-8-sig")
            result_lines.append("")
            result_lines.append(f"📁 相关性矩阵已保存至：{output_path}")
        except Exception as e:
            result_lines.append("")
            result_lines.append(f"⚠️ 保存文件失败：{e}")

    return "\n".join(result_lines)


def _corr_tool_body(store, data_source: str, factor_columns: Optional[str],
                    source_type: str, output_path: Optional[str]) -> str:
    """两版 @tool 共用的执行体（数据加载 + 核心计算）"""
    try:
        df = _load_df(source_type, data_source, store)
    except FileNotFoundError as e:
        return f"执行失败：{e}"
    except KeyError as e:
        return f"执行失败：{e}"
    except (RuntimeError, ValueError) as e:
        return f"执行失败：{e}"
    except Exception as e:
        return f"执行失败：加载数据时出错：{e}"
    return _run_correlation(df, data_source, factor_columns, output_path)


@tool
def factor_correlation(
    data_source: str = Field(
        description="数据源：CSV 文件路径（相对或绝对路径）或 SessionStore 中的 data_tag"
    ),
    factor_columns: Optional[str] = Field(
        default=None,
        description="要计算相关性的因子列名，逗号分隔。若不指定则自动检测所有数值列。"
        "示例：'momentum_20,volatility_20,rsi_14,macd'"
    ),
    source_type: str = Field(
        default="file",
        description="数据源类型：file（CSV 文件）或 session（SessionStore tag）",
        examples=["file", "session"]
    ),
    output_path: Optional[str] = Field(
        default=None,
        description="可选：保存相关性矩阵到 CSV 文件的路径。若不指定则仅返回结果不保存。"
    ),
) -> str:
    """计算量化因子之间的相关性矩阵。

    使用场景：
    - 因子分析前检查多重共线性，识别高度相关的因子对
    - 因子筛选时参考相关性，避免保留冗余因子
    - 构建因子组合时了解因子间关系

    输入：
    - data_source：CSV 文件路径或 SessionStore tag
    - factor_columns：指定因子列（逗号分隔），或留空自动检测
    - source_type：file 或 session（session 需通过 make_factor_correlation 注入的实例）
    - output_path：可选，保存结果到 CSV

    输出：
    - 相关性矩阵（上三角展示，避免重复信息）
    - 高度相关因子对列表（|corr| > 0.7）
    - 建议剔除的冗余因子
    """
    # 模块级版本：无注入 store，session 模式不可用（file 模式可用）
    return _corr_tool_body(None, data_source, factor_columns, source_type, output_path)


factor_correlation.metadata = {"category": "factor", "tags": ["correlation", "analysis"]}


def make_factor_correlation(store):
    """创建支持 SessionStore 的 factor_correlation 工具实例（闭包工厂）。

    通过闭包捕获 SessionStore，使 source_type='session' 可用（读因子 tag 数据算相关矩阵）。
    由 loader 的 discover_all_tools 识别（_IS_TOOL_FACTORY）并优先注册工厂版本，注入 store。

    Args:
        store: SessionStore 实例

    Returns:
        LangChain @tool 工具实例（name 为 ``factor_correlation``）
    """

    @tool("factor_correlation")
    def factor_correlation_session(
        data_source: str = Field(
            description="数据源：CSV 文件路径（相对或绝对路径）或 SessionStore 中的 data_tag"
        ),
        factor_columns: Optional[str] = Field(
            default=None,
            description="要计算相关性的因子列名，逗号分隔。若不指定则自动检测所有数值列。",
        ),
        source_type: str = Field(
            default="file",
            description="数据源类型：file（CSV 文件）或 session（SessionStore tag）",
            examples=["file", "session"],
        ),
        output_path: Optional[str] = Field(
            default=None,
            description="可选：保存相关性矩阵到 CSV 文件的路径。若不指定则仅返回结果不保存。",
        ),
    ) -> str:
        """计算量化因子之间的相关性矩阵（支持 SessionStore 数据源）。

        因子分析后常需检查组合内因子的多重共线性——可传 factor 结果的 SessionStore tag
        （source_type='session'），用组合内因子清单的因子值算相关矩阵，识别冗余因子。
        """
        return _corr_tool_body(store, data_source, factor_columns, source_type, output_path)

    factor_correlation_session.metadata = {
        "category": "factor", "tags": ["correlation", "analysis"],
    }
    return factor_correlation_session


# 工厂函数标识：discover_all_tools 据此识别并调用 make_factor_correlation(store)
make_factor_correlation._IS_TOOL_FACTORY = True