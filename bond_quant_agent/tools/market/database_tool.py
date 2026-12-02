# -*- coding: utf-8 -*-
"""数据库查询/操作工具

基于 tools.infra.database.Database，提供 LLM 可调用的数据库操作。
支持：查询分析历史、查询因子结果、保存数据、查看数据库目录。

注意：数据使用权限基于明确触发——LLM 调用此工具时需有明确依据
（工作流需求、用户指令、或工具内部逻辑）。
"""

from typing import List

from bond_quant_agent.tools.base import BaseTool, ToolMeta, ToolParameter, ToolResult


class DatabaseTool(BaseTool):
    meta = ToolMeta(
        name="database",
        version="1.0.0",
        category="market",
        description="查询和操作平台数据库：查看分析历史、查询因子结果、"
                    "将 SessionStore 中的数据持久化到 SQLite（save action）、查看数据库目录。",
        changelog="1.1.0: 明确 save action 为 SessionStore 数据持久化入口",
        author="core",
    )

    def __init__(self):
        super().__init__()
        self._db = None

    def _get_db(self):
        """延迟初始化 Database 实例"""
        if self._db is None:
            from bond_quant_agent.tools.infra.database import Database
            self._db = Database()
        return self._db

    @property
    def parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="action",
                description="操作类型：query_history（查询分析历史）/ "
                            "query_factors（查询因子结果）/ "
                            "save（保存数据到数据库）/ "
                            "catalog（查看数据库目录）",
                type="string",
                enum=["query_history", "query_factors", "save", "catalog"],
            ),
            ToolParameter(
                name="bond_code",
                description="债券代码（查询操作时必填）",
                type="string",
                required=False,
            ),
            ToolParameter(
                name="analysis_type",
                description="分析类型（query_history 时可选过滤）",
                type="string",
                required=False,
            ),
            ToolParameter(
                name="frequency",
                description="数据频率（query_factors 时使用，通用频率词汇）：5min/15min/30min/60min/daily 等，默认 daily",
                type="string",
                required=False,
            ),
            ToolParameter(
                name="kline_type",
                description="（已废弃，改用 frequency）DM_API K线类型代码，如 6=日K线；仅向后兼容保留",
                type="string",
                required=False,
            ),
            ToolParameter(
                name="tag",
                description="SessionStore 中的 tag（save 操作时必填）",
                type="string",
                required=False,
            ),
            ToolParameter(
                name="limit",
                description="返回记录数量限制（默认 20）",
                type="integer",
                required=False,
            ),
        ]

    def execute(self, **kwargs) -> ToolResult:
        action = kwargs.get("action") or "catalog"
        bond_code = kwargs.get("bond_code")
        analysis_type = kwargs.get("analysis_type")
        tag = kwargs.get("tag")
        limit = kwargs.get("limit") or 20

        try:
            db = self._get_db()

            if action == "catalog":
                catalog = db.catalog()
                return ToolResult(
                    success=True,
                    message="数据库目录",
                    data=catalog,
                )

            elif action == "query_history":
                results = db.query_history(
                    bond_code=bond_code,
                    analysis_type=analysis_type,
                    limit=limit,
                )
                return ToolResult(
                    success=True,
                    message=f"查询到 {len(results)} 条分析历史",
                    data={"history": results},
                )

            elif action == "query_factors":
                if not bond_code:
                    return ToolResult(success=False, message="query_factors 需要提供 bond_code")
                # 频率解析：优先 frequency（通用词汇），内部转为 DM_API kline_type 代码供 DB 查询
                from bond_quant_agent.workflows.constants import FREQ_TO_KLINE_TYPE
                frequency = kwargs.get("frequency")
                if frequency:
                    kline_type = FREQ_TO_KLINE_TYPE.get(frequency, "6")
                else:
                    kline_type = kwargs.get("kline_type") or "6"
                df = db.load_factors(bond_code, kline_type, latest_only=True)
                if df is None or df.empty:
                    return ToolResult(
                        success=True,
                        message=f"{bond_code} 无因子结果",
                        data={"rows": 0, "columns": []},
                    )
                # 数据经 SessionStore 以 tag 引用交付给 LLM（禁止只回行列数而丢弃数据）
                from bond_quant_agent.workflows.constants import build_tag
                factor_tag = build_tag(bond_code, frequency or str(kline_type), "db_factors")
                if self.session_store:
                    self.session_store.put(factor_tag, df, source="database", rows=len(df))
                return ToolResult(
                    success=True,
                    message=f"加载了 {bond_code} 的因子结果（{len(df)} 行），"
                            f"已存入会话缓存 tag='{factor_tag}'",
                    data={
                        "rows": len(df),
                        "columns": list(df.columns),
                        "data_tag": factor_tag,
                    },
                )

            elif action == "save":
                if not tag or not self.session_store:
                    return ToolResult(success=False, message="save 需要提供 tag 且 SessionStore 必须可用")
                df = self.session_store.get(tag)
                db.save_dataframe(tag.replace(":", "_"), df)
                return ToolResult(
                    success=True,
                    message=f"已将 tag='{tag}' 的数据保存到数据库",
                )

            else:
                return ToolResult(success=False, message=f"未知操作：{action}")

        except Exception as e:
            return ToolResult(success=False, message=f"数据库操作失败：{e}", error=str(e))
