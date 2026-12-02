# -*- coding: utf-8 -*-
"""
SessionStore 工具 — LLM 可调用的数据缓存管理

职责：工具间 DataFrame 传递与查看。
持久化由其他工具负责（database → SQLite，csv_writer → CSV）。

Actions:
- inspect(tag): 查看完整 DataFrame（逐行展示）
- list(): 列出所有缓存数据及元数据
- get(tag, rows): 查看前 N 行
- remove(tag): 移除指定缓存
- summary(): 整体摘要
"""

from typing import List

import pandas as pd

from bond_quant_agent.tools.base import BaseTool, ToolMeta, ToolParameter, ToolResult


# inspect 大数据集阈值：超过此行数时使用摘要+采样模式
_LARGE_DATASET_THRESHOLD = 500


class SessionStoreTool(BaseTool):
    """SessionStore 数据缓存管理工具

    由 Agent 注入 session_store 实例后，LLM 可通过此工具：
    - 查看工具执行后存入的完整 DataFrame 数据
    - 列出、移除缓存条目
    - 获取缓存整体摘要

    工具间 DataFrame 传递通过 session_store 内存完成（tag 寻址），
    持久化（SQLite/CSV）由 database / csv_writer 工具负责。
    """

    meta = ToolMeta(
        name="session_store",
        version="1.0.0",
        category="data",
        description=(
            "管理工具间传递的 DataFrame 缓存。"
            "dm_api/data_loader/data_cleaner/factor_pool 执行后，数据存入 SessionStore 并返回 data_tag。"
            "使用 inspect 查看完整数据（逐行展示）、list 查看所有缓存、remove 移除条目。"
            "持久化请使用 database(action='save') 存入 SQLite 或 csv_writer 导出 CSV。"
        ),
        author="core",
    )

    @property
    def parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="action",
                description=(
                    "操作类型：inspect（查看完整数据）/ list（列出所有缓存）/ "
                    "get（查看前N行）/ remove（移除缓存）/ summary（整体摘要）"
                ),
                type="string",
                enum=["inspect", "list", "get", "remove", "summary"],
            ),
            ToolParameter(
                name="tag",
                description="目标数据标签（inspect/get/remove 时必填）",
                type="string",
                required=False,
            ),
            ToolParameter(
                name="rows",
                description="返回行数限制（仅 get 有效，默认 20）",
                type="integer",
                required=False,
            ),
        ]

    def execute(self, **kwargs) -> ToolResult:
        action = kwargs.get("action") or ""
        tag = kwargs.get("tag") or ""
        rows = kwargs.get("rows") or 20

        if not self.session_store:
            return ToolResult(
                success=False,
                message="",
                error="SessionStore 未初始化，无法执行操作。",
            )

        try:
            if action == "inspect":
                return self._action_inspect(tag)
            elif action == "list":
                return self._action_list()
            elif action == "get":
                return self._action_get(tag, rows)
            elif action == "remove":
                return self._action_remove(tag)
            elif action == "summary":
                return self._action_summary()
            else:
                return ToolResult(
                    success=False,
                    message="",
                    error=f"未知 action：'{action}'。支持：inspect / list / get / remove / summary",
                )
        except KeyError as e:
            return ToolResult(success=False, message="", error=str(e))
        except Exception as e:
            return ToolResult(success=False, message="", error=f"session_store 执行失败：{e}")

    # ------------------------------------------------------------------
    # Action 实现
    # ------------------------------------------------------------------

    def _action_inspect(self, tag: str) -> ToolResult:
        """查看完整 DataFrame（大数据集返回摘要+等间隔采样）"""
        if not tag:
            return ToolResult(
                success=False, message="",
                error="inspect 需要提供 tag 参数。使用 session_store(action='list') 查看所有可用 tag。",
            )

        df = self.session_store.get(tag)  # 不存在会抛 KeyError
        total_rows = len(df)

        if total_rows <= _LARGE_DATASET_THRESHOLD:
            # 小数据集：完整展示
            text = df.to_string(index=True)
            msg = f"tag='{tag}' 完整数据（{total_rows}行 × {len(df.columns)}列）"
            return ToolResult(success=True, message=msg, data={"content": text, "rows": total_rows})
        else:
            # 大数据集：统计摘要 + 等间隔采样
            summary_lines = [
                f"tag='{tag}' 数据摘要（{total_rows}行 × {len(df.columns)}列，超过{_LARGE_DATASET_THRESHOLD}行阈值）",
                "",
                "【统计摘要】",
                df.describe().to_string(),
                "",
                f"【等间隔采样（共{_LARGE_DATASET_THRESHOLD}行）】",
            ]
            # 等间隔采样
            step = max(1, total_rows // _LARGE_DATASET_THRESHOLD)
            sampled = df.iloc[::step].head(_LARGE_DATASET_THRESHOLD)
            summary_lines.append(sampled.to_string(index=True))

            text = "\n".join(summary_lines)
            msg = f"tag='{tag}' 大数据摘要（{total_rows}行，采样展示{_LARGE_DATASET_THRESHOLD}行）"
            return ToolResult(success=True, message=msg, data={"content": text, "rows": total_rows})

    def _action_list(self) -> ToolResult:
        """列出所有缓存条目及元数据"""
        entries = self.session_store.list()
        if not entries:
            return ToolResult(success=True, message="SessionStore 当前为空，无缓存数据。")

        lines = [f"SessionStore 共 {len(entries)} 条缓存："]
        for entry in entries:
            tag = entry.get("tag", "?")
            rows = entry.get("rows", "?")
            cols = entry.get("columns", [])
            created = entry.get("created_at", "")
            source = entry.get("source", "?")
            lines.append(
                f"  [{tag}]  {rows}行 × {len(cols)}列  "
                f"来源={source}  创建={created}"
            )
        return ToolResult(
            success=True,
            message="\n".join(lines),
            data={"entries": entries, "count": len(entries)},
        )

    def _action_get(self, tag: str, rows: int) -> ToolResult:
        """查看前 N 行数据"""
        if not tag:
            return ToolResult(
                success=False, message="",
                error="get 需要提供 tag 参数。",
            )

        df = self.session_store.get(tag)
        n = int(rows) if rows else 20
        preview = df.head(n)
        text = preview.to_string(index=True)
        msg = f"tag='{tag}' 前 {min(n, len(df))} 行（共 {len(df)} 行）"
        return ToolResult(success=True, message=msg, data={"content": text, "rows_shown": min(n, len(df))})

    def _action_remove(self, tag: str) -> ToolResult:
        """移除指定缓存条目"""
        if not tag:
            return ToolResult(
                success=False, message="",
                error="remove 需要提供 tag 参数。",
            )

        if not self.session_store.exists(tag):
            return ToolResult(
                success=False, message="",
                error=f"tag='{tag}' 不存在于 SessionStore 中。",
            )

        self.session_store.remove(tag)
        return ToolResult(success=True, message=f"已移除 tag='{tag}' 的缓存数据。")

    def _action_summary(self) -> ToolResult:
        """返回 SessionStore 整体摘要"""
        summary_text = self.session_store.summary()
        return ToolResult(success=True, message=summary_text)
