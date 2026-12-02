# -*- coding: utf-8 -*-
"""本地文件访问边界。

约定（与架构文件一致）：
- 读取：只允许 ``Database/raw/`` 及其子目录（用户本地数据文件区）；
- 写入：只允许 ``temporal_data/`` 及其子目录（运行时产物区）。

工具层统一调用本模块，避免 LLM 通过绝对路径读取或覆盖允许目录之外的文件。
"""

from pathlib import Path
from typing import Iterable, Optional, Union

from bond_quant_agent.core.config import global_config


class PathAccessError(ValueError):
    """路径超出允许目录。"""


def _resolve_within(
    path: Union[str, Path],
    roots: Iterable[Path],
    action: str,
) -> Path:
    text = str(path or "").strip()
    if not text:
        raise PathAccessError(f"{action}路径不能为空")

    root_list = [Path(r).resolve() for r in roots]
    raw = Path(text).expanduser()
    project_root = Path(global_config.PROJECT_ROOT).resolve()

    if raw.is_absolute():
        candidates = [raw]
    else:
        # 兼容两种相对写法：'foo.csv'（相对默认根目录）与 'Database/raw/foo.csv'（相对项目根）
        project_relative = raw.parts and raw.parts[0] in {"Database", "temporal_data", "Sessionbase", "Factorsbase"}
        if project_relative:
            candidates = [project_root / raw, root_list[0] / raw]
        else:
            candidates = [root_list[0] / raw, project_root / raw]

    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        for root in root_list:
            if resolved == root or resolved.is_relative_to(root):
                return resolved

    allowed = "、".join(str(r) for r in root_list)
    raise PathAccessError(f"{action}路径必须位于 {allowed} 下：{text}")


def resolve_read_path(path: Union[str, Path]) -> Path:
    """解析读取路径：只允许 Database/raw 及其子目录。"""
    return _resolve_within(path, [global_config.DATABASE_RAW_DIR], "读取")


def resolve_write_path(
    path: Union[str, Path],
    roots: Optional[Iterable[Path]] = None,
) -> Path:
    """解析写入路径：默认只允许 temporal_data 及其子目录；可显式传入额外允许根目录。"""
    return _resolve_within(
        path,
        roots if roots is not None else [global_config.TEMPORAL_DATA_DIR],
        "写入",
    )
