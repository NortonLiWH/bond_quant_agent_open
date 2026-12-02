# -*- coding: utf-8 -*-
"""
基础设施 - 文件生命周期管理器

管理磁盘上的非数据库文件（模型文件 .pkl、报告 .md、图表 .png）：
- 数据血缘追溯：记录每个文件的来源工具、时间、类型
- 自动清理：报告/图表保留最近 90 天，模型文件保留最近 10 个版本
- 目录编目：按类型/日期列出所有文件
"""

import time
from pathlib import Path
from typing import Dict, List, Optional


# 保留策略
_RETENTION_DAYS = {
    "reports": 90,    # Database/reports/
    "plots": 90,      # temporal_data/plots/
    "backtest": 90,   # temporal_data/backtest/
}
_MAX_MODEL_VERSIONS = 10  # models/ 保留最近 N 个版本


class DataManager:
    """文件生命周期管理器

    与 SessionStore / Database 的分工：
    - SessionStore：运行时内存数据交换（DataFrame，会话级）
    - Database：结构化数据的持久化存储和查询（SQLite）
    - DataManager：非结构化文件的生命周期管理（.pkl / .md / .png）
    """

    def __init__(self, project_root: Optional[str] = None):
        if project_root is None:
            # __file__ 在 tools/infra/，需 4 层 parent 到项目根
            self._root = Path(__file__).parent.parent.parent.parent
        else:
            self._root = Path(project_root)

        self._temporal_dir = self._root / "temporal_data"
        self._models_dir = self._root / "Database" / "models"
        self._data_dir = self._root / "Database"

    # -----------------------------------------------------------------------
    # 文件血缘追溯
    # -----------------------------------------------------------------------
    def record_provenance(self, file_path: str, source_tool: str,
                          file_type: str = "unknown",
                          metadata: Optional[Dict] = None) -> None:
        """记录文件的数据血缘（来源工具、时间）"""
        provenance_path = Path(file_path).with_suffix(
            Path(file_path).suffix + ".provenance"
        )
        import json
        record = {
            "file": str(file_path),
            "source_tool": source_tool,
            "file_type": file_type,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if metadata:
            record["metadata"] = metadata
        provenance_path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

    # -----------------------------------------------------------------------
    # 自动清理
    # -----------------------------------------------------------------------
    def clean_old_files(self, dry_run: bool = False) -> Dict[str, int]:
        """清理过期文件

        Args:
            dry_run: True 则只统计不删除

        Returns:
            各目录清理的文件数量
        """
        result: Dict[str, int] = {}

        # 报告 / 图表 / 回测结果
        for subdir_name, days in _RETENTION_DAYS.items():
            if subdir_name == "reports":
                # 2026-09-28 起报告位于 Database/reports/（类型/代码两级子目录），递归清理
                subdir = self._data_dir / "reports"
            else:
                subdir = self._temporal_dir / subdir_name
            if not subdir.exists():
                result[subdir_name] = 0
                continue
            cutoff = time.time() - days * 86400
            count = 0
            for f in subdir.rglob("*"):
                if f.is_file() and f.stat().st_mtime < cutoff:
                    if not dry_run:
                        try:
                            f.unlink()
                            # 同时删除血缘文件
                            prov = f.with_suffix(f.suffix + ".provenance")
                            if prov.exists():
                                prov.unlink()
                        except Exception:
                            pass
                    count += 1
            result[subdir_name] = count

        # 模型文件（保留最新版本）
        result["models"] = self._clean_old_models(dry_run)

        return result

    def _clean_old_models(self, dry_run: bool) -> int:
        """清理旧模型文件，保留最近 N 个版本"""
        count = 0
        for subdir in ["trained", "test_run"]:
            models_dir = self._models_dir / subdir
            if not models_dir.exists():
                continue
            pkl_files = sorted(
                models_dir.glob("*.pkl"),
                key=lambda f: f.stat().st_mtime,
                reverse=True,
            )
            if len(pkl_files) > _MAX_MODEL_VERSIONS:
                for old_file in pkl_files[_MAX_MODEL_VERSIONS:]:
                    if not dry_run:
                        try:
                            old_file.unlink()
                            prov = old_file.with_suffix(".pkl.provenance")
                            if prov.exists():
                                prov.unlink()
                        except Exception:
                            pass
                    count += 1
        return count

    # -----------------------------------------------------------------------
    # 目录编目
    # -----------------------------------------------------------------------
    def catalog(self) -> Dict[str, List[Dict]]:
        """按类型列出所有受管文件"""
        result: Dict[str, List[Dict]] = {}

        # 报告（分析类报告库，类型/代码两级子目录递归扫描）
        reports_dir = self._data_dir / "reports"
        if reports_dir.exists():
            result["reports"] = [
                self._file_info(f) for f in sorted(
                    reports_dir.rglob("*.md"),
                    key=lambda f: f.stat().st_mtime, reverse=True
                )
            ]

        # 图表
        plots_dir = self._temporal_dir / "plots"
        if plots_dir.exists():
            result["plots"] = [
                self._file_info(f) for f in sorted(
                    plots_dir.glob("*.png"),
                    key=lambda f: f.stat().st_mtime, reverse=True
                )
            ]

        # 模型
        for subdir in ["trained", "test_run"]:
            models_dir = self._models_dir / subdir
            if models_dir.exists():
                key = f"models_{subdir}"
                result[key] = [
                    self._file_info(f) for f in sorted(
                        models_dir.glob("*.pkl"),
                        key=lambda f: f.stat().st_mtime, reverse=True
                    )
                ]

        # 回测结果
        backtest_dir = self._temporal_dir / "backtest"
        if backtest_dir.exists():
            result["backtest"] = [
                self._file_info(f) for f in sorted(
                    backtest_dir.glob("*"),
                    key=lambda f: f.stat().st_mtime, reverse=True
                ) if f.is_file()
            ]

        return result

    @staticmethod
    def _file_info(path: Path) -> Dict:
        """获取文件信息"""
        stat = path.stat()
        return {
            "filename": path.name,
            "size_kb": round(stat.st_size / 1024, 1),
            "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
            "age_days": round((time.time() - stat.st_mtime) / 86400, 1),
        }
