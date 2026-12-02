# -*- coding: utf-8 -*-
"""
基础设施 - 分层缓存管理器

替代当前一刀切的缓存清理策略，实施分层 TTL 缓存管理：
- 实时行情（bond_realtime）：TTL=0（永不缓存）
- 日内K线（5min/30min/60min）：当天有效
- 日K线（daily）：7 天
- 基本面/债券信息：30 天
"""

import os
import time
from pathlib import Path
from typing import Dict, List, Optional


# TTL 配置（秒）
_TTL_MAP: Dict[str, int] = {
    "bond_realtime": 0,          # 永不缓存
    "kline_5min": 86400,         # 1 天
    "kline_30min": 86400,        # 1 天
    "kline_60min": 86400,        # 1 天
    "kline_daily": 604800,       # 7 天
    "bond_info": 2592000,        # 30 天
    "fundamental": 2592000,      # 30 天
}

_DEFAULT_TTL = 86400  # 默认 1 天


class CacheManager:
    """分层 TTL 缓存管理器

    管理 temporal_data/raw/dm_api_cache/ 目录下的缓存文件，
    根据数据类型实施不同的过期策略。
    """

    def __init__(self, cache_dir: Optional[str] = None):
        if cache_dir is None:
            # 默认缓存目录：__file__ 在 tools/infra/，需 4 层 parent 到项目根
            project_root = Path(__file__).parent.parent.parent.parent
            cache_dir = str(project_root / "temporal_data" / "raw" / "dm_api_cache")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_ttl(self, data_type: str) -> int:
        """获取数据类型的 TTL（秒）

        匹配规则（自精确到兜底）：
          1. 精确命中 _TTL_MAP（如 kline_5min / bond_realtime / bond_info）
          2. 其余 kline_* 前缀统一按日K线 TTL（覆盖 weekly/monthly/未知频率）
          3. 完全未知类型 → 默认 TTL

        注意：禁止用 key.split("_")[0] 做前缀匹配——"bond_date" 会误命中
        "bond_realtime"（TTL=0，永不缓存），"kline_weekly" 会误命中 "kline_5min"。
        """
        if data_type in _TTL_MAP:
            return _TTL_MAP[data_type]
        if data_type.startswith("kline_"):
            return _TTL_MAP["kline_daily"]
        return _DEFAULT_TTL

    def is_expired(self, file_path: Path, data_type: str = "") -> bool:
        """判断缓存文件是否过期"""
        if not file_path.exists():
            return True
        ttl = self.get_ttl(data_type)
        if ttl == 0:
            return True  # TTL=0 表示永不缓存
        mtime = file_path.stat().st_mtime
        return (time.time() - mtime) > ttl

    def get_valid_cache(self, data_type: str, bond_code: str) -> Optional[Path]:
        """查找有效的缓存文件"""
        pattern = f"*{data_type}*{bond_code}*"
        candidates = list(self.cache_dir.glob(pattern))
        if not candidates:
            # 尝试更宽泛的匹配
            pattern = f"*{bond_code}*{data_type}*"
            candidates = list(self.cache_dir.glob(pattern))

        # 按修改时间倒序，返回第一个未过期的
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for f in candidates:
            if not self.is_expired(f, data_type):
                return f
        return None

    def clean_expired(self, data_type: Optional[str] = None) -> int:
        """清理过期的缓存文件

        Args:
            data_type: 指定数据类型清理，None 表示清理所有过期文件

        Returns:
            清理的文件数量
        """
        count = 0
        if data_type:
            patterns = [f"*{data_type}*"]
        else:
            patterns = ["*.csv"]

        for pattern in patterns:
            for f in self.cache_dir.glob(pattern):
                # 从文件名推断数据类型
                inferred_type = self._infer_data_type(f.name)
                if self.is_expired(f, inferred_type):
                    try:
                        f.unlink()
                        count += 1
                    except Exception:
                        pass
        return count

    def clean_all(self) -> int:
        """清理所有缓存文件"""
        count = 0
        for f in self.cache_dir.glob("*.csv"):
            try:
                f.unlink()
                count += 1
            except Exception:
                pass
        return count

    def list_caches(self) -> List[Dict]:
        """列出所有缓存文件及其状态"""
        result = []
        for f in sorted(self.cache_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True):
            inferred_type = self._infer_data_type(f.name)
            stat = f.stat()
            result.append({
                "filename": f.name,
                "data_type": inferred_type,
                "size_kb": round(stat.st_size / 1024, 1),
                "age_hours": round((time.time() - stat.st_mtime) / 3600, 1),
                "ttl_hours": round(self.get_ttl(inferred_type) / 3600, 1),
                "expired": self.is_expired(f, inferred_type),
            })
        return result

    @staticmethod
    def _infer_data_type(filename: str) -> str:
        """从文件名推断数据类型"""
        name_lower = filename.lower()
        if "realtime" in name_lower:
            return "bond_realtime"
        for freq in ["5min", "30min", "60min", "daily"]:
            if freq in name_lower:
                return f"kline_{freq}"
        if "factor" in name_lower:
            return "kline_daily"  # 因子文件按日K线 TTL
        if "info" in name_lower or "bond_date" in name_lower:
            return "bond_info"
        return "unknown"
