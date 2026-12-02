"""
核心配置模块
============
管理整个量化模型系统的全局配置
"""

import os
import json
from pathlib import Path
from typing import Dict, Optional, Any


class Config:
    """全局配置管理类"""
    
    # 项目根目录（config.py -> core/ -> bond_quant_agent/ -> 项目根）
    PROJECT_ROOT = Path(__file__).parent.parent.parent
    
    # 主包目录
    PACKAGE_DIR = PROJECT_ROOT / "bond_quant_agent"
    
    # 功能模块目录
    INTERACTION_DIR = PACKAGE_DIR / "interaction"
    LLM_ENGINE_DIR = PACKAGE_DIR / "llm_engine"
    
    # 工具体系目录
    TOOLS_DIR = PACKAGE_DIR / "tools"
    
    # 外部目录
    TEMPLATES_DIR = PROJECT_ROOT / "Database" / "templates"
    DM_API_DIR = PROJECT_ROOT / "DM API"
    # 本地数据文件区（用户准备的 CSV/Excel 数据文件的唯一归宿；
    # data_loader 相对路径解析基准，与 Web 侧边栏「数据来源」同口径）
    DATABASE_RAW_DIR = PROJECT_ROOT / "Database" / "raw"

    # 临时数据区（2026-09-28 由 data/ 与 results/ 合并而来，扁平结构）
    # raw/ 仅存运行时产物（DM API 缓存 dm_api_cache/、cache_manager 管理的临时 CSV），
    # 不是本地数据文件区（那是 Database/raw/）
    TEMPORAL_DATA_DIR = PROJECT_ROOT / "temporal_data"
    DATA_RAW_DIR = TEMPORAL_DATA_DIR / "raw"
    DATA_FEATURES_DIR = TEMPORAL_DATA_DIR / "features"
    DATA_MEMORY_DIR = PACKAGE_DIR / "memory"

    # 会话要素库（运行存储域，2026-11-18）：历史上下文 / 会话状态 / 缓存资源
    # 与 Database（分析结果沉淀）、Factorsbase（因子库）平级，不计入 4 层 + 2 库
    SESSION_BASE_DIR = PROJECT_ROOT / "Sessionbase"

    # 数据库·因子记忆分区（2026-11-18：因子记忆属数据库，不属因子库）
    FACTOR_MEMORY_DIR = PROJECT_ROOT / "Database" / "factor_memory"
    
    # 模型目录
    MODELS_TRAINED_DIR = PROJECT_ROOT / "Database" / "models" / "trained"
    MODELS_CONFIGS_DIR = PROJECT_ROOT / "Database" / "models" / "configs"
    MODELS_REPORTS_DIR = PROJECT_ROOT / "Database" / "models" / "reports"
    
    # 结果目录
    RESULTS_PREDICTIONS_DIR = TEMPORAL_DATA_DIR / "predictions"
    RESULTS_REPORTS_DIR = PROJECT_ROOT / "Database" / "reports"
    RESULTS_PLOTS_DIR = TEMPORAL_DATA_DIR / "plots"
    
    # 策略目录
    STRATEGIES_DIR = PROJECT_ROOT / "strategies"
    
    def __init__(self, config_file: Optional[str] = None):
        """
        初始化配置
        
        Args:
            config_file: 配置文件路径
        """
        self.config_file = config_file
        self._config: Dict[str, Any] = {}
        
        if config_file and os.path.exists(config_file):
            self.load_config(config_file)
    
    def load_config(self, config_file: str) -> Dict[str, Any]:
        """加载配置文件"""
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                self._config = json.load(f)
            print(f"[OK] 已加载配置文件：{config_file}")
            return self._config
        except Exception as e:
            print(f"[WARN] 配置文件读取失败：{e}")
            return {}
    
    def save_config(self, config_file: str) -> bool:
        """保存配置文件"""
        try:
            with open(config_file, 'w', encoding='utf-8') as f:
                json.dump(self._config, f, indent=2, ensure_ascii=False)
            print(f"[OK] 配置已保存：{config_file}")
            return True
        except Exception as e:
            print(f"[ERROR] 配置保存失败：{e}")
            return False
    
    def get(self, key: str, default: Any = None) -> Any:
        """获取配置项"""
        return self._config.get(key, default)
    
    def set(self, key: str, value: Any) -> None:
        """设置配置项"""
        self._config[key] = value
    
    def get_all(self) -> Dict[str, Any]:
        """获取所有配置"""
        return self._config.copy()
    
    @classmethod
    def ensure_directories(cls):
        """确保所有必要的目录存在"""
        directories = [
            cls.DATABASE_RAW_DIR,
            cls.TEMPORAL_DATA_DIR,
            cls.DATA_RAW_DIR,
            cls.DATA_FEATURES_DIR,
            cls.DATA_MEMORY_DIR,
            cls.SESSION_BASE_DIR,
            cls.FACTOR_MEMORY_DIR,
            cls.MODELS_TRAINED_DIR,
            cls.MODELS_CONFIGS_DIR,
            cls.MODELS_REPORTS_DIR,
            cls.RESULTS_PREDICTIONS_DIR,
            cls.RESULTS_REPORTS_DIR,
            cls.RESULTS_PLOTS_DIR,
            cls.TEMPLATES_DIR,
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
        
        print("[OK] 所有目录已创建")


# 全局配置实例
global_config = Config()

# 创建必要的目录
global_config.ensure_directories()
