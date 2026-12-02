# -*- coding: utf-8 -*-
"""
DM API 数据获取工具
==================
DM Quant API 数据调用接口，含连接器和 LLM 可调用工具。

功能：
1. 连接 DM Quant API
2. 获取债券市场数据（高频序列、日期序列、实时行情等）
3. 获取宏观经济数据（EDB）
4. 获取货币市场数据
5. 获取期货数据
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timedelta
import json
import os
import re
import time
from datetime import date

from bond_quant_agent.core.config import global_config
from bond_quant_agent.tools.base import BaseTool, ToolMeta, ToolParameter, ToolResult

# 导入 DM Quant API 客户端
try:
    from dm_quant_api_client import DMQuantApiClient
except ImportError:
    print("[WARN] dm_quant_api_client 未安装，请运行: pip install dm-quant-api-client")
    DMQuantApiClient = None


class DM_API_Connector:
    """DM API 连接器类"""
    
    def __init__(self, api_key_file: Optional[str] = None, 
                 bond_codes_file: Optional[str] = None,
                 pythonic: bool = True):
        """
        初始化 DM API 连接器
        
        Args:
            api_key_file: API 密钥文件路径
            bond_codes_file: 债券指标代码配置文件路径（JSON 格式）
            pythonic: 是否使用 Pythonic 命名风格（推荐 True，使用 snake_case）
        """
        self.client = None
        self.pythonic = pythonic
        self.api_key = None
        self.sm4_key = None
        # 加载债券代码配置
        self.bond_codes = self._load_bond_codes(bond_codes_file)
        
        # 加载 API 密钥：优先环境变量（.env 由 agent_main 启动时注入），回退密钥文件
        env_app_key = os.environ.get("DM_APP_KEY")
        env_sm4_key = os.environ.get("DM_SM4_KEY")
        if env_app_key and env_sm4_key:
            self.api_key = env_app_key
            self.sm4_key = env_sm4_key
            print("[OK] API 密钥已从环境变量加载（DM_APP_KEY / DM_SM4_KEY）")
        elif api_key_file:
            self.load_api_key(api_key_file)
        else:
            # 默认从当前目录加载密钥（模块化平台独立运行）
            default_key_file = Path(__file__).parent.parent.parent.parent / 'DM API' / '密钥.txt'
            if default_key_file.exists():
                self.load_api_key(str(default_key_file))
        
        # 初始化客户端
        if self.api_key and self.sm4_key:
            self._init_client()
    
    def _init_client(self):
        """初始化 DM Quant API 客户端"""
        if DMQuantApiClient is None:
            print("[ERROR] dm_quant_api_client 未安装")
            return
        
        try:
            self.client = DMQuantApiClient(
                app_key=self.api_key,
                sm4_key=self.sm4_key,
                pythonic=self.pythonic
            )
            print(f"[OK] DM Quant API 客户端已初始化（pythonic={self.pythonic}）")
        except Exception as e:
            print(f"[ERROR] DM Quant API 客户端初始化失败：{e}")
            self.client = None
    
    def _load_bond_codes(self, config_file: Optional[str] = None) -> Dict[str, Dict[str, str]]:
        """
        加载债券指标代码配置
        
        Args:
            config_file: 配置文件路径
        
        Returns:
            债券指标代码字典
        """
        # 默认配置
        default_codes = {
            '10Y': {
                'yield': 'S5700475',  # 10 年期国债收益率
                'price': 'S5700476',  # 10 年期国债价格
            },
            '30Y': {
                'yield': 'S5700477',  # 30 年期国债收益率
                'price': 'S5700478',  # 30 年期国债价格
            },
            '10Y_CDB': {
                'yield': 'S5700479',  # 10 年期国开债收益率
            }
        }
        
        if config_file and Path(config_file).exists():
            try:
                with open(config_file, 'r', encoding='utf-8') as f:
                    codes = json.load(f)
                print(f"[OK] 已从配置文件加载债券指标代码：{config_file}")
                return codes
            except Exception as e:
                print(f"[WARN] 加载债券指标代码配置失败，使用默认配置：{e}")
        
        return default_codes
    
    def load_api_key(self, key_file: str) -> bool:
        """
        加载 API 密钥
        
        Args:
            key_file: 密钥文件路径
        
        Returns:
            是否加载成功
        """
        try:
            with open(key_file, 'r', encoding='utf-8') as f:
                content = f.read().strip()
            
            # 解析密钥文件（支持 Appkey/App secret 格式）
            api_key_match = re.search(r'Appkey[：:][:\s]*(\S+)', content)
            sm4_key_match = re.search(r'App secret[：:][:\s]*(\S+)', content)
            
            if api_key_match and sm4_key_match:
                self.api_key = api_key_match.group(1)
                self.sm4_key = sm4_key_match.group(1)
                print(f"[OK] API 密钥已加载：{key_file}")
                return True
            else:
                # 尝试 JSON 格式
                try:
                    key_data = json.loads(content)
                    self.api_key = key_data.get('app_key', key_data.get('appkey', key_data.get('api_key', '')))
                    self.sm4_key = key_data.get('sm4_key', key_data.get('app_secret', key_data.get('appsecret', '')))
                    if self.api_key and self.sm4_key:
                        print(f"[OK] API 密钥已加载（JSON格式）：{key_file}")
                        return True
                except json.JSONDecodeError:
                    pass
                
                print(f"[ERROR] 密钥文件格式不正确，应为 'Appkey: xxx\nApp secret: xxx' 格式")
                return False
                
        except FileNotFoundError:
            print(f"[ERROR] 密钥文件不存在：{key_file}")
            return False
        except PermissionError:
            print(f"[ERROR] 无权限读取密钥文件：{key_file}")
            return False
        except Exception as e:
            print(f"[ERROR] 加载 API 密钥失败：{e}")
            return False
    
    def _clamp_date_range(self, start_datetime: Optional[str], end_datetime: Optional[str],
                           max_days: int, data_type_label: str = "") -> Tuple[Optional[str], Optional[str]]:
        """
        自动截断超过时间跨度限制的日期范围（含首尾），避免 API 返回日期超限错误。
        
        Args:
            start_datetime: 开始时间（YYYY-MM-DD 或 YYYY-MM-DD HH:MM:SS）
            end_datetime: 结束时间（YYYY-MM-DD 或 YYYY-MM-DD HH:MM:SS）
            max_days: 最大允许自然日跨度（含首尾）
            data_type_label: 数据类型标签（仅用于日志）
        
        Returns:
            (start_datetime, end_datetime) 调整后的日期范围
        """
        if not start_datetime or not end_datetime:
            return start_datetime, end_datetime

        try:
            # 只取日期部分计算跨度
            start_date_str = start_datetime[:10]
            end_date_str = end_datetime[:10]
            start_dt = datetime.strptime(start_date_str, "%Y-%m-%d")
            end_dt = datetime.strptime(end_date_str, "%Y-%m-%d")

            # API 使用含首尾的自然日跨度: (end - start).days + 1
            actual_days = (end_dt - start_dt).days + 1
            if actual_days > max_days:
                new_start_dt = end_dt - timedelta(days=max_days - 1)
                # 保留原起始时间的时分秒部分
                time_part = start_datetime[11:] if len(start_datetime) > 10 else "00:00:00"
                new_start_str = new_start_dt.strftime("%Y-%m-%d") + " " + time_part
                print(f"[WARN] ⏰ {data_type_label}时间跨度 {actual_days} 天（含首尾）超过限制 {max_days} 天，"
                      f"自动调整起始日期为 {new_start_str}")
                return new_start_str, end_datetime
        except (ValueError, TypeError):
            pass

        return start_datetime, end_datetime

    def _retry_with_clamped_date(self, data: Dict, api_path: str, use_cache: bool,
                                  return_type: str, max_days: int) -> Optional[pd.DataFrame]:
        """
        当 API 返回日期跨度超限错误时，自动调整结束日期到限额内并重试。
        
        Args:
            data: 请求参数字典
            api_path: API 路径
            use_cache: 是否使用缓存
            return_type: 返回类型
            max_days: 最大允许自然日跨度（含首尾）
        
        Returns:
            重试后的数据 DataFrame，或 None
        """
        # 确定日期字段名（支持 start_datetime 或 start_date）
        start_field = "start_datetime" if "start_datetime" in data else "start_date"
        end_field = "end_datetime" if "end_datetime" in data else "end_date"

        start_val = data.get(start_field, "")
        end_val = data.get(end_field, "")
        if not start_val or not end_val:
            return None

        try:
            start_date_str = str(start_val)[:10]
            end_date_str = str(end_val)[:10]
            start_dt = datetime.strptime(start_date_str, "%Y-%m-%d")
            end_dt = datetime.strptime(end_date_str, "%Y-%m-%d")

            # 计算新的起始日期：含首尾跨度不超过 max_days
            new_start_dt = end_dt - timedelta(days=max_days - 1)
            time_part = str(start_val)[11:] if len(str(start_val)) > 10 else "00:00:00"
            new_start_str = new_start_dt.strftime("%Y-%m-%d") + " " + time_part

            if new_start_str <= str(start_val):
                return None  # 调整后无变化，不再重试

            # 更新 data 并重试
            data = dict(data)  # 浅拷贝避免影响原始数据
            data[start_field] = new_start_str
            print(f"[RETRY] ⏰ 自然日跨度超限，自动调整 {start_field} 为 {new_start_str} 后重试...")

            # 调用 API（不使用缓存）
            result = self.client.post_data(data=data, api_path=api_path, return_type=return_type)

            # 标准化日期列
            if isinstance(result, pd.DataFrame):
                result = self._normalize_date_columns(result)

            print(f"[OK] 重试成功，返回 {len(result) if isinstance(result, pd.DataFrame) else 'dict'} 条数据")
            return result

        except Exception as e2:
            print(f"[ERROR] 重试仍然失败：{e2}")
            return None

    def _normalize_date_columns(self, df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
        """
        标准化 DataFrame 中的日期列。

        处理整型/浮点型毫秒时间戳（>1e12）和秒时间戳（>1e9）→ datetime，
        自动将 UTC 时间戳调整为 UTC+8（北京时间），
        并将 issue_date 设置为标准 date 列以供后续分析参考。
        """
        if df is None or df.empty:
            return df

        _UTC8_OFFSET = timedelta(hours=8)

        for col in df.columns:
            col_lower = col.lower()
            # 保留 issue_date/issue_time 原始格式，不进行任何日期转换
            if col_lower in ('issue_date', 'issue_time'):
                continue
            if 'date' in col_lower or 'time' in col_lower:
                try:
                    if pd.api.types.is_integer_dtype(df[col]) or pd.api.types.is_float_dtype(df[col]):
                        sample = df[col].dropna()
                        if not sample.empty:
                            val = sample.iloc[0]
                            if val > 1e12:  # 毫秒时间戳（UTC → UTC+8）
                                df[col] = pd.to_datetime(df[col], unit='ms', errors='coerce') + _UTC8_OFFSET
                            elif val > 1e9:  # 秒时间戳（UTC → UTC+8）
                                df[col] = pd.to_datetime(df[col], unit='s', errors='coerce') + _UTC8_OFFSET
                    else:
                        # 检测纯时间格式（HH:MM:SS），避免 pd.to_datetime 自动补全今天的日期
                        non_null = df[col].dropna()
                        if not non_null.empty:
                            # 采样前多个非空值判断，避免首个值偶然不匹配
                            sample_vals = non_null.head(10)
                            if all(bool(re.match(r'^\d{2}:\d{2}(:\d{2})?$', str(v).strip())) for v in sample_vals):
                                continue  # 跳过纯时间列，保持原值
                        df[col] = pd.to_datetime(df[col], errors='coerce')
                except Exception:
                    pass

        # 如果存在 issue_date 列且没有其他 date 列，创建标准 date 列
        if 'issue_date' in df.columns and 'date' not in df.columns:
            try:
                if pd.api.types.is_integer_dtype(df['issue_date']):
                    df['date'] = pd.to_datetime(df['issue_date'], unit='ms', errors='coerce') + _UTC8_OFFSET
                else:
                    df['date'] = pd.to_datetime(df['issue_date'], errors='coerce')
            except Exception:
                pass

        return df

    def _call_api(self, data: Dict, api_path: str, use_cache: bool = True,
                  return_type: str = 'df') -> Optional[pd.DataFrame]:
        """
        通用 API 调用方法
        
        Args:
            data: 请求参数字典
            api_path: API 路径
            use_cache: 是否使用缓存
            return_type: 返回类型 ('df' 或 'dict')
        
        Returns:
            数据 DataFrame 或原始字典
        """
        if self.client is None:
            print("[ERROR] DM API 客户端未初始化，请检查密钥配置")
            return None
        
        # 调用 API
        try:
            print(f"[INFO] 正在调用 DM API：{api_path}...")
            result = self.client.post_data(data=data, api_path=api_path, return_type=return_type)
            
            # 标准化日期列
            if isinstance(result, pd.DataFrame):
                result = self._normalize_date_columns(result)
            
            print(f"[OK] DM API 返回 {len(result) if isinstance(result, pd.DataFrame) else 'dict'} 条数据")
            return result
            
        except Exception as e:
            error_msg = str(e)
            print(f"[ERROR] DM API 调用失败：{error_msg}")
            
            # 自动重试：检测"查询区间自然日跨度不能超过"的错误，调整日期后重试一次
            # 错误格式: "klineType=4 时查询区间自然日跨度不能超过 30 天（含首尾），当前为 32 天"
            retry_match = re.search(r'不能超过\s*(\d+)\s*天.*?当前为\s*(\d+)\s*天', error_msg)
            if retry_match and ("start_datetime" in data or "start_date" in data):
                max_days = int(retry_match.group(1))
                return self._retry_with_clamped_date(data, api_path, use_cache, return_type, max_days)
            
            return None
    
    # ==================== 债券数据接口 ====================
    
    def get_bond_kline(self, security_id_list: List[str], kline_type: int,
                      start_datetime: Optional[str] = None,
                      end_datetime: Optional[str] = None,
                      data_source_list: List[int] = [1],
                      field_names: Optional[List[str]] = None,
                      use_cache: bool = True) -> Optional[pd.DataFrame]:
        """
        获取债券高频序列（K线）数据
        
        Args:
            security_id_list: 债券代码列表（最多5个，如 ["2500005.IB"]）
            kline_type: K线类型（1-8: 1分钟/5分钟/15分钟/30分钟/60分钟/日线/周线/月线）
            start_datetime: 开始时间（YYYY-MM-DD HH:MM:SS），可选
            end_datetime: 结束时间（YYYY-MM-DD HH:MM:SS），可选
            data_source_list: 数据源列表（1=经纪商）
            field_names: 字段列表
            use_cache: 是否使用缓存
        
        Returns:
            数据 DataFrame
        """
        # 时间跨度限制检查
        max_span = {1: 1, 2: 7, 3: 14, 4: 30, 5: 60, 6: 365, 7: 730, 8: 1095}
        if kline_type not in max_span:
            print(f"[ERROR] kline_type 必须为 1-8，当前值：{kline_type}")
            return None
        
        # 自动截断超过时间跨度限制的日期范围
        kline_labels = {1: "1分钟", 2: "5分钟", 3: "15分钟", 4: "30分钟", 5: "60分钟", 6: "日线", 7: "周线", 8: "月线"}
        label = f"债券{kline_labels.get(kline_type, f'kline_type={kline_type}')}"
        start_datetime, end_datetime = self._clamp_date_range(
            start_datetime, end_datetime, max_span[kline_type], label
        )
        
        data = {
            'security_id_list': security_id_list[:5],
            'data_source_list': data_source_list,
            'kline_type': kline_type,
        }
        if start_datetime:
            data['start_datetime'] = start_datetime
        if end_datetime:
            data['end_datetime'] = end_datetime
        if field_names:
            data['field_names'] = field_names
        
        return self._call_api(
            data=data,
            api_path="/dm-quant-func-service/api/v1/bond/market-data/bars",
            use_cache=use_cache
        )
    
    def get_bond_date_series(self, security_id_list: List[str],
                            start_date: str, end_date: str,
                            data_source_list: List[int] = [1],
                            field_names: Optional[List[str]] = None,
                            use_cache: bool = True) -> Optional[pd.DataFrame]:
        """
        获取债券日期序列数据
        
        Args:
            security_id_list: 债券代码列表（最多5个，如 ["2500005.IB"]）
            start_date: 开始日期（YYYY-MM-DD）
            end_date: 结束日期（YYYY-MM-DD）
            data_source_list: 数据源列表（1=经纪商, 2=外汇交易中心, 3=上交所, 4=上固收, 7=深交所）
            field_names: 字段列表
            use_cache: 是否使用缓存
        
        Returns:
            数据 DataFrame
        """
        # 时间跨度限制：不超过3个月
        data = {
            'security_id_list': security_id_list[:5],
            'data_source_list': data_source_list,
            'start_date': start_date,
            'end_date': end_date,
        }
        if field_names:
            data['field_names'] = field_names
        
        return self._call_api(
            data=data,
            api_path="/dm-quant-func-service/api/v1/bond/market-data/date",
            use_cache=use_cache
        )
    
    def get_bond_realtime_quote(self, security_id_list: List[str],
                               field_names: Optional[List[str]] = None,
                               use_cache: bool = True) -> Optional[pd.DataFrame]:
        """
        获取债券实时最新行情（仅当天）
        
        Args:
            security_id_list: 债券代码列表（最多200个）
            field_names: 字段列表
            use_cache: 是否使用缓存
        
        Returns:
            数据 DataFrame
        """
        data = {
            'security_id_list': security_id_list[:200],
        }
        if field_names:
            data['field_names'] = field_names
        
        return self._call_api(
            data=data,
            api_path="/dm-quant-func-service/api/v1/bond/market-data/realtime-quote",
            use_cache=use_cache
        )
    
    def get_bond_basic_info(self, security_id_list: List[str],
                           field_names: Optional[List[str]] = None,
                           use_cache: bool = True) -> Optional[pd.DataFrame]:
        """
        获取债券基础资料
        
        Args:
            security_id_list: 债券代码列表（最多200个）
            field_names: 字段列表
            use_cache: 是否使用缓存
        
        Returns:
            数据 DataFrame
        """
        data = {
            'security_id_list': security_id_list[:200],
        }
        if field_names:
            data['field_names'] = field_names
        
        return self._call_api(
            data=data,
            api_path="/dm-quant-func-service/api/v1/bond/basic-info/info",
            use_cache=use_cache
        )
    
    def get_bond_yield_curve(self, data_source: int, curve_name: str,
                            curve_term_list: List[str],
                            start_date: Optional[str] = None,
                            end_date: Optional[str] = None,
                            curve_type: int = 1,
                            field_names: Optional[List[str]] = None,
                            use_cache: bool = True) -> Optional[pd.DataFrame]:
        """
        获取债券收益率曲线数据
        
        Args:
            data_source: 数据源（18=中债, 19=中证）
            curve_name: 曲线名称（必须从手册原样复制）
            curve_term_list: 曲线期限列表（如 ["1", "2", "5"]）
            start_date: 开始日期（YYYY-MM-DD）
            end_date: 结束日期（YYYY-MM-DD）
            curve_type: 曲线类型（1=到期[默认], 2=即期, 3=远期的到期, 4=远期的即期）
            field_names: 字段列表
            use_cache: 是否使用缓存
        
        Returns:
            数据 DataFrame
        """
        data = {
            'data_source': data_source,
            'curve_name': curve_name,
            'curve_term_list': curve_term_list[:5],
            'curve_type': curve_type,
        }
        if start_date:
            data['start_date'] = start_date
        if end_date:
            data['end_date'] = end_date
        if field_names:
            data['field_names'] = field_names
        
        return self._call_api(
            data=data,
            api_path="/dm-quant-func-service/api/v1/bond/yield-curve/data",
            use_cache=use_cache
        )
    
    def get_bond_insti_sentiment(self, data_source: int,
                                freq_list: Optional[List[int]] = None,
                                start_datetime: Optional[str] = None,
                                end_datetime: Optional[str] = None,
                                field_names: Optional[List[str]] = None,
                                use_cache: bool = True) -> Optional[pd.DataFrame]:
        """
        获取债券机构行为数据
            
        Args:
            data_source: 数据源（10=国际货币, 14=国利货币）
            freq_list: 频率列表（仅 data_source=14 时必须，1=5min, 2=60min, 3=日终18:00, 4=日中12:00）
            start_datetime: 开始时间（YYYY-MM-DD HH:MM:SS），可选
            end_datetime: 结束时间（YYYY-MM-DD HH:MM:SS），可选
            field_names: 字段列表
            use_cache: 是否使用缓存
            
        Returns:
            数据 DataFrame
        """
        data = {
            'data_source': data_source,
        }
        if freq_list:
            data['freq_list'] = freq_list[:10]
        if start_datetime:
            data['start_datetime'] = start_datetime
        if end_datetime:
            data['end_datetime'] = end_datetime
        if field_names:
            data['field_names'] = field_names
    
        return self._call_api(
            data=data,
            api_path="/dm-quant-func-service/api/v1/bond/analysis/insti-sentiment",
            use_cache=use_cache
        )
    
    # ==================== EDB 数据接口 ====================
    
    def get_edb_indicator_codes(self, edb_level_id_list: List[str],
                               field_names: Optional[List[str]] = None,
                               use_cache: bool = True) -> Optional[Dict]:
        """
        获取 EDB 指标 ID 列表
        
        Args:
            edb_level_id_list: EDB 层级 ID 列表（如 ["CN002003003"]）
            field_names: 字段列表
            use_cache: 是否使用缓存
        
        Returns:
            原始字典（包含 list 字段）
        """
        data = {
            'edb_level_id_list': edb_level_id_list,
        }
        if field_names:
            data['field_names'] = field_names
        
        return self._call_api(
            data=data,
            api_path="/dm-quant-func-service/api/v1/edb/data-info/code",
            use_cache=use_cache,
            return_type='dict'
        )
    
    def get_edb_data(self, indicator_id_list: List[str],
                    start_date: Optional[str] = None,
                    end_date: Optional[str] = None,
                    field_names: Optional[List[str]] = None,
                    use_cache: bool = True) -> Optional[pd.DataFrame]:
        """
        获取 EDB 指标数值数据
        
        Args:
            indicator_id_list: 指标 ID 列表（如 ["M00100066100000"]）
            start_date: 开始日期（YYYY-MM-DD）
            end_date: 结束日期（YYYY-MM-DD）
            field_names: 字段列表
            use_cache: 是否使用缓存
        
        Returns:
            数据 DataFrame
        """
        data = {
            'indicator_id_list': indicator_id_list,
        }
        if start_date:
            data['start_date'] = start_date
        if end_date:
            data['end_date'] = end_date
        if field_names:
            data['field_names'] = field_names
        
        return self._call_api(
            data=data,
            api_path="/dm-quant-func-service/api/v1/edb/data-info/data",
            use_cache=use_cache
        )
    
    def get_edb_data_with_pagination(self, indicator_id_list: List[str],
                                    start_date: Optional[str] = None,
                                    end_date: Optional[str] = None,
                                    field_names: Optional[List[str]] = None,
                                    use_cache: bool = True) -> Optional[pd.DataFrame]:
        """
        获取 EDB 数据（自动处理时间跨度限制和分页）
        
        Args:
            indicator_id_list: 指标 ID 列表
            start_date: 开始日期
            end_date: 结束日期
            field_names: 字段列表
            use_cache: 是否使用缓存
        
        Returns:
            数据 DataFrame
        """
        # 默认日期范围
        if not end_date:
            end_date = date.today().strftime('%Y-%m-%d')
        if not start_date:
            # 默认查询过去一年
            start_date = (date.today() - timedelta(days=365)).strftime('%Y-%m-%d')
        
        # 尝试分批获取（按1年为间隔）
        all_data = []
        current_start = datetime.strptime(start_date, '%Y-%m-%d')
        end = datetime.strptime(end_date, '%Y-%m-%d')
        
        while current_start < end:
            # 每次最多取1年
            current_end = min(current_start + timedelta(days=365), end)
            
            result = self.get_edb_data(
                indicator_id_list=indicator_id_list,
                start_date=current_start.strftime('%Y-%m-%d'),
                end_date=current_end.strftime('%Y-%m-%d'),
                field_names=field_names,
                use_cache=use_cache
            )
            
            if result is not None and not result.empty:
                all_data.append(result)
            
            current_start = current_end + timedelta(days=1)
            
            # 避免过于频繁的请求
            time.sleep(0.5)
        
        if all_data:
            return pd.concat(all_data, ignore_index=True)
        else:
            return pd.DataFrame()
    
    # ==================== 货币市场接口 ====================
    
    def get_money_market_date(self, instrument_type_list: List[str],
                             start_date: Optional[str] = None,
                             end_date: Optional[str] = None,
                             field_names: Optional[List[str]] = None,
                             use_cache: bool = True) -> Optional[pd.DataFrame]:
        """
        获取货币市场日期序列数据
        
        Args:
            instrument_type_list: 工具类型列表（DR/R/OR/IBO/L/Shibor/FDR/FR/GC/R-）
            start_date: 开始日期
            end_date: 结束日期
            field_names: 字段列表
            use_cache: 是否使用缓存
        
        Returns:
            数据 DataFrame
        """
        data = {
            'instrument_type_list': instrument_type_list,
        }
        if start_date:
            data['start_date'] = start_date
        if end_date:
            data['end_date'] = end_date
        if field_names:
            data['field_names'] = field_names
        
        return self._call_api(
            data=data,
            api_path="/dm-quant-func-service/api/v1/money-market/data/date",
            use_cache=use_cache
        )
    
    def get_money_market_sentiment(self, start_date: Optional[str] = None,
                                  end_date: Optional[str] = None,
                                  field_names: Optional[List[str]] = None,
                                  use_cache: bool = True) -> Optional[pd.DataFrame]:
        """
        获取货币市场资金情绪指数
        
        Args:
            start_date: 开始日期
            end_date: 结束日期
            field_names: 字段列表
            use_cache: 是否使用缓存
        
        Returns:
            数据 DataFrame
        """
        data = {}
        if start_date:
            data['start_date'] = start_date
        if end_date:
            data['end_date'] = end_date
        if field_names:
            data['field_names'] = field_names
        
        return self._call_api(
            data=data,
            api_path="/dm-quant-func-service/api/v1/money-market/analysis/sentimentindex",
            use_cache=use_cache
        )
    
    # ==================== 期货数据接口 ====================
    
    def get_futures_kline(self, security_id_list: List[str], kline_type: int,
                         start_datetime: Optional[str] = None,
                         end_datetime: Optional[str] = None,
                         field_names: Optional[List[str]] = None,
                         use_cache: bool = True) -> Optional[pd.DataFrame]:
        """
        获取期货高频序列（K线）数据
        
        Args:
            security_id_list: 期货代码列表（最多5个，如 ["TF2606"]，不带交易所后缀）
            kline_type: K线类型（1-8）
            start_datetime: 开始时间
            end_datetime: 结束时间
            field_names: 字段列表
            use_cache: 是否使用缓存
        
        Returns:
            数据 DataFrame
        """
        # 时间跨度限制检查
        max_span = {1: 1, 2: 7, 3: 14, 4: 30, 5: 60, 6: 365, 7: 730, 8: 1095}
        if kline_type not in max_span:
            print(f"[ERROR] kline_type 必须为 1-8，当前值：{kline_type}")
            return None
        
        # 自动截断超过时间跨度限制的日期范围
        kline_labels = {1: "1分钟", 2: "5分钟", 3: "15分钟", 4: "30分钟", 5: "60分钟", 6: "日线", 7: "周线", 8: "月线"}
        label = f"期货{kline_labels.get(kline_type, f'kline_type={kline_type}')}"
        start_datetime, end_datetime = self._clamp_date_range(
            start_datetime, end_datetime, max_span[kline_type], label
        )
        
        data = {
            'security_id_list': security_id_list[:5],
            'kline_type': kline_type,
        }
        if start_datetime:
            data['start_datetime'] = start_datetime
        if end_datetime:
            data['end_datetime'] = end_datetime
        if field_names:
            data['field_names'] = field_names
        
        return self._call_api(
            data=data,
            api_path="/dm-quant-func-service/api/v1/futures/market-data/bars",
            use_cache=use_cache
        )
    
    def get_futures_basis(self, security_id_list: List[str],
                         start_date: Optional[str] = None,
                         end_date: Optional[str] = None,
                         field_names: Optional[List[str]] = None,
                         use_cache: bool = True) -> Optional[pd.DataFrame]:
        """
        获取期货日期序列衍生（基差/IRR）
        
        Args:
            security_id_list: 期货代码列表（最多20个）
            start_date: 开始日期
            end_date: 结束日期
            field_names: 字段列表
            use_cache: 是否使用缓存
        
        Returns:
            数据 DataFrame
        """
        data = {
            'security_id_list': security_id_list[:20],
        }
        if start_date:
            data['start_date'] = start_date
        if end_date:
            data['end_date'] = end_date
        if field_names:
            data['field_names'] = field_names
        
        return self._call_api(
            data=data,
            api_path="/dm-quant-func-service/api/v1/futures/analysis/basis",
            use_cache=use_cache
        )
    
    def get_futures_vol_oi_rank(self, security_id_list: List[str],
                               start_date: Optional[str] = None,
                               end_date: Optional[str] = None,
                               field_names: Optional[List[str]] = None,
                               use_cache: bool = True) -> Optional[pd.DataFrame]:
        """
        获取期货成交持仓排名数据
    
        Args:
            security_id_list: 期货代码列表
            start_date: 开始日期（YYYY-MM-DD），可选
            end_date: 结束日期（YYYY-MM-DD），可选
            field_names: 字段列表
            use_cache: 是否使用缓存
    
        Returns:
            数据 DataFrame
        """
        data = {
            'security_id_list': security_id_list[:20],
        }
        if start_date:
            data['start_date'] = start_date
        if end_date:
            data['end_date'] = end_date
        if field_names:
            data['field_names'] = field_names
    
        return self._call_api(
            data=data,
            api_path="/dm-quant-func-service/api/v1/futures/analysis/vol-oi-rank",
            use_cache=use_cache
        )
    
    def get_bond_data(self, bond_type: str = '10Y', data_type: str = 'yield',
                     start_date: str = None, end_date: str = None,
                     use_cache: bool = True) -> Optional[pd.DataFrame]:
        """
        便捷方法：获取债券数据（通过配置的债券代码）
        
        Args:
            bond_type: 债券类型 ('10Y', '30Y' 等)
            data_type: 数据类型 ('yield', 'price' 等)
            start_date: 开始日期
            end_date: 结束日期
            use_cache: 是否使用缓存
        
        Returns:
            数据 DataFrame
        """
        if not start_date:
            start_date = (date.today() - timedelta(days=365)).strftime('%Y-%m-%d')
        if not end_date:
            end_date = date.today().strftime('%Y-%m-%d')
        
        if bond_type not in self.bond_codes:
            print(f"[ERROR] 未知的债券类型：{bond_type}")
            print(f"可用债券类型：{list(self.bond_codes.keys())}")
            return None
        
        if data_type not in self.bond_codes[bond_type]:
            print(f"[ERROR] 未知的数据类型：{data_type}")
            print(f"债券类型 '{bond_type}' 可用的数据类型：{list(self.bond_codes[bond_type].keys())}")
            return None
        
        security_id = self.bond_codes[bond_type][data_type]
        return self.get_bond_date_series(
            security_id_list=[security_id],
            start_date=start_date,
            end_date=end_date,
            use_cache=use_cache
        )
    
    # ==================== 辅助方法 ====================
    def list_available_indicators(self, category: Optional[str] = None) -> pd.DataFrame:
        """
        列出可用的 EDB 指标（从本地字典文件）
        
        Args:
            category: 指标类别
        
        Returns:
            指标列表 DataFrame
        """
        # 读取指标字典（从 DM API 目录）
        dict_file = Path(__file__).parent.parent.parent.parent / 'DM API' / '【字典】EDB指标层级.xlsx'
        
        if dict_file.exists():
            try:
                df = pd.read_excel(dict_file)
                if category:
                    # 尝试匹配类别列
                    for col in df.columns:
                        if '类别' in col or 'category' in col.lower():
                            df = df[df[col] == category]
                            break
                return df
            except Exception as e:
                print(f"[ERROR] 读取指标字典失败：{e}")
        
        return pd.DataFrame()
    
# 便捷函数
def get_bond_data(security_id_list: List[str], 
                 start_date: str, 
                 end_date: str,
                 data_source_list: List[int] = [1]) -> pd.DataFrame:
    """
    便捷函数：获取债券日期序列数据
    
    Args:
        security_id_list: 债券代码列表（如 ["2500005.IB"]）
        start_date: 开始日期（YYYY-MM-DD）
        end_date: 结束日期（YYYY-MM-DD）
        data_source_list: 数据源列表
    
    Returns:
        数据 DataFrame
    """
    connector = DM_API_Connector()
    return connector.get_bond_date_series(
        security_id_list=security_id_list,
        start_date=start_date,
        end_date=end_date,
        data_source_list=data_source_list
    )


def get_edb_data(indicator_id_list: List[str],
                start_date: Optional[str] = None,
                end_date: Optional[str] = None) -> pd.DataFrame:
    """
    便捷函数：获取 EDB 数据
    
    Args:
        indicator_id_list: 指标 ID 列表
        start_date: 开始日期
        end_date: 结束日期
    
    Returns:
        数据 DataFrame
    """
    connector = DM_API_Connector()
    return connector.get_edb_data_with_pagination(
        indicator_id_list=indicator_id_list,
        start_date=start_date,
        end_date=end_date
    )


class DMApiTool(BaseTool):
    """DM API 数据获取工具（供 LLM 调用）"""

    meta = ToolMeta(
        name="dm_api",
        version="2.2.0",
        category="data",
        description="从 DM Quant API 获取债券、EDB、货币市场、期货等金融数据。"
                    "data_type 支持: bond_date, bond_kline, bond_realtime, bond_insti_sentiment, bond_basic_info,"
                    "bond_yield_curve, money_market_date, money_market_sentiment, futures_kline, futures_basis,"
                    "futures_vol_oi_rank, edb, edb_code。"
                    "重要: 债券代码必须带交易所后缀! 如: '250220.IB'(银行间)、'250220.SH'(上交所)、'250220.SZ'(深交所)。"
                    "数据获取后存入 SessionStore，返回 data_tag。使用 session_store(action='inspect', tag='...') 查看完整数据。",
        author="core",
    )

    def __init__(self, connector: Optional[DM_API_Connector] = None):
        super().__init__()
        self.connector = connector or DM_API_Connector()

    @property
    def parameters(self):
        return [
            ToolParameter(
                name="data_type",
                description="数据类型：bond_date（债券日期序列）、bond_kline（债券K线）、bond_realtime（债券实时行情）、bond_insti_sentiment（债券机构行为）、bond_basic_info（债券基础资料）、bond_yield_curve（债券收益率曲线）、money_market_date（货币市场日期序列）、money_market_sentiment（货币市场资金情绪）、futures_kline（期货K线）、futures_basis（期货基差/IRR）、futures_vol_oi_rank（期货成交持仓排名）、edb（宏观指标数值）、edb_code（EDB指标ID获取）",
                type="string",
                required=True,
            ),
            ToolParameter(
                name="security_id_list",
                description="债券/期货代码列表。债券必须带交易所后缀! 例: ['250220.IB'](银行间)、['250220.SH'](上交所)。如用户只提供数字,自动添加 .IB。期货代码不带后缀，如 ['TF2606']", 
                type="array",
                required=False,
            ),
            ToolParameter(
                name="kline_type",
                description="【重要】K线类型（当 data_type=bond_kline/futures_kline 时使用）。⚠️ 注意：3=15分钟,4=30分钟，切勿混淆！请牢记以下严格映射：1=1分钟,2=5分钟,3=15分钟,4=30分钟,5=60分钟,6=日线,7=周线,8=月线。特别提醒：kline_type=3 是15分钟，不是30分钟；30分钟必须传 kline_type=4。"
                            "注：此为 DM_API 原生代码，仅本工具使用；工作层工作流工具（run_factor_analysis 等）使用通用频率词汇 frequency（5min/30min/60min/daily），由工作流内部自动转换。"
                            "【时间范围】必须提供 start_datetime/end_datetime（或 start_date/end_date）；未提供时将返回错误，需先询问用户时间范围。"
                            "若用户指定了交易日/天数（如'30个交易日'、'20天'），你必须根据当前日期计算出具体的 start_datetime 和 end_datetime 并传入。",
                type="integer",
                required=False,
            ),
            ToolParameter(
                name="indicator_id_list",
                description="EDB 指标 ID 列表（如 [\"M00100066100000\"]），仅 data_type=edb 时需要",
                type="array",
                required=False,
            ),
            ToolParameter(
                name="edb_level_id_list",
                description="EDB 层级 ID 列表（如 [\"CN002003003\"]），仅 data_type=edb_code 时需要",
                type="array",
                required=False,
            ),
            ToolParameter(
                name="data_source",
                description="数据源（整数单值）。用于 bond_insti_sentiment（10=国际货币,14=国利货币）和 bond_yield_curve（18=中债,19=中证）",
                type="integer",
                required=False,
            ),
            ToolParameter(
                name="freq_list",
                description="频率列表，仅 bond_insti_sentiment 且 data_source=14 时使用。1=5min,2=60min,3=日终18:00,4=日中12:00",
                type="array",
                required=False,
            ),
            ToolParameter(
                name="curve_name",
                description="收益率曲线名称（当 data_type=bond_yield_curve 时必须，须从手册原样复制，如 '中债国债收益率曲线'）",
                type="string",
                required=False,
            ),
            ToolParameter(
                name="curve_term_list",
                description="收益率曲线期限列表（当 data_type=bond_yield_curve 时使用，如 [\"1\",\"2\",\"5\"]，传字符串列表）",
                type="array",
                required=False,
            ),
            ToolParameter(
                name="curve_type",
                description="收益率曲线类型（当 data_type=bond_yield_curve 时使用，1=到期[默认],2=即期,3=远期到期,4=远期即期）",
                type="integer",
                required=False,
            ),
            ToolParameter(
                name="instrument_type_list",
                description="货币市场工具类型列表（当 data_type=money_market_date 时使用，如 [\"DR\",\"R\",\"Shibor\"]）",
                type="array",
                required=False,
            ),
            ToolParameter(
                name="start_date",
                description="开始日期（YYYY-MM-DD），适用于 bond_date/edb/money_market_date/money_market_sentiment/futures_basis/futures_vol_oi_rank/bond_yield_curve。对 bond_kline/futures_kline/bond_insti_sentiment 请使用 start_datetime",
                type="string",
                required=False,
            ),
            ToolParameter(
                name="end_date",
                description="结束日期（YYYY-MM-DD），适用于 bond_date/edb/money_market_date/money_market_sentiment/futures_basis/futures_vol_oi_rank/bond_yield_curve。对 bond_kline/futures_kline/bond_insti_sentiment 请使用 end_datetime",
                type="string",
                required=False,
            ),
            ToolParameter(
                name="start_datetime",
                description="开始时间（YYYY-MM-DD HH:MM:SS），适用于 bond_kline/futures_kline/bond_insti_sentiment",
                type="string",
                required=False,
            ),
            ToolParameter(
                name="end_datetime",
                description="结束时间（YYYY-MM-DD HH:MM:SS），适用于 bond_kline/futures_kline/bond_insti_sentiment",
                type="string",
                required=False,
            ),
            ToolParameter(
                name="data_source_list",
                description="数据源列表（如 [1]），适用于 bond_kline。1=经纪商",
                type="array",
                required=False,
            ),
            ToolParameter(
                name="field_names",
                description="字段筛选列表，适用于所有数据类型。如不传则返回全部字段",
                type="array",
                required=False,
            ),
            ToolParameter(
                name="use_cache",
                description="是否使用缓存。默认 true 表示使用缓存数据（加速响应），设为 false 则强制从 API 获取最新数据。当需要确保数据时效性时，请传 false。",
                type="boolean",
                required=False,
            ),
        ]

    def _normalize_bond_code(self, code: str) -> str:
        """
        自动修正债券代码格式,确保带交易所后缀
            
        Args:
            code: 债券代码
            
        Returns:
            修正后的债券代码
        """
        if not code:
            return code
            
        code = code.strip()
            
        # 如果已经包含交易所后缀,直接返回
        if '.' in code:
            return code
            
        # 自动添加默认后缀 .IB (银行间市场)
        # 这是最常见的债券交易市场
        return f"{code}.IB"
        
    def _normalize_bond_codes(self, code_list: List[str]) -> List[str]:
        """
        批量修正债券代码格式
            
        Args:
            code_list: 债券代码列表
            
        Returns:
            修正后的债券代码列表
        """
        return [self._normalize_bond_code(code) for code in code_list]
        
    def execute(self, **kwargs) -> ToolResult:
        data_type = kwargs.get("data_type") or ""
        security_id_list = kwargs.get("security_id_list") or []
        indicator_id_list = kwargs.get("indicator_id_list") or []
        edb_level_id_list = kwargs.get("edb_level_id_list") or []
        data_source = kwargs.get("data_source", None)
        freq_list = kwargs.get("freq_list", None)
        curve_name = kwargs.get("curve_name") or ""
        curve_term_list = kwargs.get("curve_term_list") or []
        curve_type = kwargs.get("curve_type") or 1
        instrument_type_list = kwargs.get("instrument_type_list") or []
        start_date = kwargs.get("start_date") or ""
        end_date = kwargs.get("end_date") or ""
        kline_type = kwargs.get("kline_type", None)
        start_datetime = kwargs.get("start_datetime") or ""
        end_datetime = kwargs.get("end_datetime") or ""
        data_source_list = kwargs.get("data_source_list", None)
        field_names = kwargs.get("field_names", None)
        use_cache = kwargs.get("use_cache", True)

        try:
            df = None

            # 自动修正债券代码格式（期货代码不加 .IB 后缀，跳过）
            _futures_types = {"futures_kline", "futures_basis", "futures_vol_oi_rank"}
            if security_id_list and data_type not in _futures_types:
                security_id_list = self._normalize_bond_codes(security_id_list)

            if data_type == "bond_date" and security_id_list:
                df = self.connector.get_bond_date_series(
                    security_id_list=security_id_list,
                    start_date=start_date,
                    end_date=end_date,
                    use_cache=use_cache,
                )
            elif data_type == "bond_kline" and security_id_list:
                if kline_type is None:
                    return ToolResult(
                        success=False,
                        message="",
                        error="【注意】获取债券K线需要提供 kline_type 参数。⚠️ 3=15分钟，4=30分钟，切勿混淆！完整映射：1=1分钟,2=5分钟,3=15分钟,4=30分钟,5=60分钟,6=日线,7=周线,8=月线",
                    )

                ktype = int(kline_type)

                # 数据范围策略（2026-07-28 重构）：
                # 工作流路径（fetch_kline 节点）已保证传入 start_datetime/end_datetime；
                # 直接调用 dm_api 时必须由用户提供时间范围，不再自动推算默认值。
                user_provided_dates = bool(start_datetime or end_datetime or start_date or end_date)
                if not user_provided_dates:
                    return ToolResult(
                        success=False,
                        message="",
                        error="获取债券K线数据需要提供时间范围。请先询问用户起始/结束时间，"
                              "再通过 start_datetime/end_datetime（或 start_date/end_date）传入。"
                              "工作流工具（run_factor_analysis / run_technical_analysis 等）已自动按默认范围传入，"
                              "如需分析请优先调用工作流工具，无需手动调用本工具。",
                    )

                dt_start = start_datetime or start_date or None
                dt_end = end_datetime or end_date or None

                ds_list = data_source_list if data_source_list is not None else [1]
                df = self.connector.get_bond_kline(
                    security_id_list=security_id_list,
                    kline_type=ktype,
                    start_datetime=dt_start,
                    end_datetime=dt_end,
                    data_source_list=ds_list,
                    use_cache=use_cache,
                )
            elif data_type == "bond_realtime" and security_id_list:
                df = self.connector.get_bond_realtime_quote(
                    security_id_list=security_id_list,
                    field_names=field_names,
                    use_cache=use_cache,
                )
            elif data_type == "bond_insti_sentiment" and data_source is not None:
                df = self.connector.get_bond_insti_sentiment(
                    data_source=int(data_source),
                    freq_list=freq_list,
                    start_datetime=start_datetime or None,
                    end_datetime=end_datetime or None,
                    field_names=field_names,
                    use_cache=use_cache,
                )
            elif data_type == "bond_basic_info" and security_id_list:
                df = self.connector.get_bond_basic_info(
                    security_id_list=security_id_list,
                    field_names=field_names,
                    use_cache=use_cache,
                )
            elif data_type == "bond_yield_curve" and data_source is not None and curve_name:
                df = self.connector.get_bond_yield_curve(
                    data_source=int(data_source),
                    curve_name=curve_name,
                    curve_term_list=curve_term_list,
                    start_date=start_date or None,
                    end_date=end_date or None,
                    curve_type=int(curve_type),
                    field_names=field_names,
                    use_cache=use_cache,
                )
            elif data_type == "money_market_date" and instrument_type_list:
                df = self.connector.get_money_market_date(
                    instrument_type_list=instrument_type_list,
                    start_date=start_date or None,
                    end_date=end_date or None,
                    field_names=field_names,
                    use_cache=use_cache,
                )
            elif data_type == "money_market_sentiment":
                df = self.connector.get_money_market_sentiment(
                    start_date=start_date or None,
                    end_date=end_date or None,
                    field_names=field_names,
                    use_cache=use_cache,
                )
            elif data_type == "futures_kline" and security_id_list:
                if kline_type is None:
                    return ToolResult(
                        success=False,
                        message="",
                        error="获取期货K线需要提供 kline_type 参数。⚠️ 3=15分钟，4=30分钟，切勿混淆！完整映射：1=1分钟,2=5分钟,3=15分钟,4=30分钟,5=60分钟,6=日线,7=周线,8=月线",
                    )

                ktype = int(kline_type)

                # 数据范围策略（2026-07-28 重构）：
                # 工作流路径（fetch_futures_kline 节点）已保证传入 start_datetime/end_datetime；
                # 直接调用 dm_api 时必须由用户提供时间范围，不再自动推算默认值。
                user_provided_dates = bool(start_datetime or end_datetime or start_date or end_date)
                if not user_provided_dates:
                    return ToolResult(
                        success=False,
                        message="",
                        error="获取期货K线数据需要提供时间范围。请先询问用户起始/结束时间，"
                              "再通过 start_datetime/end_datetime（或 start_date/end_date）传入。"
                              "工作流工具（run_futures_technical_analysis 等）已自动按默认范围传入，"
                              "如需分析请优先调用工作流工具，无需手动调用本工具。",
                    )

                dt_start = start_datetime or start_date or None
                dt_end = end_datetime or end_date or None

                df = self.connector.get_futures_kline(
                    security_id_list=security_id_list,
                    kline_type=ktype,
                    start_datetime=dt_start,
                    end_datetime=dt_end,
                    field_names=field_names,
                    use_cache=use_cache,
                )
            elif data_type == "futures_basis" and security_id_list:
                df = self.connector.get_futures_basis(
                    security_id_list=security_id_list,
                    start_date=start_date or None,
                    end_date=end_date or None,
                    field_names=field_names,
                    use_cache=use_cache,
                )
            elif data_type == "futures_vol_oi_rank" and security_id_list:
                df = self.connector.get_futures_vol_oi_rank(
                    security_id_list=security_id_list,
                    start_date=start_date or None,
                    end_date=end_date or None,
                    field_names=field_names,
                    use_cache=use_cache,
                )
            elif data_type == "edb" and indicator_id_list:
                df = self.connector.get_edb_data_with_pagination(
                    indicator_id_list=indicator_id_list,
                    start_date=start_date,
                    end_date=end_date
                )
            elif data_type == "edb_code" and edb_level_id_list:
                result = self.connector.get_edb_indicator_codes(
                    edb_level_id_list=edb_level_id_list,
                    field_names=field_names,
                )
                if result and isinstance(result, dict) and 'list' in result:
                    return ToolResult(
                        success=True,
                        message=f"成功获取 EDB 指标代码列表",
                        data=result,
                    )
                df = pd.DataFrame()
            else:
                return ToolResult(
                    success=False,
                    message="",
                    error=f"不支持的数据类型或缺少必要参数: data_type={data_type}",
                )
    
            if df is None or df.empty:
                # 提供更详细的错误提示
                error_msg = f"未获取到数据"
                if data_type:
                    error_msg += f"\n数据类型: {data_type}"
                if security_id_list:
                    error_msg += f"\n代码列表: {security_id_list}"
                if kline_type is not None:
                    error_msg += f"\nK线类型: {kline_type}"
                if data_source is not None:
                    error_msg += f"\n数据源: {data_source}"
                if curve_name:
                    error_msg += f"\n曲线名称: {curve_name}"
                if instrument_type_list:
                    error_msg += f"\n工具类型: {instrument_type_list}"
                if indicator_id_list:
                    error_msg += f"\nEDB指标ID: {indicator_id_list}"
                if start_date or start_datetime:
                    error_msg += f"\n开始时间: {start_datetime or start_date}"
                if end_date or end_datetime:
                    error_msg += f"\n结束时间: {end_datetime or end_date}"
                error_msg += f"\n\n可能原因:"
                error_msg += f"\n1. 代码/指标不存在或无交易数据"
                error_msg += f"\n2. 日期/时间范围内无数据"
                error_msg += f"\n3. 无该数据源订阅权限"
                error_msg += f"\n4. 参数不完整或不正确"
                if data_type in ("bond_kline", "futures_kline"):
                    error_msg += f"\n5. K线时间跨度超出限制（30分钟K线最多查1个月）"
                if data_type == "bond_insti_sentiment":
                    error_msg += f"\n5. 机构行为数据时间跨度不超过1周"
                if data_type == "bond_yield_curve":
                    error_msg += f"\n5. 收益率曲线数据时间跨度不超过1个月"
                if data_type == "money_market_date":
                    error_msg += f"\n5. 货币市场日期序列时间跨度不超过1周"
                if data_type == "money_market_sentiment":
                    error_msg += f"\n5. 资金情绪指数时间跨度不超过2个月"
                if data_type == "futures_basis":
                    error_msg += f"\n5. 期货基差数据时间跨度不超过3个月"
                if data_type == "futures_vol_oi_rank":
                    error_msg += f"\n5. 成交持仓排名时间跨度不超过1周"

                return ToolResult(
                    success=False,
                    message="",
                    error=error_msg,
                )
    
            # 存入 SessionStore（内存数据通道，替代 CSV 文件传递）
            tag = ""
            if self._session_store is not None and isinstance(df, pd.DataFrame) and not df.empty:
                # 生成 tag：{code}:{kline_label}:{data_type}
                codes = [sid.split(".")[0] for sid in (security_id_list or [])]
                code_part = "_".join(codes) if codes else "unknown"
                kline_label_map = {1: "1min", 2: "5min", 3: "15min", 4: "30min", 5: "60min", 6: "daily", 7: "weekly", 8: "monthly"}
                ktype = int(kline_type) if kline_type is not None else None
                kline_label = kline_label_map.get(ktype, "") if ktype else ""
                label_part = kline_label or data_type
                tag = f"{code_part}:{label_part}:{data_type}"
                self._session_store.put(tag, df, source="dm_api", data_type=data_type, rows=len(df))
                print(f"[OK] 数据已存入 SessionStore，tag='{tag}'")

            # 构建返回数据（仅元数据，不含预览；完整数据通过 session_store 查看）
            msg_suffix = f"，data_tag='{tag}'" if tag else ""
            inspect_hint = f"。调用 session_store(action='inspect', tag='{tag}') 查看完整数据" if tag else ""
            return ToolResult(
                success=True,
                message=f"成功获取 {data_type} 数据，共 {len(df)} 条记录{msg_suffix}{inspect_hint}",
                data={
                    "rows": len(df),
                    "columns": list(df.columns),
                    "data_tag": tag,
                    "date_range": f"{df.index.min() if hasattr(df.index, 'min') else 'N/A'} ~ {df.index.max() if hasattr(df.index, 'max') else 'N/A'}",
                },
            )
        except Exception as e:
            return ToolResult(
                success=False,
                message="",
                error=f"DM API 调用失败:{str(e)}",
            )
