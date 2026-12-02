"""
因子库管理
==========
管理因子的存储、加载和评估
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import json
from datetime import datetime

from bond_quant_agent.core.config import global_config
from bond_quant_agent.core.utils import calculate_returns, calculate_sharpe_ratio, add_timestamp_to_path
from bond_quant_agent.tools.base import BaseTool, ToolMeta, ToolParameter, ToolResult


def _abs_ic_safe(value) -> float:
    """|IC| 排序安全键：None/NaN 视作 0，避免 abs(NaN)=NaN 污染排序"""
    if isinstance(value, (int, float)) and not pd.isna(value):
        return abs(value)
    return 0.0


def _round_safe(value, ndigits: int = 4) -> float:
    """数值安全四舍五入：None/NaN/非数值 一律回落为 0.0，避免 round(None) 抛 TypeError"""
    if isinstance(value, (int, float)) and not pd.isna(value):
        return round(float(value), ndigits)
    return 0.0


class FactorPool:
    """因子库管理类"""
    
    def __init__(self):
        """初始化因子库"""
        self.factors: Dict[str, pd.Series] = {}
        self.factor_metadata: Dict[str, Dict[str, Any]] = {}
        self.factor_performance: Dict[str, Dict[str, Any]] = {}
    
    def add_factor(self, name: str, factor_values: pd.Series, 
                   metadata: Optional[Dict[str, Any]] = None) -> None:
        """
        添加因子到因子库
        
        Args:
            name: 因子名称
            factor_values: 因子值 Series
            metadata: 因子元数据
        """
        self.factors[name] = factor_values
        
        # 存储元数据
        if metadata is None:
            metadata = {}
        
        metadata['added_time'] = datetime.now().isoformat()
        metadata['length'] = len(factor_values)
        metadata['mean'] = float(factor_values.mean()) if not factor_values.empty else 0
        metadata['std'] = float(factor_values.std()) if not factor_values.empty else 0
        
        self.factor_metadata[name] = metadata
    
    def get_factor(self, name: str) -> Optional[pd.Series]:
        """获取因子值"""
        return self.factors.get(name)
    
    def list_factors(self) -> List[str]:
        """列出所有因子名称"""
        return list(self.factors.keys())
    
    def remove_factor(self, name: str) -> bool:
        """删除因子"""
        if name in self.factors:
            del self.factors[name]
            if name in self.factor_metadata:
                del self.factor_metadata[name]
            if name in self.factor_performance:
                del self.factor_performance[name]
            print(f"[OK] 因子 '{name}' 已删除")
            return True
        return False
    
    def evaluate_factor(self, name: str, target_returns: pd.Series) -> Dict[str, Any]:
        """
        评估因子的预测能力（委托指标模块）
        
        Args:
            name: 因子名称
            target_returns: 目标收益率序列（未来收益率）
        
        Returns:
            因子评估结果
        """
        if name not in self.factors:
            print(f"[ERROR] 因子 '{name}' 不存在")
            return {}
        
        factor_values = self.factors[name]
        
        # 对齐数据并检查样本量（保留防护：样本不足时返回空字典，避免下游按 |IC| 排序遇到 None 崩溃）
        common_index = factor_values.index.intersection(target_returns.index)
        factor_aligned = factor_values.loc[common_index]
        target_aligned = target_returns.loc[common_index]
        mask = factor_aligned.notna() & target_aligned.notna()
        factor_clean = factor_aligned[mask]
        min_valid = max(5, min(30, len(factor_aligned) // 3))
        if len(factor_clean) < min_valid:
            print(f"[WARN] 因子 '{name}' 有效数据点不足")
            return {}
        
        # 委托指标模块计算各项评估指标（IC/IC_Rank/多空收益/分布统计）
        from Factorsbase.factors.metrics import MetricRegistry
        metric_registry = MetricRegistry()
        metrics = metric_registry.get_enabled_metrics()
        
        evaluation = {'name': name}
        for metric in metrics:
            try:
                result = metric.evaluate(factor_values, target_returns)
                if result:
                    evaluation.update(result)
            except Exception as e:
                print(f"[WARN] 指标 {metric.get_name()} 评估失败: {e}")
        
        # 保留 correlation 字段（= ic 值）以保持与原实现的兼容
        evaluation['correlation'] = evaluation.get('ic')
        
        # 存储评估结果
        self.factor_performance[name] = evaluation
        
        return evaluation
    
    def evaluate_all_factors(self, target_returns: pd.Series) -> Dict[str, Dict[str, Any]]:
        """
        评估所有因子
        
        Args:
            target_returns: 目标收益率序列
        
        Returns:
            所有因子的评估结果
        """
        results = {}
        for name in self.factors.keys():
            print(f"[INFO] 评估因子 '{name}'...")
            results[name] = self.evaluate_factor(name, target_returns)
        
        return results
    
    def select_top_factors(self, metric: str = 'ic', top_n: int = 10) -> List[str]:
        """
        根据指标选择最优因子
        
        Args:
            metric: 评估指标 ('ic', 'ic_rank', 'long_short_return')
            top_n: 选择的因子数量
        
        Returns:
            最优因子名称列表
        """
        if not self.factor_performance:
            print("[WARN] 没有因子评估结果")
            return []
        
        # 按指标排序
        factor_scores = []
        for name, perf in self.factor_performance.items():
            score = perf.get(metric, 0)
            if score is not None:
                factor_scores.append((name, score))

        # 按绝对值排序（NaN 安全：abs(NaN)=NaN 会让排序结果错乱）
        factor_scores.sort(key=lambda x: _abs_ic_safe(x[1]), reverse=True)
        
        top_factors = [name for name, score in factor_scores[:top_n]]
        print(f"[OK] 根据 {metric} 选择的前 {top_n} 个因子：{top_factors}")
        
        return top_factors
    
    def create_composite_factor(self, factor_names: List[str], 
                               weights: Optional[List[float]] = None,
                               method: str = 'weighted') -> pd.Series:
        """
        创建合成因子
        
        Args:
            factor_names: 因子名称列表
            weights: 权重列表
            method: 合成方法 ('weighted', 'equal', 'ic_weighted')
        
        Returns:
            合成因子值
        """
        if not factor_names:
            print("[ERROR] 因子名称列表为空")
            return pd.Series()
        
        # 获取所有因子值
        factor_data = pd.DataFrame()
        for name in factor_names:
            if name in self.factors:
                factor_data[name] = self.factors[name]
            else:
                print(f"[WARN] 因子 '{name}' 不存在，已跳过")
        
        if factor_data.empty:
            return pd.Series()
        
        # 标准化因子值
        factor_data_normalized = (factor_data - factor_data.mean()) / factor_data.std()
        
        # 计算合成因子
        if method == 'equal':
            # 等权重
            composite = factor_data_normalized.mean(axis=1)
        elif method == 'weighted':
            # 指定权重
            if weights is None:
                weights = [1.0] * len(factor_names)
            weights = np.array(weights[:len(factor_data.columns)])
            composite = (factor_data_normalized * weights).sum(axis=1)
        elif method == 'ic_weighted':
            # IC 加权
            ic_weights = []
            for name in factor_data.columns:
                if name in self.factor_performance:
                    ic = abs(self.factor_performance[name].get('ic', 0))
                    ic_weights.append(ic)
                else:
                    ic_weights.append(1.0)
            
            ic_weights = np.array(ic_weights)
            ic_weights = ic_weights / ic_weights.sum()
            composite = (factor_data_normalized * ic_weights).sum(axis=1)
        else:
            composite = factor_data_normalized.mean(axis=1)
        
        composite.name = 'composite_factor'
        print(f"[OK] 合成因子已创建，形状：{composite.shape}")
        
        return composite
    
    def save_factors(self, output_dir: Optional[str] = None) -> bool:
        """保存因子到文件"""
        output_dir = Path(output_dir) if output_dir else global_config.DATA_FEATURES_DIR
        output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # 保存因子值
            factors_df = pd.DataFrame(self.factors)
            # 追加时间戳区分不同生成批次
            factors_file = add_timestamp_to_path(output_dir / 'all_factors.csv')
            factors_df.to_csv(factors_file, index=True, encoding='utf-8-sig')
            print(f"[OK] 因子值已保存：{factors_file}")
            
            # 保存元数据
            metadata_file = output_dir / 'factor_metadata.json'
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(self.factor_metadata, f, indent=2, ensure_ascii=False, default=str)
            print(f"[OK] 因子元数据已保存：{metadata_file}")
            
            # 保存性能评估
            if self.factor_performance:
                performance_file = output_dir / 'factor_performance.json'
                with open(performance_file, 'w', encoding='utf-8') as f:
                    json.dump(self.factor_performance, f, indent=2, ensure_ascii=False, default=str)
                print(f"[OK] 因子性能已保存：{performance_file}")
            
            return True
        except Exception as e:
            print(f"[ERROR] 保存因子失败：{e}")
            return False
    
    def load_factors(self, factors_file: str) -> bool:
        """从文件加载因子"""
        try:
            factors_df = pd.read_csv(factors_file, encoding='utf-8-sig', index_col=0)
            
            for col in factors_df.columns:
                self.factors[col] = factors_df[col]
            
            print(f"[OK] 已加载 {len(self.factors)} 个因子")
            return True
        except Exception as e:
            print(f"[ERROR] 加载因子失败：{e}")
            return False
    
    def print_summary(self) -> None:
        """打印因子库摘要"""
        print("=" * 80)
        print("因子库摘要")
        print("=" * 80)


def _merge_factor_frame(data: pd.DataFrame, factor_df: pd.DataFrame,
                        target_returns: pd.Series) -> pd.DataFrame:
    """把因子值列与目标收益一次性合并成返回帧

    用 pd.concat 一次性拼接所有因子列，避免在循环里逐列 assign（frame 高度碎片化，
    逐个因子赋值会触发 PerformanceWarning 并严重降低性能）。各因子列先 reindex 到
    data.index，保证与逐列赋值时"对齐到 data 索引"的语义完全一致。
    """
    factor_dict = {
        col: factor_df[col].reindex(data.index)
        for col in factor_df.columns if factor_df[col].notna().sum() > 0
    }
    # 保留消费侧需要的原始/基础列：日内摘要从 30min merged 表推导“较昨日收盘”需要
    # issue_date，推导“较昨增减仓”需要 open_interest + issue_date；O 键本身不写入快照。
    frame = pd.DataFrame(index=data.index)
    for c in ['close', 'open', 'high', 'low', 'volume', 'trade_num',
              'gvn_trade_num', 'tkn_trade_num']:
        if c in data.columns:
            frame[c] = data[c]
    if 'o_time' in data.columns:
        frame['issue_date'] = data['o_time']
    for _o_col, _raw_col in {
        'o_open_interest': 'open_interest',
        'o_oi_change': 'oi_change',
        'o_volume_change': 'volume_change',
        'o_settlement_price': 'settlement_price',
    }.items():
        if _o_col in data.columns:
            frame[_raw_col] = data[_o_col]
    frame['target_return'] = target_returns
    frame['target_binary'] = (target_returns > 0).astype(int)
    return pd.concat([frame, pd.DataFrame(factor_dict, index=data.index)], axis=1)


class FactorPoolTool(BaseTool):
    """因子库管理工具（供 LLM 调用）"""

    meta = ToolMeta(
        name="factor_pool",
        version="2.1.0",
        category="factor",
        description="管理因子库：加载已保存的因子、查看因子列表、选择最优因子、创建合成因子、计算技术指标因子等。"
                    "因子库按 O/C/F 三层组织：O 为原始数据底座（落盘、只读校验）、C 为算子层单文件字典、"
                    "F 为高级因子层单因子脚本。双库分离（factor_metadata 的 library 字段）：native 与 alpha158。"
                    "所有被计算的因子统一参与 IC 评估（无激活/静默门控）。"
                    "action='compute' 时 factor_names 可传 'native'/'alpha158' 按库计算，'C'/'F' 按层计算，"
                    "'all'=全部注册因子，'raw'=原始层因子。"
                    "计算结果存入 SessionStore，使用 session_store(action='inspect') 查看完整因子数据。",
        author="core",
    )

    def __init__(self, factor_pool: Optional[FactorPool] = None):
        super().__init__()
        self.pool = factor_pool or FactorPool()

    @property
    def parameters(self):
        return [
            ToolParameter(
                name="action",
                description="操作类型",
                type="string",
                required=True,
                enum=["list", "load", "select_top", "composite", "compute"],
            ),
            ToolParameter(
                name="metric",
                description="选择因子的评估指标（当 action=select_top 时使用）",
                type="string",
                required=False,
                enum=["ic", "ic_rank", "long_short_return"],
            ),
            ToolParameter(
                name="top_n",
                description="选择前 N 个因子（当 action=select_top 时使用）",
                type="number",
                required=False,
            ),
            ToolParameter(
                name="factor_names",
                description="用于合成因子的因子列表（逗号分隔，当 action=composite 时使用），或指定计算的因子名称（当 action=compute 时使用，默认 all 计算全部；支持 all/raw/native/alpha158/C/F 或逗号分隔因子名）",
                type="string",
                required=False,
            ),
            ToolParameter(
                name="file_path",
                description="文件路径，必须位于 Database/raw 下。当 action=load 时指向预计算因子 CSV 文件；当 action=compute 时指向 K 线数据 CSV 文件。与 data_tag 二选一，优先使用 data_tag",
                type="string",
                required=False,
            ),
            ToolParameter(
                name="data_tag",
                description="SessionStore 中的数据 tag（由 dm_api 返回）。当 action=compute 时，优先使用 data_tag 从内存获取 K 线数据，与 file_path 二选一",
                type="string",
                required=False,
            ),
            ToolParameter(
                name="price_type",
                description="使用的价格类型（当 action=compute 时使用）。net_price=净价（默认），yield=收益率",
                type="string",
                required=False,
            ),
            ToolParameter(
                name="forward_periods",
                description="因子评估时未来收益率计算周期数（当 action=compute 时使用，默认 1 期）",
                type="number",
                required=False,
            ),
            ToolParameter(
                name="save_path",
                description="保存合并了因子列和训练标签的 CSV 文件路径（可选，提供后自动生成可供模型训练的完整数据集）。"
                            "只允许保存至 temporal_data/ 或 Database/models/ml_exports/；"
                            "Database/raw/ 是模型训练的本地数据输入区，只存放原始K线文件，不要放入产出件",
                type="string",
                required=False,
            ),
        ]

    def execute(self, **kwargs) -> ToolResult:
        import pandas as pd
        action = kwargs.get("action") or "list"

        try:
            if action == "list":
                # 内存池已计算/加载的因子
                pool_factors = self.pool.list_factors()
                # 注册表目录（按 library 分组，让 LLM 感知 native / alpha158 双库）
                from Factorsbase.factors import discover_factors, FactorRegistry
                registry = FactorRegistry()
                if not registry.list_factor_names():
                    discover_factors()
                libraries = {}
                for lib in registry.list_libraries():
                    libraries[lib] = registry.list_factor_names(library=lib)
                lib_summary = "，".join(f"{lib}={len(v)}个" for lib, v in libraries.items())
                return ToolResult(
                    success=True,
                    message=f"已加载 {len(pool_factors)} 个因子；注册表目录按库分组：{lib_summary}",
                    data={"factors": pool_factors, "libraries": libraries},
                )

            elif action == "load":
                file_path = kwargs.get("file_path") or ""
                if not file_path:
                    return ToolResult(success=False, message="", error="load 操作需要提供 file_path")
                from bond_quant_agent.core.path_guard import resolve_read_path
                file_path = str(resolve_read_path(file_path))
                ok = self.pool.load_factors(file_path)
                if ok:
                    return ToolResult(
                        success=True,
                        message=f"已从 {file_path} 加载 {len(self.pool.list_factors())} 个因子",
                        data={"factors": self.pool.list_factors()},
                    )
                return ToolResult(success=False, message="", error="加载因子失败")

            elif action == "select_top":
                metric = kwargs.get("metric") or "ic"
                top_n = int(kwargs.get("top_n") or 10)
                top_factors = self.pool.select_top_factors(metric=metric, top_n=top_n)
                # 附带每个因子的指标值，避免 LLM 只看到名称而看不到分数
                evaluations_with_scores = []
                for fname in top_factors:
                    perf = self.pool.factor_performance.get(fname, {})
                    evaluations_with_scores.append({
                        "name": fname,
                        metric: _round_safe(perf.get(metric, 0)),
                        "ic": _round_safe(perf.get("ic", 0)),
                        "ic_rank": _round_safe(perf.get("ic_rank", 0)),
                    })
                return ToolResult(
                    success=True,
                    message=f"根据 {metric} 选择的前 {top_n} 个因子",
                    data={
                        "top_factors": top_factors,
                        "evaluations": evaluations_with_scores,
                    },
                )

            elif action == "composite":
                factor_names_str = kwargs.get("factor_names") or ""
                factor_names = [f.strip() for f in factor_names_str.split(",") if f.strip()]
                if not factor_names:
                    return ToolResult(success=False, message="", error="composite 操作需要提供 factor_names")
                composite = self.pool.create_composite_factor(factor_names, method='equal')
                return ToolResult(
                    success=True,
                    message=f"已创建合成因子，共 {len(composite)} 个数据点",
                    data={
                        "shape": list(composite.shape),
                        "mean": round(float(composite.mean()), 4),
                        "std": round(float(composite.std()), 4),
                    },
                )

            elif action == "compute":
                data_tag = kwargs.get("data_tag") or ""
                file_path = kwargs.get("file_path") or ""
                factor_names_str = kwargs.get("factor_names") or "all"
                price_type = kwargs.get("price_type") or "net_price"
                forward_periods = int(kwargs.get("forward_periods") or 1)

                # 优先从 SessionStore 获取数据，其次从 CSV 文件
                if data_tag and self._session_store and self._session_store.exists(data_tag):
                    df = self._session_store.get(data_tag)
                    print(f"[OK] 从 SessionStore 获取数据，tag='{data_tag}'，共 {len(df)} 行")
                elif file_path:
                    from bond_quant_agent.core.path_guard import resolve_read_path
                    file_path = str(resolve_read_path(file_path))
                    df = pd.read_csv(file_path, encoding='utf-8-sig')
                else:
                    return ToolResult(
                        success=False, message="",
                        error="compute 操作需要提供 data_tag（SessionStore 中的K线数据）或 file_path（K线数据CSV文件）",
                    )

                # ── O 层适配与校验（2026-10-29 三层升级）─────────────────────
                # 目标：C/F 只从 O 字段取数；拉到的原始数据先适配为 o_*、按组合门槛校验，
                # 通过后落盘 O 库。data_tag 已是 o: 前缀时直接复用，不重复落盘。
                from bond_quant_agent.tools.data import o_layer_store
                from Factorsbase.o_layer import CORE_REQUIRED

                _KNOWN_PERIODS = {'1min', '5min', '15min', '30min', '60min', 'daily', 'weekly', 'monthly'}
                code = (kwargs.get("code") or "").strip()
                period = (kwargs.get("period") or "").strip()

                if data_tag.startswith("o:"):
                    _parts = data_tag.split(":")
                    if len(_parts) >= 4:
                        code = code or _parts[1]
                        period = period or _parts[2]
                        price_type = _parts[3]
                if (not code or not period) and data_tag:
                    _parts = data_tag.split(":")
                    if len(_parts) >= 3 and _parts[1] in _KNOWN_PERIODS:
                        code = code or _parts[0]
                        period = period or _parts[1]
                if not period and 'kline_type' in df.columns and len(df):
                    period = str(df['kline_type'].iloc[0])
                code = code.split('.')[0] if code else code
                _persist_ok = bool(
                    code and period in _KNOWN_PERIODS
                    and not data_tag.upper().startswith('TEST')
                    and code.upper() not in {'UNKNOWN', 'TEST'}
                )

                # 计算因子（委托因子库模块）
                from Factorsbase.factors import discover_factors, FactorRegistry
                registry = FactorRegistry()
                if not registry.list_factor_names():
                    discover_factors()

                # factor_names 支持：all / raw / native / alpha158 / C / F / 具体名称列表
                _key = factor_names_str.lower()
                if _key == "all":
                    factors_to_compute = registry.get_all_factors()
                elif _key == "raw":
                    factors_to_compute = registry.get_raw_layer()
                elif _key == "native":
                    factors_to_compute = registry.get_by_library('native')
                elif _key == "alpha158":
                    factors_to_compute = registry.get_by_library('alpha158')
                elif _key == "c":
                    factors_to_compute = registry.get_by_tier('C')
                elif _key == "f":
                    factors_to_compute = registry.get_by_tier('F')
                else:
                    names = [f.strip() for f in factor_names_str.split(",") if f.strip()]
                    factors_to_compute = [registry.get_factor(n) for n in names if registry.get_factor(n) is not None]

                requested_factors = list(factors_to_compute)

                # 数据门槛：按本次消费因子的最大 lookback + 前瞻期 + 5 个最少有效样本
                max_lookback = max([int(f.get_meta().lookback or 1) for f in factors_to_compute] or [1])
                required_rows = max_lookback + forward_periods + 5
                # O 合同只硬校验核心四价；因子级缺失的输入（如期货无 volume）在下一步按因子跳过，
                # 不再因单个可选字段把整批组合判死（2026-10-29 修复 TL2612 静默失败）
                required_keys = set(CORE_REQUIRED)
                need_gvn = False

                if 'o_close' in df.columns and 'o_time' in df.columns:
                    o_df = df.copy()
                    validation = o_layer_store.validate_o_data(
                        o_df, price_type=price_type, required_rows=required_rows,
                        required_keys=sorted(required_keys), need_gvn=need_gvn,
                    )
                    persist_info = None
                else:
                    o_df, validation, persist_info = o_layer_store.prepare_dataframe(
                        df, price_type=price_type, code=code or None, period=period or None,
                        required_rows=required_rows, required_keys=sorted(required_keys),
                        need_gvn=need_gvn, persist=_persist_ok, source='factor_pool',
                    )

                if validation['status'] == 'reject':
                    _bad = [f"[{c['rule']}] {c['name']}：{c['detail']}"
                            for c in validation.get('checks', []) if c['status'] == 'reject']
                    return ToolResult(
                        success=False, message="",
                        error="数据检验未通过（O 层）：\n" + "\n".join(_bad)
                              + ("\n建议：" + "；".join(validation.get('notes', [])) if validation.get('notes') else ""),
                    )
                if validation['status'] == 'warn':
                    print(f"[WARN] O 层数据检验有警告：{len([c for c in validation.get('checks', []) if c['status'] == 'warn'])} 项")
                if persist_info and persist_info.get('persisted'):
                    print(f"[OK] O 层落盘：{persist_info.get('dataset_id')}（{persist_info.get('rows')} 行）")

                data = o_df

                # 因子级输入可用性筛选：单个因子缺可选 O 字段（如期货无 volume）时只跳过该因子，
                # 不因一个字段拖垮整批组合；跳过原因随结果返回，供报告如实披露。
                runnable_factors = []
                skipped_missing = []
                for f in factors_to_compute:
                    missing = [
                        k for k in (f.get_meta().inputs or [])
                        if k.startswith('o_') and (k not in data.columns or data[k].isna().all())
                    ]
                    if missing:
                        skipped_missing.append({'name': f.get_name(), 'missing': missing})
                    else:
                        runnable_factors.append(f)
                if not runnable_factors:
                    return ToolResult(
                        success=False, message="",
                        error="目标因子所需 O 字段全部缺失，无法计算："
                              + "；".join(f"{s['name']} 缺 {s['missing']}" for s in skipped_missing),
                    )
                if skipped_missing:
                    print(f"[WARN] 跳过 {len(skipped_missing)} 个因子（缺少 O 字段）："
                          + "；".join(f"{s['name']} 缺 {s['missing']}" for s in skipped_missing[:5])
                          + (" ..." if len(skipped_missing) > 5 else ""))
                factors_to_compute = runnable_factors

                # 价格别名回填（C/F 表达式沿用 close/open/high/low/volume）
                for _o, _legacy in {
                    'o_close': 'close', 'o_open': 'open', 'o_high': 'high', 'o_low': 'low',
                    'o_volume': 'volume', 'o_trade_num': 'trade_num',
                    'o_gvn_trade_num': 'gvn_trade_num', 'o_tkn_trade_num': 'tkn_trade_num',
                }.items():
                    if _o in data.columns:
                        data[_legacy] = data[_o]

                # 前向填充价格列的间歇性 NaN（低流动性时段）；只作用于计算副本，不回写 O 库
                for price_col in ['close', 'open', 'high', 'low']:
                    if price_col in data.columns:
                        nan_before = data[price_col].isna().sum()
                        if nan_before > 0:
                            data[price_col] = data[price_col].ffill()
                            print(f"[OK] {price_col} 列前向填充 {nan_before} 个 NaN（低流动性时段）")

                if 'close' not in data.columns:
                    return ToolResult(
                        success=False, message="",
                        error="数据中缺少价格列，请确保数据包含 *_net_price、*_price 或 *_yield 列",
                    )

                # 金字塔分层计算：求依赖闭包 → 拓扑排序 → 生长式上下文
                # 原始层先算并回填 context，应用层消费原始层输出（算一次、被复用）
                context, computed_names = registry.compute_with_dependencies(data, factors_to_compute)

                # 仅持久化被请求的目标因子列（闭包中的原始层依赖算完即弃，下游零感知）
                target_names = [f.get_name() for f in factors_to_compute]
                valid_cols = [n for n in target_names if n in context.columns and context[n].notna().sum() > 0]
                factor_df = context[valid_cols].copy() if valid_cols else pd.DataFrame(index=data.index)

                if factor_df.empty or all(c.isna().all() for _, c in factor_df.items()):
                    return ToolResult(
                        success=False, message="",
                        error=f"未能从数据中计算出有效的因子（共 {len(data)} 行数据）",
                    )

                # 添加到因子池
                added_count = 0
                for col in factor_df.columns:
                    if factor_df[col].notna().sum() > 0:
                        self.pool.add_factor(col, factor_df[col])
                        added_count += 1
                print(f"[OK] 已添加 {added_count} 个因子到因子库")

                # 计算未来收益率作为评估目标
                target_returns = data['close'].pct_change(forward_periods).shift(-forward_periods)

                # 评估每个目标因子（IC 评估无门控：本轮计算的目标因子统一评 IC）
                evaluations = []
                evaluation_errors = []
                for col in factor_df.columns:
                    # 动态阈值：至少有 5 个有效值或数据行数的 1/3（取较小者，上限 30）
                    min_valid = max(5, min(30, len(data) // 3))
                    if factor_df[col].notna().sum() < min_valid:
                        continue
                    try:
                        eval_result = self.pool.evaluate_factor(col, target_returns)
                        if eval_result:
                            evaluations.append(eval_result)
                    except Exception as e:  # noqa: BLE001 - 记录失败因子，禁止静默跳过
                        evaluation_errors.append({"name": col, "error": str(e)})
                        print(f"[WARN] 因子评估失败：{col} - {e}")

                # 按 |IC| 排序（None/NaN 均视作 0 兜底：NaN 是真值，`or 0` 不生效，
                # abs(NaN)=NaN 会让排序结果错乱，把强因子挤到队尾）
                evaluations.sort(key=lambda x: _abs_ic_safe(x.get('ic')), reverse=True)

                # 如果提供了 save_path，保存合并了因子和训练标签的数据集（自动追加时间戳防覆盖）
                save_path_str = kwargs.get("save_path") or ""
                if save_path_str:
                    from bond_quant_agent.core.path_guard import resolve_write_path
                    raw_save = Path(save_path_str)
                    if not raw_save.is_absolute() and raw_save.parent == Path("."):
                        raw_save = global_config.DATA_RAW_DIR / raw_save.name
                    save_path = add_timestamp_to_path(resolve_write_path(
                        raw_save,
                        roots=[
                            global_config.TEMPORAL_DATA_DIR,
                            global_config.PROJECT_ROOT / "Database" / "models" / "ml_exports",
                        ],
                    ))
                    merged = _merge_factor_frame(data, factor_df, target_returns)
                    # 导出前将 issue_date 从毫秒时间戳转为 UTC+8 时区的 datetime，使 date_format 生效
                    merged_export = merged.copy()
                    if 'issue_date' in merged_export.columns and pd.api.types.is_integer_dtype(merged_export['issue_date']):
                        merged_export['issue_date'] = pd.to_datetime(merged_export['issue_date'], unit='ms', utc=True).dt.tz_convert('Asia/Shanghai')
                    save_path.parent.mkdir(parents=True, exist_ok=True)
                    merged_export.to_csv(str(save_path), index=False, encoding='utf-8-sig', date_format='%Y-%m-%d')
                    save_path_str = str(save_path)

                # 构造返回消息
                total_computed = len(factor_df.columns)
                total_evaluated = len(evaluations)
                msg = f"已计算 {total_computed} 个因子，成功评估 {total_evaluated} 个"
                if evaluation_errors:
                    msg += f"，评估失败 {len(evaluation_errors)} 个（详见 evaluation_errors）"
                if evaluations:
                    best = evaluations[0]
                    msg += f"，最佳因子 '{best.get('name','')}' IC={best.get('ic',0):.4f}"
                if save_path_str:
                    msg += f"，训练数据已保存至 {save_path_str}（可用 target_binary 列作为训练标签）"

                # 将因子计算结果存入 SessionStore
                factor_tag = ""
                if self._session_store is not None:
                    merged_df = _merge_factor_frame(data, factor_df, target_returns)

                    # 裁掉滚动窗口产生的前导 NaN 行，保留从第一个有效因子值开始的数据
                    # 用纯位置索引定位首个有效行：若索引含重复标签，index.get_loc(label) 会返回
                    # slice 而非 int，与 int 比较时引发 "slice 与 int 不支持比较" 崩溃。
                    factor_cols = [c for c in factor_df.columns if c in merged_df.columns]
                    if factor_cols:
                        any_valid = merged_df[factor_cols].notna().any(axis=1)
                        if any_valid.any():
                            trim_loc = int(any_valid.values.argmax())  # 首个非全 NaN 行的位置
                            if trim_loc > 0:
                                merged_df = merged_df.iloc[trim_loc:].reset_index(drop=True)
                    base_tag = data_tag if data_tag else (Path(file_path).stem if file_path else "manual")
                    factor_tag = f"{base_tag}:factors"
                    self._session_store.put(factor_tag, merged_df, source="factor_pool", factors=list(factor_df.columns))
                    print(f"[OK] 因子计算结果已存入 SessionStore，tag='{factor_tag}'")
                    msg += f"。调用 session_store(action='inspect', tag='{factor_tag}') 查看完整因子数据"

                # === 表2：分析指标数据表（metric_results：完整字段，按|IC|降序）===
                # 全量透传、不做 Top 截断——展示多少由下游摘要层/模板决定；
                # 曾在此 [:10] 截断，叠加模板"列出全部已评估因子"，导致报告只见
                # 冠军段而得出"本周期无弱势因子"的全称误判（2026-08-27 修复）
                metric_results = []
                for ev in evaluations:
                    # 多空收益失败语义（2026-08-27）：None=不可测（样本不足/切组失败/
                    # 两端组缺失），禁止 `or 0` 洗回伪零值；原因文本随 lsr_error 透传
                    _lsr = ev.get("long_short_return")
                    metric_results.append({
                        "factor_name": ev.get("name", ""),
                        "ic": round(ev.get("ic") or 0, 4),
                        "ic_rank": round(ev.get("ic_rank") or 0, 4),
                        "long_short_return": (
                            round(_lsr, 6) if isinstance(_lsr, (int, float)) else None
                        ),
                        "lsr_error": ev.get("lsr_error", "") or "",
                        "sample_size": ev.get("sample_size", 0),
                        "ic_rating": ev.get("ic_rating", ""),
                        "ic_rank_rating": ev.get("ic_rank_rating", ""),
                        "quintile_returns": ev.get("quintile_returns", {}),
                        "mean_factor": round(ev.get("mean_factor", 0), 6),
                        "std_factor": round(ev.get("std_factor", 0), 6),
                        "skewness": round(ev.get("skewness", 0), 4),
                        "kurtosis": round(ev.get("kurtosis", 0), 4),
                    })

                # 向后兼容别名：5字段子集（nodes.py / save_factor_memory / 测试依赖 evaluations）
                eval_summary = [
                    {
                        "name": m["factor_name"],
                        "ic": m["ic"],
                        "ic_rank": m["ic_rank"],
                        "long_short_return": m["long_short_return"],
                        "sample_size": m["sample_size"],
                    }
                    for m in metric_results
                ]

                # === 表3a：因子元数据表（全部已注册因子，主键 name）===
                factor_metadata = []
                for f in registry.get_all_factors():
                    meta = f.get_meta()
                    factor_metadata.append({
                        "name": meta.name,
                        "library": meta.library,
                        "category": meta.category,
                        "tier": meta.tier,
                        "layer": meta.layer,
                        "description": meta.description,
                        "required_columns": list(meta.required_columns),
                        "output_columns": list(meta.output_columns),
                        "dependencies": list(meta.dependencies),
                        "inputs": list(meta.inputs),
                        "lookback": meta.lookback,
                        "family": meta.family,
                        "window": meta.window,
                    })

                # === 表3b：指标元数据表（已启用指标，主键 name）===
                from Factorsbase.factors.metrics import MetricRegistry
                metric_registry = MetricRegistry()
                metric_metadata = []
                for m in metric_registry.get_enabled_metrics():
                    meta = m.get_meta()
                    metric_metadata.append({
                        "name": meta.name,
                        "description": meta.description,
                        "higher_is_better": meta.higher_is_better,
                        "thresholds": dict(meta.thresholds),
                        "enabled_by_default": meta.enabled_by_default,
                    })

                # === 三表关联指南（指导 LLM 跨表关联查询）===
                mapping_guide = {
                    "factor_data_ref": "data_tag 指向的 SessionStore DataFrame，列名=因子名",
                    "relation_factor": "metric_results.factor_name ↔ factor_metadata.name（因子评估结果关联因子元数据）",
                    "relation_metric": "metric_results 各指标字段 ↔ metric_metadata.name（ic/ic_rank/long_short_return 对应指标；distribution 展开为 mean_factor/std_factor/skewness/kurtosis）",
                    "usage": "查因子含义→在 factor_metadata 中按 name 查 description；查指标含义→在 metric_metadata 中按 name 查 description",
                }

                return ToolResult(
                    success=True,
                    message=msg,
                    data={
                        "data_tag": factor_tag,
                        "source_tag": data_tag if data_tag else None,
                        "price_type": price_type,
                        "total_rows": len(data),
                        "factors_computed": list(factor_df.columns),
                        "factor_count": total_computed,
                        "evaluated_count": total_evaluated,
                        "tier_counts": {
                            "C": len([f for f in requested_factors if (f.get_meta().tier or 'C') == 'C']),
                            "F": len([f for f in requested_factors if (f.get_meta().tier or 'C') == 'F']),
                        },
                        "skipped_factors": list(dict.fromkeys(
                            [s['name'] for s in skipped_missing]
                            + [f.get_name() for f in requested_factors if f.get_name() not in factor_df.columns]
                        )),
                        "skipped_reasons": skipped_missing,
                        "evaluation_errors": evaluation_errors,
                        "o_validation": validation,
                        "o_persist": persist_info,
                        "metric_results": metric_results,
                        "factor_metadata": factor_metadata,
                        "metric_metadata": metric_metadata,
                        "mapping_guide": mapping_guide,
                        "evaluations": eval_summary,
                        "save_path": save_path_str if save_path_str else None,
                        "factor_memory_available": True,
                        "factor_memory_hint": "可调用 factor_memory(action=save) 将本次结论保存到数据库·因子记忆（需先询问用户确认）",
                    },
                )

            else:
                return ToolResult(success=False, message="", error=f"未知操作：{action}")

        except Exception as e:
            return ToolResult(
                success=False,
                message="",
                error=f"因子库操作失败：{str(e)}",
            )
