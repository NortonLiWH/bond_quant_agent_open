# -*- coding: utf-8 -*-
"""
数据清洗工具
============
负责数据的清洗和预处理，含 DataCleaner 业务类和 LLM 可调用的 DataCleanerTool。
"""

import pandas as pd
import numpy as np
import re
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path
from datetime import datetime

from bond_quant_agent.core.utils import handle_missing_values, detect_outliers, add_timestamp_to_path
from bond_quant_agent.tools.base import BaseTool, ToolMeta, ToolParameter, ToolResult


class DataCleaner:
    """数据清洗器类"""
    
    def __init__(self):
        """初始化数据清洗器"""
        self.cleaning_report: Dict[str, Any] = {}
    
    def validate_data(self, df: pd.DataFrame,
                      required_columns: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        验证数据质量和完整性（前置检查）
        
        Args:
            df: 待验证的 DataFrame
            required_columns: 必需的列名列表
        
        Returns:
            验证报告字典
        """
        report: Dict[str, Any] = {
            'passed': True,
            'errors': [],
            'warnings': [],
        }

        if df.empty:
            report['passed'] = False
            report['errors'].append("DataFrame 为空")
            return report

        # 必需列检查
        if required_columns:
            missing_cols = set(required_columns) - set(df.columns)
            if missing_cols:
                report['passed'] = False
                report['errors'].append(f"缺少必需的列：{missing_cols}")

        # 重复行检查
        duplicate_count = int(df.duplicated().sum())
        if duplicate_count > 0:
            report['warnings'].append(f"发现 {duplicate_count} 个重复行")

        # 缺失值检查
        missing = df.isnull().sum()
        missing_pct = (missing / len(df) * 100).round(2)
        for col in missing[missing > 0].index:
            pct = float(missing_pct[col])
            if pct > 50:
                report['passed'] = False
                report['errors'].append(f"列 '{col}' 缺失值过多：{pct:.1f}%")
            elif pct > 10:
                report['warnings'].append(f"列 '{col}' 缺失值较多：{pct:.1f}%")

        # 异常值预检（IQR 方法，仅数值列）
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        outlier_total = 0
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outlier_count = int(((df[col] < lower_bound) | (df[col] > upper_bound)).sum())
            if outlier_count > 0:
                outlier_total += outlier_count
        if outlier_total > 0:
            report['warnings'].append(f"检测到约 {outlier_total} 个异常值（IQR方法），将在清洗阶段截断处理")

        report['duplicate_rows'] = duplicate_count
        report['missing_total'] = int(missing.sum())
        report['outlier_estimate'] = outlier_total
        return report

    def clean_data(self, df: pd.DataFrame,
                   sample_name: str = 'Unknown',
                   data_type: str = 'train',
                   required_columns: Optional[List[str]] = None,
                   clip_outliers: bool = False,
                   iqr_k: float = 1.5) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        清洗数据（含前置验证）

        Args:
            df: 输入 DataFrame
            sample_name: 样本组名称
            data_type: 数据类型 ('train' 或 'predict')
            required_columns: 必需的列名列表（验证阶段检查）
            clip_outliers: 是否剪裁异常值（IQR 越界值压回上下界）。默认关闭——仅检测记录、
                不改写任何数值（2026-10-12 用户定标：行情价格是市场事实，禁止被统计规则
                压回边界）；显式传 True 才剪裁（仅供非行情统计数据使用）
            iqr_k: IQR 倍数（默认 1.5）

        Returns:
            (清洗后的 DataFrame, 清洗报告)
        """
        # 副本操作：SessionStore.get 返回内存引用，避免清洗污染原始 tag 数据
        df = df.copy()
        original_shape = df.shape

        # ── 前置验证 ──────────────────────────────────────────────────────────
        validation_report = self.validate_data(df, required_columns=required_columns)

        report = []
        report.append("=" * 80)
        report.append(f"数据清洗报告 - {sample_name}")
        report.append("=" * 80)
        report.append(f"清洗时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"数据类型：{data_type}")

        # 验证摘要
        report.append(f"\n【0】前置验证")
        report.append("-" * 80)
        if validation_report['passed']:
            report.append("验证状态：✓ 通过")
        else:
            report.append("验证状态：✗ 未通过（仍将继续清洗，请关注以下错误）")
        for err in validation_report.get('errors', []):
            report.append(f"  ✗ {err}")
        for warn in validation_report.get('warnings', []):
            report.append(f"  ⚠ {warn}")

        report.append(f"\n原始数据形状：{df.shape}")
        report.append(f"原始数据列：{list(df.columns)}")
        
        # 1. 清理列名 + 空白行剔除
        report.append(f"\n【1】列名清理与空白行剔除")
        report.append("-" * 80)
        original_cols = list(df.columns)
        df.columns = df.columns.str.strip()
        df.columns = df.columns.str.replace(r'\s+', '_', regex=True)  # 空格替换为下划线
        report.append(f"清理前列数：{len(original_cols)}")
        report.append(f"清理后列数：{len(df.columns)}")

        # 空白行剔除：整行全 NaN 或全为空白字符串 → 剔除（单列缺失不剔，由下游 dropna 兜底）
        blank_mask = df.isna()
        for col in df.columns:
            if df[col].dtype == object:
                blank_mask[col] = blank_mask[col] | df[col].astype(str).str.strip().eq('')
        blank_rows = blank_mask.all(axis=1)
        blank_rows_removed = int(blank_rows.sum())
        if blank_rows_removed > 0:
            df = df[~blank_rows].reset_index(drop=True)
            report.append(f"剔除空白行：{blank_rows_removed} 行（整行无有效值）")
        else:
            report.append("未发现空白行 ✅")
        
        # 2. 检测缺失值（仅报告，不自动填充）
        report.append(f"\n【2】缺失值检测")
        report.append("-" * 80)
        missing_before = df.isnull().sum().sum()

        # 提前定义 numeric_cols，供缺失值检测和异常值检测共用
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if missing_before > 0:
            report.append(f"检测到缺失值总数：{missing_before}")
            # 数值列缺失情况
            for col in numeric_cols:
                null_count = df[col].isnull().sum()
                if null_count > 0:
                    report.append(f"  数值列 '{col}': {null_count} 个缺失（占比 {null_count/len(df)*100:.1f}%）")
            # 非数值列缺失情况
            non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns
            for col in non_numeric_cols:
                null_count = df[col].isnull().sum()
                if null_count > 0:
                    report.append(f"  文本列 '{col}': {null_count} 个缺失")
            report.append("  ⚠️ 缺失值未自动填充，请根据分析需求决定处理方式")
        else:
            report.append("未检测到缺失值 ✅")
        
        # 3. 异常值检测与剪裁（clip_outliers=True 时越界值压回上下界）
        report.append(f"\n【3】异常值检测与剪裁")
        report.append("-" * 80)
        outliers_detected = 0
        clip_stats: List[Dict[str, Any]] = []
        clipped_cells_total = 0

        for col in numeric_cols:
            # 使用 IQR 方法检测异常值
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - iqr_k * IQR
            upper_bound = Q3 + iqr_k * IQR

            outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
            outlier_count = int(outlier_mask.sum())
            outliers_detected += outlier_count

            if outlier_count > 0:
                report.append(f"  列 '{col}': {outlier_count} 个异常值（边界 [{lower_bound:.4f}, {upper_bound:.4f}]）")

            # 剪裁处理：IQR==0 的近常数列跳过（防止整列被压平成一个值）
            if clip_outliers and IQR > 0 and outlier_count > 0:
                df[col] = df[col].clip(lower_bound, upper_bound)
                clipped_cells_total += outlier_count
                clip_stats.append({
                    'column': col,
                    'lower_bound': float(lower_bound),
                    'upper_bound': float(upper_bound),
                    'clipped_count': outlier_count,
                    'clipped_pct': round(outlier_count / len(df) * 100, 2),
                })
                report.append(f"    → 已剪裁至边界（{outlier_count} 个值，占比 {outlier_count/len(df)*100:.2f}%）")

        if clip_outliers:
            if clipped_cells_total > 0:
                report.append(f"剪裁单元格总数：{clipped_cells_total}（涉及 {len(clip_stats)} 列）")
            else:
                report.append("无需剪裁 ✅")
        else:
            if outliers_detected > 0:
                report.append(f"检测到的异常值总数：{outliers_detected}")
                report.append("  ⚠️ 剪裁未启用（clip_outliers=False），异常值未处理")
            else:
                report.append("未检测到异常值 ✅")
        
        # 4. 检测重复行（仅报告，不自动删除）
        report.append(f"\n【4】重复行检测")
        report.append("-" * 80)
        duplicate_count = df.duplicated().sum()
        if duplicate_count > 0:
            report.append(f"检测到重复行：{duplicate_count} 行")
            report.append("  ⚠️ 重复行未自动删除，请根据分析需求决定处理方式")
        else:
            report.append("未发现重复行 ✅")
        
        # 5. 数据类型转换
        report.append(f"\n【5】数据类型转换")
        report.append("-" * 80)
        
        # 尝试将日期列转换为 datetime 类型
        date_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
        for col in date_cols:
            try:
                # 保留 issue_date 原始毫秒时间戳，issue_time 为纯时间格式，均跳过转换
                if col.lower() in ('issue_date', 'issue_time'):
                    report.append(f"  列 '{col}': 跳过转换，保留原始格式")
                    continue
                # 检测纯时间格式（HH:MM:SS），避免 pd.to_datetime 自动补全日期
                non_null = df[col].dropna()
                if not non_null.empty:
                    sample_vals = non_null.head(10)
                    if all(bool(re.match(r'^\d{2}:\d{2}(:\d{2})?$', str(v).strip())) for v in sample_vals):
                        report.append(f"  列 '{col}': 纯时间格式，跳过转换")
                        continue
                # 处理毫秒时间戳（如 issue_date = 1780588800000）
                if df[col].dtype in ('int64', 'float64') and df[col].max() > 1e12:
                    df[col] = pd.to_datetime(df[col], unit='ms')
                else:
                    df[col] = pd.to_datetime(df[col])
                report.append(f"  列 '{col}': 转换为 datetime 类型")
            except:
                pass
        
        # 6. 最终数据形状
        report.append(f"\n【6】清洗后数据")
        report.append("-" * 80)
        report.append(f"最终数据形状：{df.shape}")
        report.append(f"删除行数：{len(df.columns) - df.shape[1]} 列")
        report.append(f"内存使用：{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        # 7. 数据质量评分
        report.append(f"\n【7】数据质量评分")
        report.append("-" * 80)
        quality_score = self._calculate_quality_score(df)
        report.append(f"数据质量评分：{quality_score:.2f}/100")
        
        report.append("\n" + "=" * 80)
        
        # 创建清洗报告字典
        missing_after = df.isnull().sum().sum()  # 清洗后缺失值数量（未自动填充，应与清洗前相同）
        self.cleaning_report = {
            'sample_name': sample_name,
            'data_type': data_type,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'original_shape': original_shape,
            'cleaned_shape': df.shape,
            'missing_values_removed': missing_before - missing_after,
            'outliers_detected': outliers_detected,
            'clip_applied': bool(clip_outliers),
            'clipped_cells_total': clipped_cells_total,
            'clip_stats': clip_stats,
            'blank_rows_removed': blank_rows_removed,
            'duplicates_removed': duplicate_count,
            'quality_score': quality_score,
            'validation': validation_report,
            'report_text': '\n'.join(report)
        }
        
        return df, self.cleaning_report
    
    def _calculate_quality_score(self, df: pd.DataFrame) -> float:
        """
        计算数据质量评分（0-100）
        
        Args:
            df: DataFrame
        
        Returns:
            质量评分
        """
        score = 100.0
        
        # 缺失值扣分
        missing_pct = df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100
        score -= missing_pct * 0.5
        
        # 重复行扣分
        duplicate_pct = df.duplicated().sum() / len(df) * 100
        score -= duplicate_pct * 0.3
        
        # 数值列的偏度扣分
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            skewness = abs(df[col].skew())
            if skewness > 3:
                score -= 2
        
        return max(0, min(100, score))
    
    def save_cleaning_report(self, df: pd.DataFrame, output_path: str, 
                            sample_name: str = 'Unknown') -> bool:
        """
        保存清洗后的数据和报告
        
        Args:
            df: 清洗后的 DataFrame
            output_path: 输出路径
            sample_name: 样本组名称
        
        Returns:
            是否保存成功
        """
        try:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # 保存清洗后的数据
            df.to_csv(output_path, index=False, encoding='utf-8-sig')
            print(f"[OK] 清洗后的数据已保存：{output_path}")
            
            # 保存清洗报告
            report_path = output_path.with_name(f"{output_path.stem}_cleaning_report.txt")
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(self.cleaning_report.get('report_text', ''))
            print(f"[OK] 清洗报告已保存：{report_path}")
            
            return True
        except Exception as e:
            print(f"[ERROR] 保存失败：{e}")
            return False
    
    def print_cleaning_report(self) -> None:
        """打印清洗报告"""
        if not self.cleaning_report:
            print("没有清洗报告")
            return
        
        print(self.cleaning_report.get('report_text', ''))


class DataCleanerTool(BaseTool):
    """数据清洗工具（供 LLM 调用）"""

    meta = ToolMeta(
        name="data_cleaner",
        version="2.3.0",
        category="data",
        description="清洗和预处理债券数据，包括前置验证（必需列、缺失值、异常值预检）、"
                    "空白行剔除、异常值 IQR 剪裁（越界值压回上下界，clip_outliers 显式开启，默认关闭）、"
                    "缺失值检测、重复行检测等，清洗明细记录进清洗报告。"
                    "支持从 SessionStore（data_tag）或 CSV 文件（file_path）加载数据，"
                    "清洗后存入 SessionStore。使用 session_store(action='inspect') 查看完整结果。",
        author="core",
    )

    def __init__(self, cleaner: Optional[DataCleaner] = None):
        super().__init__()
        self.cleaner = cleaner or DataCleaner()

    @property
    def parameters(self):
        return [
            ToolParameter(
                name="data_tag",
                description="SessionStore 中的数据 tag（由 dm_api 或 data_loader 返回）。优先使用 data_tag 从内存获取数据",
                type="string",
                required=False,
            ),
            ToolParameter(
                name="file_path",
                description="待清洗数据文件路径，必须位于 Database/raw 下（可只给文件名）。与 data_tag 二选一",
                type="string",
                required=False,
            ),
            ToolParameter(
                name="output_path",
                description="清洗后数据的 CSV 保存路径，必须位于 temporal_data 下（可选）",
                type="string",
                required=False,
            ),
            ToolParameter(
                name="required_columns",
                description="必需列名列表（逗号分隔，如 'close,open,high,low'）。验证阶段会检查这些列是否存在",
                type="string",
                required=False,
            ),
            ToolParameter(
                name="clip_outliers",
                description="是否剪裁异常值（IQR 越界值压回上下界并记录明细）。默认关闭（仅检测不改写）；传 true 显式开启——注意会改写数值，仅供非行情统计数据使用",
                type="boolean",
                required=False,
            ),
        ]

    def execute(self, **kwargs) -> ToolResult:
        import pandas as pd
        data_tag = kwargs.get("data_tag") or ""
        file_path = kwargs.get("file_path") or ""
        output_path = kwargs.get("output_path") or ""
        required_columns_raw = kwargs.get("required_columns") or ""
        clip_outliers_raw = kwargs.get("clip_outliers", False)
        if isinstance(clip_outliers_raw, str):
            clip_outliers = clip_outliers_raw.strip().lower() not in ("false", "0", "no", "off")
        else:
            clip_outliers = bool(clip_outliers_raw)

        try:
            from bond_quant_agent.core.path_guard import resolve_read_path, resolve_write_path
            if file_path:
                file_path = str(resolve_read_path(file_path))
            if output_path:
                output_path = str(resolve_write_path(output_path))

            # 解析必需列
            required_columns = (
                [c.strip() for c in required_columns_raw.split(",") if c.strip()]
                if required_columns_raw else None
            )

            # 优先从 SessionStore 获取数据
            if data_tag and self._session_store and self._session_store.exists(data_tag):
                df = self._session_store.get(data_tag)
                print(f"[OK] 从 SessionStore 获取数据，tag='{data_tag}'，共 {len(df)} 行")
            elif file_path:
                df = pd.read_csv(file_path)
            else:
                return ToolResult(
                    success=False, message="",
                    error="需要提供 data_tag（SessionStore 中的数据）或 file_path（CSV文件路径）",
                )
            original_shape = df.shape

            # 清洗（含前置验证 + 异常值剪裁）
            df_clean, report = self.cleaner.clean_data(
                df, sample_name="LLM_Clean", required_columns=required_columns,
                clip_outliers=clip_outliers,
            )

            # 可选保存（自动追加时间戳防覆盖）
            if output_path:
                output_path = add_timestamp_to_path(output_path)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                df_clean.to_csv(str(output_path), index=False, encoding='utf-8-sig')

            # 清洗结果存入 SessionStore
            cleaned_tag = ""
            if self._session_store is not None:
                base = data_tag if data_tag else (Path(file_path).stem if file_path else "data")
                cleaned_tag = f"{base}:cleaned"
                self._session_store.put(cleaned_tag, df_clean, source="data_cleaner")
                print(f"[OK] 清洗结果已存入 SessionStore，tag='{cleaned_tag}'")

            validation = report.get("validation", {})
            validation_passed = validation.get("passed", True)

            inspect_hint = f"。调用 session_store(action='inspect', tag='{cleaned_tag}') 查看完整清洗结果" if cleaned_tag else ""
            status_note = "（前置验证未通过，已继续清洗）" if not validation_passed else ""
            clip_note = f"，剪裁 {report.get('clipped_cells_total', 0)} 个异常值" if report.get("clip_applied") else "（剪裁未启用）"
            blank_note = f"，剔除空白行 {report.get('blank_rows_removed', 0)} 行" if report.get("blank_rows_removed", 0) > 0 else ""
            return ToolResult(
                success=True,
                message=f"数据清洗完成{status_note}：{original_shape} → {df_clean.shape}，"
                        f"质量评分 {report.get('quality_score', 0):.1f}/100{clip_note}{blank_note}{inspect_hint}",
                data={
                    "original_shape": list(original_shape),
                    "cleaned_shape": list(df_clean.shape),
                    "missing_values_removed": report.get("missing_values_removed", 0),
                    "outliers_detected": report.get("outliers_detected", 0),
                    "clip_applied": report.get("clip_applied", False),
                    "clipped_cells_total": report.get("clipped_cells_total", 0),
                    "clip_stats": report.get("clip_stats", []),
                    "blank_rows_removed": report.get("blank_rows_removed", 0),
                    "duplicates_removed": report.get("duplicates_removed", 0),
                    "quality_score": round(report.get("quality_score", 0), 2),
                    "validation_passed": validation_passed,
                    "validation_errors": validation.get("errors", []),
                    "validation_warnings": validation.get("warnings", []),
                    "data_tag": cleaned_tag,
                    "output_path": output_path or None,
                },
            )
        except Exception as e:
            return ToolResult(
                success=False,
                message="",
                error=f"数据清洗失败：{str(e)}",
            )
