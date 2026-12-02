"""
结果分析器
==========
分析模型预测结果
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path
from datetime import datetime

from bond_quant_agent.core.config import global_config
from bond_quant_agent.tools.base import BaseTool, ToolMeta, ToolParameter, ToolResult


class ResultAnalyzer:
    """结果分析器类"""
    
    def __init__(self):
        """初始化结果分析器"""
        self.analysis_results: Dict[str, Any] = {}
    
    def analyze_predictions(self, y_true: np.ndarray, y_pred: np.ndarray,
                           y_pred_proba: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        分析预测结果
        
        Args:
            y_true: 真实标签
            y_pred: 预测标签
            y_pred_proba: 预测概率
        
        Returns:
            分析结果
        """
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            confusion_matrix, classification_report, roc_curve, auc,
            precision_recall_curve, average_precision_score
        )
        
        # 基本指标
        results = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        }
        
        # 混淆矩阵
        cm = confusion_matrix(y_true, y_pred)
        results['confusion_matrix'] = cm
        
        # 分类报告
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        results['classification_report'] = report
        
        # ROC 曲线和 AUC
        if y_pred_proba is not None:
            if len(y_pred_proba.shape) > 1 and y_pred_proba.shape[1] > 1:
                fpr, tpr, _ = roc_curve(y_true, y_pred_proba[:, 1])
                roc_auc = auc(fpr, tpr)
                results['roc_auc'] = roc_auc
                results['roc_curve'] = {'fpr': fpr.tolist(), 'tpr': tpr.tolist()}
            else:
                fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
                roc_auc = auc(fpr, tpr)
                results['roc_auc'] = roc_auc
                results['roc_curve'] = {'fpr': fpr.tolist(), 'tpr': tpr.tolist()}
        
        # 精确率 - 召回率曲线
        if y_pred_proba is not None:
            precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_pred_proba)
            avg_precision = average_precision_score(y_true, y_pred_proba)
            results['average_precision'] = avg_precision
            results['pr_curve'] = {
                'precision': precision_curve.tolist(),
                'recall': recall_curve.tolist()
            }
        
        self.analysis_results = results
        return results
    
    def analyze_factor_importance(self, model, feature_names: List[str]) -> Dict[str, Any]:
        """
        分析因子重要性
        
        Args:
            model: 模型对象
            feature_names: 特征名称列表
        
        Returns:
            因子重要性分析结果
        """
        if hasattr(model, 'get_feature_importance'):
            importance = model.get_feature_importance(feature_names)
        elif hasattr(model, 'model') and hasattr(model.model, 'feature_importances_'):
            importances = model.model.feature_importances_
            importance = dict(zip(feature_names, importances))
        else:
            print("[WARN] 模型不支持特征重要性分析")
            return {}
        
        # 排序
        importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))
        
        # 转换为 DataFrame
        df = pd.DataFrame({
            'feature': list(importance.keys()),
            'importance': list(importance.values())
        })
        df['cumulative_importance'] = df['importance'].cumsum()
        df['importance_pct'] = df['importance'] / df['importance'].sum() * 100
        
        analysis = {
            'importance_dict': importance,
            'importance_df': df,
            'top_10_features': df.head(10),
            'n_features': len(importance),
        }
        
        return analysis
    
    def analyze_prediction_distribution(self, y_pred: np.ndarray, 
                                       y_pred_proba: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        分析预测分布
        
        Args:
            y_pred: 预测标签
            y_pred_proba: 预测概率
        
        Returns:
            分布分析结果
        """
        # 预测标签分布
        unique, counts = np.unique(y_pred, return_counts=True)
        label_distribution = dict(zip(unique, counts))
        
        analysis = {
            'label_distribution': label_distribution,
            'label_counts': dict(zip(unique, counts)),
            'label_percentages': dict(zip(unique, (counts / len(y_pred) * 100).tolist())),
        }
        
        # 预测概率分布
        if y_pred_proba is not None:
            if len(y_pred_proba.shape) > 1 and y_pred_proba.shape[1] > 1:
                y_pred_proba = y_pred_proba[:, 1]
            
            analysis['probability_stats'] = {
                'mean': float(np.mean(y_pred_proba)),
                'std': float(np.std(y_pred_proba)),
                'min': float(np.min(y_pred_proba)),
                'max': float(np.max(y_pred_proba)),
                'median': float(np.median(y_pred_proba)),
                'percentile_25': float(np.percentile(y_pred_proba, 25)),
                'percentile_75': float(np.percentile(y_pred_proba, 75)),
            }
        
        return analysis
    
    def print_analysis_report(self) -> None:
        """打印分析报告"""
        if not self.analysis_results:
            print("没有分析结果")
            return
        
        print("=" * 80)
        print("预测结果分析报告")
        print("=" * 80)
        
        print("\n【基本指标】")
        for metric, value in self.analysis_results.items():
            if metric not in ['confusion_matrix', 'roc_curve', 'pr_curve', 'classification_report']:
                if isinstance(value, float):
                    print(f"  {metric}: {value:.4f}")
        
        if 'confusion_matrix' in self.analysis_results:
            print("\n【混淆矩阵】")
            print(self.analysis_results['confusion_matrix'])
        
        if 'classification_report' in self.analysis_results:
            print("\n【分类报告】")
            report_df = pd.DataFrame(self.analysis_results['classification_report']).transpose()
            if 'accuracy' in report_df.index:
                report_df = report_df.drop('accuracy')
            print(report_df.to_string())
        
        print("=" * 80)
    
    def save_analysis_results(self, output_path: Optional[str] = None) -> bool:
        """保存分析结果"""
        if output_path is None:
            output_path = global_config.RESULTS_PREDICTIONS_DIR / 'prediction_analysis.json'
        else:
            output_path = Path(output_path)
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            import json
            
            # 准备可序列化的结果
            serializable_results = {}
            for key, value in self.analysis_results.items():
                if isinstance(value, np.ndarray):
                    serializable_results[key] = value.tolist()
                elif isinstance(value, dict):
                    serializable_results[key] = value
                elif isinstance(value, float):
                    serializable_results[key] = value
                else:
                    serializable_results[key] = str(value)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(serializable_results, f, indent=2, ensure_ascii=False, default=str)
            
            print(f"[OK] 分析结果已保存：{output_path}")
            return True
        except Exception as e:
            print(f"[ERROR] 保存失败：{e}")
            return False


class ResultAnalyzerTool(BaseTool):
    """结果分析工具（供 LLM 调用）"""

    meta = ToolMeta(
        name="result_analyzer",
        version="2.1.0",
        category="output",
        description="分析模型预测结果，计算准确率、精确率、召回率、F1、AUC 等指标。在模型训练或预测后使用。",
        author="core",
    )

    def __init__(self, analyzer: Optional[ResultAnalyzer] = None):
        super().__init__()
        self.analyzer = analyzer or ResultAnalyzer()

    @property
    def parameters(self):
        return [
            ToolParameter(
                name="prediction_file",
                description="预测结果文件路径（CSV，需包含 true 和 pred 列）",
                type="string",
                required=True,
            ),
        ]

    def execute(self, **kwargs) -> ToolResult:
        import pandas as pd
        import numpy as np

        prediction_file = kwargs.get("prediction_file") or ""

        try:
            df = pd.read_csv(prediction_file)
            # 自动识别列名
            true_col = next((c for c in df.columns if 'true' in c.lower() or 'actual' in c.lower() or 'label' in c.lower()), df.columns[0])
            pred_col = next((c for c in df.columns if 'pred' in c.lower()), df.columns[1] if len(df.columns) > 1 else df.columns[0])

            y_true = df[true_col].values
            y_pred = df[pred_col].values

            results = self.analyzer.analyze_predictions(y_true, y_pred)

            return ToolResult(
                success=True,
                message=f"预测结果分析完成",
                data={
                    "accuracy": round(results.get("accuracy", 0), 4),
                    "precision": round(results.get("precision", 0), 4),
                    "recall": round(results.get("recall", 0), 4),
                    "f1": round(results.get("f1", 0), 4),
                    "roc_auc": round(results.get("roc_auc", 0), 4) if "roc_auc" in results else "N/A",
                },
            )
        except Exception as e:
            return ToolResult(
                success=False,
                message="",
                error=f"结果分析失败：{str(e)}",
            )
