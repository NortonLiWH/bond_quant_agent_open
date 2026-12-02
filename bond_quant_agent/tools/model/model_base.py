"""
模型基类
========
定义模型的标准接口和通用方法
"""

import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path
import pickle
import json
from datetime import datetime

from bond_quant_agent.core.config import global_config


class ModelBase(ABC):
    """模型基类 - 所有模型的父类"""
    
    def __init__(self, model_name: str, model_type: str = ''):
        """
        初始化模型
        
        Args:
            model_name: 模型名称
            model_type: 模型类型
        """
        self.model_name = model_name
        self.model_type = model_type
        self.model = None
        self.is_trained = False
        self.training_history: Dict[str, Any] = {}
        self.performance_metrics: Dict[str, float] = {}
    
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> None:
        """
        训练模型（抽象方法，子类必须实现）
        
        Args:
            X: 特征矩阵
            y: 目标向量
            **kwargs: 其他训练参数
        """
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测（抽象方法，子类必须实现）
        
        Args:
            X: 特征矩阵
        
        Returns:
            预测值
        """
        pass
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        评估模型性能
        
        Args:
            X: 特征矩阵
            y: 真实标签
        
        Returns:
            性能指标字典
        """
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
        
        y_pred = self.predict(X)
        y_pred_proba = self.predict_proba(X) if hasattr(self, 'predict_proba') else None
        
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y, y_pred, average='weighted', zero_division=0),
        }
        
        if y_pred_proba is not None:
            if len(y_pred_proba.shape) > 1 and y_pred_proba.shape[1] > 1:
                metrics['roc_auc'] = roc_auc_score(y, y_pred_proba[:, 1] if y_pred_proba.shape[1] == 2 else y_pred_proba)
            else:
                metrics['roc_auc'] = roc_auc_score(y, y_pred_proba)
        
        self.performance_metrics = metrics
        return metrics
    
    def save_model(self, model_path: Optional[str] = None) -> str:
        """
        保存模型
        
        Args:
            model_path: 保存路径
        
        Returns:
            保存的文件路径
        """
        if model_path is None:
            model_path = global_config.MODELS_TRAINED_DIR / f"{self.model_name}.pkl"
        else:
            model_path = Path(model_path)
        
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(model_path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'model_name': self.model_name,
                'model_type': self.model_type,
                'is_trained': self.is_trained,
                'performance_metrics': self.performance_metrics,
                'training_history': self.training_history
            }, f)
        
        print(f"[OK] 模型已保存：{model_path}")
        return str(model_path)
    
    def load_model(self, model_path: str) -> bool:
        """
        加载模型
        
        Args:
            model_path: 模型文件路径
        
        Returns:
            是否加载成功
        """
        try:
            with open(model_path, 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
                self.model_name = data['model_name']
                self.model_type = data['model_type']
                self.is_trained = data['is_trained']
                self.performance_metrics = data.get('performance_metrics', {})
                self.training_history = data.get('training_history', {})
            
            print(f"[OK] 模型已加载：{model_path}")
            return True
        except Exception as e:
            print(f"[ERROR] 加载模型失败：{e}")
            return False
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        return {
            'model_name': self.model_name,
            'model_type': self.model_type,
            'is_trained': self.is_trained,
            'performance_metrics': self.performance_metrics,
            'training_time': self.training_history.get('training_time'),
            'training_date': self.training_history.get('training_date'),
        }
    
    def print_performance(self) -> None:
        """打印模型性能"""
        print("=" * 80)
        print(f"模型性能报告 - {self.model_name}")
        print("=" * 80)
        
        for metric, value in self.performance_metrics.items():
            if value is not None:
                print(f"{metric}: {value:.4f}")
        
        print("=" * 80)
