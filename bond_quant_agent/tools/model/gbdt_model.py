"""
GBDT 模型
========
基于梯度提升树的分类模型
"""

import pandas as pd
import numpy as np
import pickle
from typing import Dict, Any, Optional
from pathlib import Path
from datetime import datetime
# 使用绝对导入
from .model_base import ModelBase
from bond_quant_agent.core.config import global_config
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler


class GBDTModel(ModelBase):
    """GBDT 模型类"""
    
    def __init__(self, model_name: str = 'gbdt', **kwargs):
        """
        初始化 GBDT 模型
        
        Args:
            model_name: 模型名称
            **kwargs: GBDT 超参数
        """
        super().__init__(model_name=model_name, model_type='GradientBoostingClassifier')
        
        # 默认超参数
        self.params = {
            'n_estimators': kwargs.get('n_estimators', 100),
            'max_depth': kwargs.get('max_depth', 3),
            'learning_rate': kwargs.get('learning_rate', 0.1),
            'min_samples_split': kwargs.get('min_samples_split', 2),
            'min_samples_leaf': kwargs.get('min_samples_leaf', 1),
            'subsample': kwargs.get('subsample', 1.0),
            'random_state': kwargs.get('random_state', 42),
        }
        
        # 初始化模型
        self.model = GradientBoostingClassifier(**self.params)
        self.scaler = StandardScaler()
    
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> None:
        """
        训练 GBDT 模型
        
        Args:
            X: 特征矩阵
            y: 目标向量
            **kwargs: 其他训练参数
        """
        print(f"[INFO] 开始训练 GBDT 模型...")
        print(f"  样本数：{X.shape[0]}, 特征数：{X.shape[1]}")
        print(f"  超参数：{self.params}")
        
        start_time = datetime.now()
        
        # 标准化特征
        X_scaled = self.scaler.fit_transform(X)
        
        # 训练模型
        self.model.fit(X_scaled, y)
        
        end_time = datetime.now()
        training_time = (end_time - start_time).total_seconds()
        
        self.is_trained = True
        self.training_history = {
            'training_time': training_time,
            'training_date': start_time.isoformat(),
            'n_samples': X.shape[0],
            'n_features': X.shape[1],
            'params': self.params,
        }
        
        print(f"[OK] GBDT 模型训练完成 (耗时：{training_time:.2f}s)")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测
        
        Args:
            X: 特征矩阵
        
        Returns:
            预测标签
        """
        if not self.is_trained:
            raise ValueError("模型未训练，请先调用 fit() 方法")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        预测概率
        
        Args:
            X: 特征矩阵
        
        Returns:
            预测概率
        """
        if not self.is_trained:
            raise ValueError("模型未训练，请先调用 fit() 方法")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)
    
    def get_feature_importance(self, feature_names: Optional[list] = None) -> Dict[str, float]:
        """
        获取特征重要性
        
        Args:
            feature_names: 特征名称列表
        
        Returns:
            特征重要性字典
        """
        if not self.is_trained:
            raise ValueError("模型未训练")
        
        importances = self.model.feature_importances_
        
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(len(importances))]
        
        feature_importance = dict(zip(feature_names, importances))
        
        # 按重要性排序
        feature_importance = dict(
            sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        )
        
        return feature_importance
    
    def save_model(self, model_path: Optional[str] = None) -> str:
        """
        保存 GBDT 模型（包括 scaler）
        
        Args:
            model_path: 保存路径
        
        Returns:
            保存的文件路径
        """
        if model_path is None:
            model_path = Path(global_config.MODELS_TRAINED_DIR) / f"{self.model_name}.pkl"
        else:
            model_path = Path(model_path)
        
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(model_path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'model_name': self.model_name,
                'model_type': self.model_type,
                'is_trained': self.is_trained,
                'performance_metrics': self.performance_metrics,
                'training_history': self.training_history,
                'params': self.params
            }, f)
        
        print(f"[OK] 模型已保存：{model_path}")
        return str(model_path)
    
    def load_model(self, model_path: str) -> bool:
        """
        加载 GBDT 模型（包括 scaler）
        
        Args:
            model_path: 模型文件路径
        
        Returns:
            是否加载成功
        """
        try:
            with open(model_path, 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
                self.scaler = data['scaler']
                self.model_name = data['model_name']
                self.model_type = data['model_type']
                self.is_trained = data['is_trained']
                self.performance_metrics = data.get('performance_metrics', {})
                self.training_history = data.get('training_history', {})
                self.params = data.get('params', self.params)
            
            print(f"[OK] 模型已加载：{model_path}")
            return True
        except Exception as e:
            print(f"[ERROR] 加载模型失败：{e}")
            return False
