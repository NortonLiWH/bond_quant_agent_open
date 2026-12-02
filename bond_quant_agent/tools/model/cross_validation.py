"""
交叉验证
========
提供交叉验证功能
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple, Callable
from pathlib import Path
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# 允许的评估指标（与调优工具 / 冠军选优 selection_metric 口径一致）
_SCORING_CHOICES = ("accuracy", "precision", "recall", "f1", "roc_auc")


class CrossValidation:
    """交叉验证类"""
    
    def __init__(self, n_splits: int = 5, cv_type: str = 'timeseries', 
                 shuffle: bool = True, random_state: int = 42):
        """
        初始化交叉验证
        
        Args:
            n_splits: 折数
            cv_type: 交叉验证类型 ('kfold', 'stratified', 'timeseries')，默认 'timeseries'
            shuffle: 是否打乱
            random_state: 随机种子
        """
        self.n_splits = n_splits
        self.cv_type = cv_type
        self.shuffle = shuffle
        self.random_state = random_state
        
        # 创建交叉验证器
        if cv_type == 'kfold':
            self.cv = KFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
        elif cv_type == 'stratified':
            self.cv = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
        elif cv_type == 'timeseries':
            self.cv = TimeSeriesSplit(n_splits=n_splits)
        else:
            raise ValueError(f"不支持的交叉验证类型：{cv_type}")
    
    def run_cv(self, model, X: np.ndarray, y: np.ndarray, 
               fit_func: Callable = None,
               predict_func: Callable = None,
               scoring: str = 'accuracy') -> Dict[str, Any]:
        """
        执行交叉验证
        
        Args:
            model: 模型对象
            X: 特征矩阵
            y: 目标向量
            fit_func: 训练函数
            predict_func: 预测函数
            scoring: 评估指标
        
        Returns:
            交叉验证结果
        """
        # 未知指标直接报错，禁止静默回退 accuracy
        # （否则会出现「实际按 accuracy 排名、对外却声称用了别的指标」的错误结论）
        if scoring not in _SCORING_CHOICES:
            raise ValueError(
                f"不支持的评估指标：{scoring}，可选 " + " / ".join(_SCORING_CHOICES)
            )

        scores = []
        fold_results = []
        
        for fold, (train_idx, val_idx) in enumerate(self.cv.split(X, y), 1):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # 训练模型
            if fit_func:
                fit_func(X_train, y_train)
            else:
                model.fit(X_train, y_train)
            
            # 预测
            if predict_func:
                y_pred = predict_func(X_val)
            else:
                y_pred = model.predict(X_val)
            
            # 评估
            if scoring == 'accuracy':
                score = accuracy_score(y_val, y_pred)
            elif scoring == 'precision':
                score = precision_score(y_val, y_pred, average='weighted', zero_division=0)
            elif scoring == 'recall':
                score = recall_score(y_val, y_pred, average='weighted', zero_division=0)
            elif scoring == 'f1':
                score = f1_score(y_val, y_pred, average='weighted', zero_division=0)
            elif scoring == 'roc_auc':
                # 模型无概率输出（无 predict_proba）时无法算 roc_auc：
                # 安全网回退 accuracy（调用方 search_hyperparams 节点已按同一语义提前回退并告警）
                if hasattr(model, 'predict_proba'):
                    y_pred_proba = model.predict_proba(X_val)[:, 1]
                    score = roc_auc_score(y_val, y_pred_proba)
                else:
                    score = accuracy_score(y_val, y_pred)
            
            scores.append(score)
            fold_results.append({
                'fold': fold,
                'score': score,
                'train_size': len(train_idx),
                'val_size': len(val_idx),
            })
            
            print(f"[INFO] Fold {fold}: {scoring} = {score:.4f}")
        
        # 汇总结果
        cv_results = {
            'cv_type': self.cv_type,
            'n_splits': self.n_splits,
            'scoring': scoring,
            'mean_score': float(np.mean(scores)),
            'std_score': float(np.std(scores)),
            'min_score': float(np.min(scores)),
            'max_score': float(np.max(scores)),
            'scores': scores,
            'fold_results': fold_results,
        }
        
        print(f"\n[OK] 交叉验证完成")
        print(f"  平均 {scoring}: {cv_results['mean_score']:.4f} (+/- {cv_results['std_score']:.4f})")
        
        return cv_results
    
    def run_cv_with_params(self, model_class, X: np.ndarray, y: np.ndarray,
                          param_grid: Dict[str, List[Any]],
                          scoring: str = 'accuracy') -> Dict[str, Any]:
        """
        带参数搜索的交叉验证
        
        Args:
            model_class: 模型类
            X: 特征矩阵
            y: 目标向量
            param_grid: 参数网格
            scoring: 评估指标
        
        Returns:
            最佳参数和交叉验证结果
        """
        best_score = -float('inf')
        best_params = {}
        all_results = []
        
        # 简单的网格搜索
        from itertools import product
        
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        
        for param_combination in product(*param_values):
            params = dict(zip(param_names, param_combination))
            
            # 创建模型
            model = model_class(**params)
            
            # 运行交叉验证
            try:
                cv_result = self.run_cv(model, X, y, scoring=scoring)
                
                result_summary = {
                    'params': params,
                    'mean_score': cv_result['mean_score'],
                    'std_score': cv_result['std_score'],
                }
                all_results.append(result_summary)
                
                if cv_result['mean_score'] > best_score:
                    best_score = cv_result['mean_score']
                    best_params = params
                    
            except Exception as e:
                print(f"[WARN] 参数组合 {params} 失败：{e}")
                continue
        
        # 汇总结果
        final_result = {
            'best_params': best_params,
            'best_score': best_score,
            'all_results': sorted(all_results, key=lambda x: x['mean_score'], reverse=True),
            'n_combinations': len(all_results),
        }
        
        print(f"\n[OK] 参数搜索完成")
        print(f"  最佳参数：{best_params}")
        print(f"  最佳分数：{best_score:.4f}")
        
        return final_result
