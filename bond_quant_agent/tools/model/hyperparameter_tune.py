"""
超参数调优
==========
提供网格搜索和随机搜索等超参数优化方法
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Callable, Tuple
from pathlib import Path
from datetime import datetime
import json
from itertools import product
import random

from bond_quant_agent.core.config import global_config


class HyperparameterTune:
    """超参数调优类"""
    
    def __init__(self, cv_n_splits: int = 5, scoring: str = 'accuracy'):
        """
        初始化超参数调优
        
        Args:
            cv_n_splits: 交叉验证折数
            scoring: 评估指标
        """
        self.cv_n_splits = cv_n_splits
        self.scoring = scoring
        self.search_history: List[Dict[str, Any]] = []
        self.best_params: Dict[str, Any] = {}
        self.best_score: float = -float('inf')
    
    def grid_search(self, model_class, X: np.ndarray, y: np.ndarray,
                   param_grid: Dict[str, List[Any]],
                   cv_results: bool = True) -> Dict[str, Any]:
        """
        网格搜索
        
        Args:
            model_class: 模型类
            X: 特征矩阵
            y: 目标向量
            param_grid: 参数网格
            cv_results: 是否返回交叉验证结果
        
        Returns:
            搜索结果
        """
        from sklearn.model_selection import cross_val_score
        
        print("=" * 80)
        print("网格搜索 - 超参数优化")
        print("=" * 80)
        print(f"参数网格：{param_grid}")
        print(f"交叉验证折数：{self.cv_n_splits}")
        print(f"评估指标：{self.scoring}")
        
        start_time = datetime.now()
        
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        
        all_results = []
        total_combinations = 1
        for values in param_values:
            total_combinations *= len(values)
        
        print(f"\n总参数组合数：{total_combinations}")
        print("-" * 80)
        
        for idx, param_combination in enumerate(product(*param_values), 1):
            params = dict(zip(param_names, param_combination))
            
            try:
                # 创建模型
                model = model_class(**params)
                
                # 交叉验证
                if cv_results:
                    from .cross_validation import CrossValidation
                    cv = CrossValidation(n_splits=self.cv_n_splits, cv_type='timeseries')
                    cv_result = cv.run_cv(model, X, y, scoring=self.scoring)
                    mean_score = cv_result['mean_score']
                    std_score = cv_result['std_score']
                else:
                    model.fit(X, y)
                    if hasattr(model, 'performance_metrics'):
                        mean_score = model.performance_metrics.get(self.scoring, 0)
                        std_score = 0
                    else:
                        mean_score = 0
                        std_score = 0
                
                result = {
                    'params': params,
                    'mean_score': mean_score,
                    'std_score': std_score,
                    'rank': None,
                }
                all_results.append(result)
                self.search_history.append(result)
                
                print(f"[{idx}/{total_combinations}] {params} -> {mean_score:.4f} (+/- {std_score:.4f})")
                
                # 更新最佳参数
                if mean_score > self.best_score:
                    self.best_score = mean_score
                    self.best_params = params
                    
            except Exception as e:
                print(f"[WARN] 参数组合 {params} 失败：{e}")
                continue
        
        # 排序并设置排名
        all_results.sort(key=lambda x: x['mean_score'], reverse=True)
        for rank, result in enumerate(all_results, 1):
            result['rank'] = rank
        
        end_time = datetime.now()
        total_time = (end_time - start_time).total_seconds()
        
        # 汇总结果
        search_result = {
            'search_type': 'grid_search',
            'best_params': self.best_params,
            'best_score': self.best_score,
            'all_results': all_results,
            'n_combinations': len(all_results),
            'total_time': total_time,
            'timestamp': start_time.isoformat(),
        }
        
        print("\n" + "=" * 80)
        print("网格搜索完成")
        print(f"最佳参数：{self.best_params}")
        print(f"最佳分数：{self.best_score:.4f}")
        print(f"总耗时：{total_time:.2f}s")
        print("=" * 80)
        
        return search_result
    
    def random_search(self, model_class, X: np.ndarray, y: np.ndarray,
                     param_distributions: Dict[str, List[Any]],
                     n_iter: int = 10,
                     cv_results: bool = True) -> Dict[str, Any]:
        """
        随机搜索
        
        Args:
            model_class: 模型类
            X: 特征矩阵
            y: 目标向量
            param_distributions: 参数分布
            n_iter: 迭代次数
            cv_results: 是否返回交叉验证结果
        
        Returns:
            搜索结果
        """
        from sklearn.model_selection import cross_val_score
        
        print("=" * 80)
        print("随机搜索 - 超参数优化")
        print("=" * 80)
        print(f"参数分布：{param_distributions}")
        print(f"迭代次数：{n_iter}")
        print(f"交叉验证折数：{self.cv_n_splits}")
        
        start_time = datetime.now()
        
        all_results = []
        param_names = list(param_distributions.keys())
        
        print("-" * 80)
        
        for idx in range(1, n_iter + 1):
            # 随机采样参数
            params = {}
            for param_name in param_names:
                values = param_distributions[param_name]
                params[param_name] = random.choice(values)
            
            try:
                # 创建模型
                model = model_class(**params)
                
                # 交叉验证
                if cv_results:
                    from .cross_validation import CrossValidation
                    cv = CrossValidation(n_splits=self.cv_n_splits, cv_type='timeseries')
                    cv_result = cv.run_cv(model, X, y, scoring=self.scoring)
                    mean_score = cv_result['mean_score']
                    std_score = cv_result['std_score']
                else:
                    model.fit(X, y)
                    if hasattr(model, 'performance_metrics'):
                        mean_score = model.performance_metrics.get(self.scoring, 0)
                        std_score = 0
                    else:
                        mean_score = 0
                        std_score = 0
                
                result = {
                    'params': params,
                    'mean_score': mean_score,
                    'std_score': std_score,
                    'iteration': idx,
                }
                all_results.append(result)
                self.search_history.append(result)
                
                print(f"[{idx}/{n_iter}] {params} -> {mean_score:.4f} (+/- {std_score:.4f})")
                
                # 更新最佳参数
                if mean_score > self.best_score:
                    self.best_score = mean_score
                    self.best_params = params
                    
            except Exception as e:
                print(f"[WARN] 参数组合 {params} 失败：{e}")
                continue
        
        # 排序
        all_results.sort(key=lambda x: x['mean_score'], reverse=True)
        
        end_time = datetime.now()
        total_time = (end_time - start_time).total_seconds()
        
        # 汇总结果
        search_result = {
            'search_type': 'random_search',
            'best_params': self.best_params,
            'best_score': self.best_score,
            'all_results': all_results,
            'n_iterations': len(all_results),
            'total_time': total_time,
            'timestamp': start_time.isoformat(),
        }
        
        print("\n" + "=" * 80)
        print("随机搜索完成")
        print(f"最佳参数：{self.best_params}")
        print(f"最佳分数：{self.best_score:.4f}")
        print(f"总耗时：{total_time:.2f}s")
        print("=" * 80)
        
        return search_result
    
    def save_results(self, output_path: Optional[str] = None) -> bool:
        """保存搜索结果"""
        if output_path is None:
            output_path = global_config.MODELS_CONFIGS_DIR / 'hyperparameter_search_results.json'
        else:
            output_path = Path(output_path)
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            results = {
                'best_params': self.best_params,
                'best_score': self.best_score,
                'search_history': self.search_history,
            }
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False, default=str)
            
            print(f"[OK] 搜索结果已保存：{output_path}")
            return True
        except Exception as e:
            print(f"[ERROR] 保存失败：{e}")
            return False
    
    def get_best_params(self) -> Dict[str, Any]:
        """获取最佳参数"""
        return self.best_params
    
    def print_search_summary(self) -> None:
        """打印搜索摘要"""
        print("=" * 80)
        print("超参数搜索摘要")
        print("=" * 80)
        print(f"搜索次数：{len(self.search_history)}")
        print(f"最佳参数：{self.best_params}")
        print(f"最佳分数：{self.best_score:.4f}")
        print("=" * 80)
