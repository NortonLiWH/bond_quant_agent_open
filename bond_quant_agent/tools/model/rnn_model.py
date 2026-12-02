"""
RNN 模型
========
基于循环神经网络（PyTorch LSTM）的时序分类模型。

设计要点（严格对齐 ModelBase 接口契约）：
- 序列构造：连续 window_size 行特征 → 预测该窗口**末行**的标签（不使用未来信息）
- 长度契约：predict / predict_proba 返回长度严格等于 len(X)，
  前 window_size-1 行用首个有效预测值补齐（下游 evaluate 逐行对齐）
- predict_proba 返回 (n, 2)，正类（标签 1）概率在第 1 列（sklearn 约定）
- 用 torch.manual_seed 固定随机种子，结果可复现
- 网络与 scaler 均为可 pickle 的普通对象，无 lambda / 闭包
"""

import pandas as pd
import numpy as np
import pickle
from typing import Dict, Any, Optional, Tuple
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler

from bond_quant_agent.core.config import global_config
# 使用绝对导入
from .model_base import ModelBase


class _LSTMClassifier(nn.Module):
    """轻量时序分类网络：LSTM 编码 + 全连接 2 类输出

    取窗口末步的隐状态做分类，输入形状 (batch, seq_len, input_size)。
    """

    def __init__(self, input_size: int, hidden_size: int,
                 num_layers: int, dropout: float, num_classes: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            # 单层时 LSTM 不支持 dropout，置 0 避免告警
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向：返回 (batch, num_classes) 的 logits"""
        out, _ = self.lstm(x)          # (batch, seq_len, hidden)
        last = out[:, -1, :]           # 窗口末行隐状态
        return self.fc(last)           # (batch, 2)


class RNNModel(ModelBase):
    """RNN 模型类（PyTorch LSTM，包装为 ModelBase 接口）"""

    def __init__(self, model_name: str = 'rnn',
                 window_size: int = 5,
                 hidden_size: int = 32,
                 num_layers: int = 1,
                 **kwargs):
        """
        初始化 RNN 模型

        Args:
            model_name: 模型名称
            window_size: 时间窗口大小（连续多少行特征构成一个序列样本）
            hidden_size: LSTM 隐藏层维度
            num_layers: LSTM 层数
            **kwargs: 其他训练超参（learning_rate / batch_size / epochs /
                      dropout / random_state），可被 fit(**kwargs) 覆盖
        """
        super().__init__(model_name=model_name, model_type='RNN-LSTM')

        self.window_size = int(window_size)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)

        self.params = {
            'window_size': self.window_size,
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'learning_rate': kwargs.get('learning_rate', 0.01),
            'batch_size': kwargs.get('batch_size', 64),
            'epochs': kwargs.get('epochs', 30),
            'dropout': kwargs.get('dropout', 0.2),
            'random_state': kwargs.get('random_state', 42),
        }

        # 网络（在 fit 中构建，每次训练重置）与特征标准化器
        self.model: Optional[nn.Module] = None
        self.scaler = StandardScaler()
        self.history: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 序列构造
    # ------------------------------------------------------------------
    def prepare_sequences(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        准备时序数据：连续 window_size 行特征 → 该窗口末行标签

        样本定义：窗口 [t-window_size+1, t] → 标签 y[t]，**不使用未来行**。
        输出样本数为 len(X) - window_size + 1（覆盖第 window_size-1 ~ 末行）。

        Args:
            X: 特征矩阵 (n, n_features)
            y: 目标向量 (n,)

        Returns:
            (时序特征 (n-ws+1, ws, n_features), 目标值 (n-ws+1,))
        """
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(np.int64).ravel()
        n = len(X)
        ws = self.window_size

        if n < ws:
            # 样本不足一个窗口：整段作为一个序列，用末行标签
            return X.reshape(n, 1, X.shape[1]), np.array([y[-1]], dtype=np.int64)

        # 第 i 个窗口 = X[i : i+ws]，对应标签 = y[i+ws-1]（窗口末行）
        X_seq = np.stack([X[i:i + ws] for i in range(n - ws + 1)])
        y_seq = y[ws - 1:]
        return X_seq, y_seq

    def _make_windows(self, X: np.ndarray) -> np.ndarray:
        """把逐行数据切成预测用窗口，返回 (n-ws+1, ws, n_features)

        第 t 行（t >= ws-1）的窗口 = X[t-ws+1 : t+1]；
        样本不足一个窗口时前补首行凑满（保证后续长度契约不崩）。
        """
        X = np.asarray(X, dtype=np.float32)
        n = len(X)
        ws = self.window_size

        if n == 0:
            return np.empty((0, ws, X.shape[1] if X.ndim == 2 else 0), dtype=np.float32)

        if n < ws:
            pad = np.repeat(X[:1], ws - n, axis=0)
            X = np.concatenate([pad, X], axis=0)
            n = ws

        return np.stack([X[i:i + ws] for i in range(n - ws + 1)])

    # ------------------------------------------------------------------
    # 训练
    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> None:
        """
        训练 RNN 模型（PyTorch LSTM，二分类交叉熵）

        Args:
            X: 特征矩阵 (n, n_features)
            y: 目标向量 (n,)，取值 0/1
            **kwargs: 覆盖超参（window_size/hidden_size/num_layers/
                      learning_rate/batch_size/epochs/dropout/random_state）
        """
        # 允许 fit 时覆盖超参（构造参数与 fit 参数双通道）
        for key in ('window_size', 'hidden_size', 'num_layers', 'learning_rate',
                    'batch_size', 'epochs', 'dropout', 'random_state'):
            if kwargs.get(key) is not None:
                self.params[key] = kwargs[key]
        self.window_size = int(self.params['window_size'])
        self.hidden_size = int(self.params['hidden_size'])
        self.num_layers = int(self.params['num_layers'])
        learning_rate = float(self.params['learning_rate'])
        batch_size = int(self.params['batch_size'])
        epochs = int(self.params['epochs'])
        dropout = float(self.params['dropout'])
        seed = int(self.params['random_state'])

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(np.int64).ravel()

        # 标签校验（本模型仅支持二分类 0/1）
        classes = np.unique(y)
        if not np.all(np.isin(classes, [0, 1])):
            raise ValueError(f"RNNModel 仅支持二分类标签 0/1，实际标签：{classes}")

        print(f"[INFO] 开始训练 RNN 模型...")
        print(f"  样本数：{X.shape[0]}, 特征数：{X.shape[1]}")
        print(f"  超参数：{self.params}")

        start_time = datetime.now()

        # 固定随机种子，保证结果可复现
        torch.manual_seed(seed)
        np.random.seed(seed)

        # 标准化特征（与工作流准备层缩放叠加亦无害：标准化幂等）
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X).astype(np.float32)

        # 构造时序样本
        X_seq, y_seq = self.prepare_sequences(X_scaled, y)
        print(f"[INFO] 时序数据形状：X={X_seq.shape}, y={y_seq.shape}")

        # 构建网络
        input_size = X_seq.shape[2]
        self.model = _LSTMClassifier(input_size, self.hidden_size,
                                     self.num_layers, dropout)

        dataset = TensorDataset(
            torch.from_numpy(X_seq),
            torch.from_numpy(y_seq),
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

        losses = []
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(xb)
            epoch_loss = total_loss / len(dataset)
            losses.append(epoch_loss)

        self.model.eval()

        end_time = datetime.now()
        training_time = (end_time - start_time).total_seconds()

        self.is_trained = True
        self.history = {
            'loss': losses,
            'final_loss': losses[-1] if losses else None,
        }
        self.training_history = {
            'training_time': training_time,
            'training_date': start_time.isoformat(),
            'n_samples': int(X_seq.shape[0]),
            'n_features': int(input_size),
            'window_size': self.window_size,
            'params': dict(self.params),
            'final_loss': self.history['final_loss'],
        }

        print(f"[OK] RNN 模型训练完成 (耗时：{training_time:.2f}s, "
              f"最终 loss={self.history['final_loss']:.4f})")

    # ------------------------------------------------------------------
    # 预测
    # ------------------------------------------------------------------
    def _predict_proba_per_row(self, X: np.ndarray) -> np.ndarray:
        """逐行概率预测，返回 (len(X), 2)，正类在列 1

        窗口化会少前 window_size-1 行，用首个有效预测值复制补齐，
        严格保证输出行数 == len(X)。
        """
        X = np.asarray(X, dtype=np.float32)
        n = len(X)
        if n == 0:
            return np.empty((0, 2), dtype=np.float64)

        X_scaled = self.scaler.transform(X).astype(np.float32)
        windows = self._make_windows(X_scaled)  # (n-ws+1, ws, F)

        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.from_numpy(windows))
            proba_valid = torch.softmax(logits, dim=1).cpu().numpy()  # (n-ws+1, 2)

        # 前 window_size-1 行用首个有效预测值补齐
        pad_len = n - proba_valid.shape[0]
        if pad_len > 0:
            proba = np.vstack([np.repeat(proba_valid[:1], pad_len, axis=0), proba_valid])
        else:
            proba = proba_valid
        return proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测标签（长度 = len(X)）

        Args:
            X: 特征矩阵

        Returns:
            预测标签 0/1，形状 (len(X),)
        """
        if not self.is_trained:
            raise ValueError("模型未训练，请先调用 fit() 方法")

        proba = self._predict_proba_per_row(X)
        return np.argmax(proba, axis=1).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        预测概率（长度 = len(X)，形状 (n, 2)，正类概率在列 1）

        Args:
            X: 特征矩阵

        Returns:
            预测概率 (n, 2)
        """
        if not self.is_trained:
            raise ValueError("模型未训练，请先调用 fit() 方法")

        return self._predict_proba_per_row(X)

    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        info = super().get_model_info()
        info['window_size'] = self.window_size
        info['hidden_size'] = self.hidden_size
        return info

    # ------------------------------------------------------------------
    # 持久化（含 scaler 与 params，自包含可复现）
    # ------------------------------------------------------------------
    def save_model(self, model_path: Optional[str] = None) -> str:
        """保存 RNN 模型（网络 + scaler + 超参）"""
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
                'params': self.params,
            }, f)

        print(f"[OK] 模型已保存：{model_path}")
        return str(model_path)

    def load_model(self, model_path: str) -> bool:
        """加载 RNN 模型（网络 + scaler + 超参）"""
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
                self.window_size = int(self.params.get('window_size', self.window_size))
                self.hidden_size = int(self.params.get('hidden_size', self.hidden_size))
                self.num_layers = int(self.params.get('num_layers', self.num_layers))

            print(f"[OK] 模型已加载：{model_path}")
            return True
        except Exception as e:
            print(f"[ERROR] 加载模型失败：{e}")
            return False