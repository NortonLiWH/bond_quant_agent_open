"""
债券策略模块
============
实现债券交易策略
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path
from datetime import datetime

from bond_quant_agent.core.utils import calculate_returns, calculate_sharpe_ratio, calculate_max_drawdown
from bond_quant_agent.tools.base import BaseTool, ToolMeta, ToolParameter, ToolResult


class BondStrategy:
    """债券交易策略类"""
    
    def __init__(self, initial_capital: float = 1000000, 
                 transaction_cost: float = 0.0001):
        """
        初始化策略
        
        Args:
            initial_capital: 初始资金
            transaction_cost: 交易成本
        """
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.positions = None
        self.portfolio_value = None
        self.trades = []
    
    def generate_signals(self, data: pd.DataFrame, 
                        model_predictions: Optional[np.ndarray] = None) -> pd.Series:
        """
        生成交易信号
        
        Args:
            data: 包含价格和其他数据的 DataFrame
            model_predictions: 模型预测结果
        
        Returns:
            交易信号 Series (1: 做多，-1: 做空，0: 平仓)
        """
        signals = pd.Series(0, index=data.index)
        
        # 如果有模型预测，使用模型预测生成信号
        if model_predictions is not None:
            signals[model_predictions == 1] = 1
            signals[model_predictions == 0] = -1
        
        return signals
    
    def backtest(self, data: pd.DataFrame, 
                signals: pd.Series,
                prices: Optional[pd.Series] = None) -> Dict[str, Any]:
        """
        回测策略
        
        Args:
            data: 数据 DataFrame
            signals: 交易信号
            prices: 价格序列
        
        Returns:
            回测结果
        """
        if prices is None:
            prices = data.get('close', data.iloc[:, 0])
        
        # 初始化
        capital = self.initial_capital
        position = 0
        portfolio_values = []
        trades = []
        
        for i in range(len(signals)):
            signal = signals.iloc[i]
            price = prices.iloc[i]
            
            # 根据信号调整仓位
            if signal == 1 and position <= 0:
                # 开多仓
                if position < 0:
                    # 平空仓
                    capital += abs(position) * price * (1 - self.transaction_cost)
                    position = 0
                    trades.append({
                        'date': prices.index[i],
                        'type': 'cover_short',
                        'price': price,
                    })
                
                # 开多仓
                position = capital / price * (1 - self.transaction_cost)
                capital = 0
                trades.append({
                    'date': prices.index[i],
                    'type': 'open_long',
                    'price': price,
                })
            
            elif signal == -1 and position >= 0:
                # 开空仓
                if position > 0:
                    # 平多仓
                    capital += position * price * (1 - self.transaction_cost)
                    position = 0
                    trades.append({
                        'date': prices.index[i],
                        'type': 'close_long',
                        'price': price,
                    })
                
                # 开空仓
                position = -capital / price * (1 - self.transaction_cost)
                capital = 0
                trades.append({
                    'date': prices.index[i],
                    'type': 'open_short',
                    'price': price,
                })
            
            # 计算组合价值
            portfolio_value = capital + position * price
            portfolio_values.append(portfolio_value)
        
        # 转换为 Series
        self.portfolio_value = pd.Series(portfolio_values, index=prices.index)
        self.trades = trades
        
        # 计算绩效指标
        returns = calculate_returns(self.portfolio_value)
        
        results = {
            'portfolio_value': self.portfolio_value,
            'total_return': (self.portfolio_value.iloc[-1] / self.initial_capital - 1),
            'sharpe_ratio': calculate_sharpe_ratio(returns),
            'max_drawdown': calculate_max_drawdown(self.portfolio_value),
            'n_trades': len(trades),
            'trades': trades,
        }
        
        return results
    
    def run(self, data: pd.DataFrame, 
           model_predictions: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        运行策略
        
        Args:
            data: 数据 DataFrame
            model_predictions: 模型预测结果
        
        Returns:
            策略结果
        """
        # 生成信号
        signals = self.generate_signals(data, model_predictions)
        
        # 回测
        results = self.backtest(data, signals)
        
        return results
    
    def print_results(self, results: Dict[str, Any]) -> None:
        """打印策略结果"""
        print("=" * 80)
        print("债券策略回测结果")
        print("=" * 80)
        print(f"初始资金：{self.initial_capital:,.2f}")
        print(f"最终资金：{results['portfolio_value'].iloc[-1]:,.2f}")
        print(f"总收益率：{results['total_return']:.2%}")
        print(f"夏普比率：{results['sharpe_ratio']:.2f}")
        print(f"最大回撤：{results['max_drawdown']:.2%}")
        print(f"交易次数：{results['n_trades']}")
        print("=" * 80)


class BondStrategyTool(BaseTool):
    """债券策略回测工具（供 LLM 调用）"""

    meta = ToolMeta(
        name="bond_strategy",
        version="2.1.0",
        category="backtest",
        description="运行债券交易策略回测，根据模型预测信号生成交易决策，计算总收益率、夏普比率、最大回撤等指标。",
        author="core",
    )

    def __init__(self, strategy: Optional[BondStrategy] = None):
        super().__init__()
        self.strategy = strategy or BondStrategy()

    @property
    def parameters(self):
        return [
            ToolParameter(
                name="data_file",
                description="回测数据文件路径（CSV，需包含价格列）",
                type="string",
                required=True,
            ),
            ToolParameter(
                name="prediction_file",
                description="模型预测文件路径（CSV，包含预测信号列）",
                type="string",
                required=False,
            ),
            ToolParameter(
                name="price_column",
                description="价格列名",
                type="string",
                required=False,
            ),
            ToolParameter(
                name="initial_capital",
                description="初始资金（默认 1000000）",
                type="number",
                required=False,
            ),
        ]

    def execute(self, **kwargs) -> ToolResult:
        import pandas as pd
        import numpy as np

        data_file = kwargs.get("data_file") or ""
        prediction_file = kwargs.get("prediction_file") or ""
        price_column = kwargs.get("price_column", None)
        initial_capital = float(kwargs.get("initial_capital") or 1000000)

        try:
            self.strategy = BondStrategy(initial_capital=initial_capital)
            data = pd.read_csv(data_file, index_col=0, parse_dates=True)

            # 加载预测
            predictions = None
            if prediction_file:
                pred_df = pd.read_csv(prediction_file)
                pred_col = next((c for c in pred_df.columns if 'pred' in c.lower()), pred_df.columns[0])
                predictions = pred_df[pred_col].values

            # 运行策略
            results = self.strategy.run(data, model_predictions=predictions)

            return ToolResult(
                success=True,
                message=f"策略回测完成：初始 {initial_capital:,.0f} → 最终 {results['portfolio_value'].iloc[-1]:,.0f}",
                data={
                    "initial_capital": initial_capital,
                    "final_value": round(results["portfolio_value"].iloc[-1], 2),
                    "total_return": round(results["total_return"] * 100, 2),
                    "sharpe_ratio": round(results["sharpe_ratio"], 4),
                    "max_drawdown": round(results["max_drawdown"] * 100, 2),
                    "n_trades": results["n_trades"],
                },
            )
        except Exception as e:
            return ToolResult(
                success=False,
                message="",
                error=f"策略回测失败：{str(e)}",
            )
