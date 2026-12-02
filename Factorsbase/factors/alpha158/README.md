# Alpha158 因子子库 — 架构与使用说明

## 概述

Alpha158 是 Qlib 官方提供的经典量化因子集，共 **158 个因子**（VWAP0 因缺 `money` 字段跳过，本库实装 **157 个**）。作为独立子库（`library='alpha158'`）与原生因子库（`library='native'`）共享同一 `FactorRegistry`，通过 `FactorMeta.library` 字段 + `alpha158_` 命名前缀实现**双库分离索引**。

**架构定位**：Alpha158 是"外国菜"，原生库是"本国菜"——两库独立开发、独立索引，LLM 通过 `library` 字段感知双库存在。

---

## 目录结构

```
alpha158/
├── __init__.py          # 子库说明（自动发现入口）
├── expr_factors.py      # 声明式轨道（132 个因子）
├── regression.py        # 类封装轨道：滚动线性回归（15 个因子）
├── extreme_time.py      # 类封装轨道：滚动极值位置（10 个因子）
└── README.md            # 本文件
```

依赖的外部文件：

| 文件                        | 作用                                                   |
| --------------------------- | ------------------------------------------------------ |
| `factors/qlib_ops.py`     | Qlib DSL 算子函数库（Ref/Mean/Std/Corr 等 13 个算子）  |
| `factors/expr_factory.py` | 表达式因子工厂，注入 Qlib 算子到 eval 命名空间         |
| `factors/base.py`         | FactorMeta 元数据定义（含`library` 字段）            |
| `factors/registry.py`     | FactorRegistry 注册表（含`get_by_library` 双库查询） |

---

## 因子清单（15 个 family，共 157 个）

### 组织方式

- **无窗口因子**：9 个 kbar + 3 个 price_position = 12 个，单独声明
- **滚动窗口因子**：10 个 family × 5 窗口 [5,10,20,30,60] = 50 个声明式 + 25 个类封装 + 7 个应用层声明式 ≈ 145 个，循环批量声明

### 完整 family 列表

| #  | Family                                 | 窗口 | 数量 | 实现方式 | 因子名示例                                                                                                  | 依赖 K 线列         |
| -- | -------------------------------------- | ---- | ---- | -------- | ----------------------------------------------------------------------------------------------------------- | ------------------- |
| 1  | **kbar**                         | 无   | 9    | 声明式   | `alpha158_KMID` / `KLEN` / `KMID2` / `KUP` / `KUP2` / `KLOW` / `KLOW2` / `KSFT` / `KSFT2` | open/high/low/close |
| 2  | **price_position**               | 无   | 3    | 声明式   | `alpha158_OPEN0` / `HIGH0` / `LOW0`                                                                   | open/high/low/close |
| 3  | **rolling_trend**                | 5    | 10   | 声明式   | `alpha158_ROC5` / `MA5` / `ROC10` / `MA10` / ...                                                    | close               |
| 4  | **rolling_volatility**           | 5    | 5    | 声明式   | `alpha158_STD5` / `STD10` / `STD20` / `STD30` / `STD60`                                           | close               |
| 5  | **rolling_range**                | 5    | 15   | 声明式   | `alpha158_MAX5` / `MIN5` / `RSV5` / ...                                                               | high/low/close      |
| 6  | **rolling_quantile**             | 5    | 10   | 声明式   | `alpha158_QTLU5` / `QTLD5` / ...                                                                        | close               |
| 7  | **rolling_rank**                 | 5    | 5    | 声明式   | `alpha158_RANK5` / `RANK10` / ...                                                                       | close               |
| 8  | **rolling_extreme_time**         | 5    | 10   | 类封装   | `alpha158_IMAX5` / `IMIN5` / ...                                                                        | high / low          |
| 9  | **rolling_trend**（回归）        | 5    | 15   | 类封装   | `alpha158_BETA5` / `RSQR5` / `RESI5` / ...                                                            | close               |
| 10 | **price_volume**                 | 5    | 15   | 声明式   | `alpha158_CORR5` / `CORD5` / `WVMA5` / ...                                                            | close, volume       |
| 11 | **up_down_count**                | 5    | 15   | 声明式   | `alpha158_CNTP5` / `CNTN5` / `CNTD5` / ...                                                            | close               |
| 12 | **return_pressure**              | 5    | 15   | 声明式   | `alpha158_SUMP5` / `SUMN5` / `SUMD5` / ...                                                            | close               |
| 13 | **volume_state**                 | 5    | 10   | 声明式   | `alpha158_VMA5` / `VSTD5` / ...                                                                         | volume              |
| 14 | **volume_pressure**              | 5    | 15   | 声明式   | `alpha158_VSUMP5` / `VSUMN5` / `VSUMD5` / ...                                                         | volume              |
| 15 | **rolling_extreme_time**（IMXD） | 5    | 5    | 声明式   | `alpha158_IMXD5` / `IMXD10` / ...                                                                       | 依赖 IMAX/IMIN      |

> **合计**：132 个声明式 + 25 个类封装 = 157 个因子。VWAP0 因依赖 `money` 字段（债券数据中无此字段）被跳过。

### 应用层依赖结构

alpha158 中有 4 组应用层因子（共 20 个），依赖上游原始层因子：

```
CNTP5 + CNTN5 → CNTD5     # 上涨次数 - 下跌次数
SUMP5 + SUMN5 → SUMD5     # 上涨压力 - 下跌压力
IMAX5 + IMIN5 → IMXD5     # 高点距离 - 低点距离
VSUMP5 + VSUMN5 → VSUMD5  # 量涨压力 - 量跌压力
```

每组 5 窗口，由 `compute_with_dependencies` 自动拓扑排序调度，无需手动指定计算顺序。

---

## 双轨制实现

与原生因子库一致，alpha158 采用声明式 + 类封装双轨制：

### 声明式轨道（`expr_factors.py`）

用 `make_expr_factor` 一行声明，适用于单行表达式可描述的因子：

```python
_expr('alpha158_ROC5', 'rolling_trend', 'Ref(close, 5) / close')
_expr('alpha158_MA5',  'rolling_trend', 'Mean(close, 5) / close')
```

表达式内直接调用 Qlib 算子（`Ref/Mean/Std/Corr/Sum/Max/Min/Quantile/Rank/log/abs/maximum/minimum`），由 `make_expr_factor` 在 eval 命名空间中注入 `qlib_ops.py` 的实现。

### 类封装轨道（`regression.py` + `extreme_time.py`）

适用于多步逻辑无法用单行表达式描述的因子。用 `FactorBase` 子类 + `type()` 动态生成 + `register_factor()` 注册：

```Python
# regression.py：滚动线性回归
# BETA5 = 过去5期close对时间(0..4)的斜率 除以 当前close
# RSQR5 = 拟合优度 R²（无量纲）
# RESI5 = 末期残差 除以 当前close

# extreme_time.py：滚动极值位置
# IMAX5 = 过去5期最高价距今 bar 数 / 5（越小表示高点越近）
# IMIN5 = 过去5期最低价距今 bar 数 / 5（越小表示低点越近）
```

---

## Qlib 算子注入机制

`qlib_ops.py` 将 Qlib DSL 算子实现为纯 Python 函数，注入 `make_expr_factor` 的 eval 命名空间：

| 算子                  | 对应 Python 实现                | 用途                  |
| --------------------- | ------------------------------- | --------------------- |
| `Ref(x, d)`         | `x.shift(d)`                  | 取 d 期前的值         |
| `Mean(x, d)`        | `x.rolling(d).mean()`         | 滚动均值              |
| `Std(x, d)`         | `x.rolling(d).std()`          | 滚动标准差            |
| `Sum(x, d)`         | `x.rolling(d).sum()`          | 滚动求和              |
| `Max(x, d)`         | `x.rolling(d).max()`          | 滚动最大值            |
| `Min(x, d)`         | `x.rolling(d).min()`          | 滚动最小值            |
| `Corr(x, y, d)`     | `x.rolling(d).corr(y)`        | 滚动 Pearson 相关系数 |
| `Quantile(x, q, d)` | `x.rolling(d).quantile(q)`    | 滚动分位数            |
| `Rank(x, d)`        | `x.rolling(d).rank(pct=True)` | 滚动百分位排名        |
| `log(x)`            | `np.log(x)`                   | 自然对数              |
| `abs(x)`            | `np.abs(x)`                   | 绝对值                |
| `maximum(x, y)`     | `np.maximum(x, y)`            | 逐元素最大值          |
| `minimum(x, y)`     | `np.minimum(x, y)`            | 逐元素最小值          |

**关键设计**：Qlib 公式**不翻译为字符串**，而是将算子实现为 Python 函数直接注入 eval 命名空间，Excel 中的 Qlib DSL 公式（如 `Corr(close, log(1+volume), 20)`）可作为 Python 代码直接执行。避免了字符串解析和翻译的复杂性。

---

## 数据适配

### 列映射

债券数据使用 `trade_num`（成交笔数）替代股票数据中的 `volume`（成交量）。`factor_pool` 工具在计算时自动做列映射：

```python
if 'volume' in df.columns:
    col_map['volume'] = 'volume'
elif 'trade_num' in df.columns:
    col_map['trade_num'] = 'volume'  # 债券数据适配
```

用户无需手动处理列名差异。

### 所需 K 线列

不同 family 对 K 线列的要求不同：

| 列名                       | 必需    | 涉及的 family                               |
| -------------------------- | ------- | ------------------------------------------- |
| `close`                  | ✅ 必需 | 全部 family                                 |
| `open`                   | 部分    | kbar、price_position                        |
| `high`                   | 部分    | kbar、rolling_range、rolling_extreme_time   |
| `low`                    | 部分    | kbar、rolling_range、rolling_extreme_time   |
| `volume` / `trade_num` | 部分    | price_volume、volume_state、volume_pressure |

---

## 使用方式

### 方式一：LLM 工具调用（推荐）

```
factor_pool(action="compute", factor_names="alpha158", data_tag="<已清洗K线tag>")
```

- `factor_names="alpha158"` 按库索引计算全部 157 个因子
- 结果存入 SessionStore，对应 tag 中会含 `alpha158_*` 列
- 也可计算部分因子：`factor_names="alpha158_MA5, alpha158_KMID"`

### 方式二：编程调用

```python
from bond_quant_agent.factors import FactorRegistry, discover_factors

discover_factors()  # 确保已发现（模块导入时自动执行）
registry = FactorRegistry()

# 获取所有 alpha158 因子
a158_factors = registry.get_by_library('alpha158')

# 计算 157 个因子
ctx, computed = registry.compute_with_dependencies(kline_df, a158_factors)

# 计算指定因子
ctx, computed = registry.compute_with_dependencies(
    kline_df, [registry.get_factor('alpha158_MA5')]
)
```

### 方式三：单独计算某个因子

```python
factor = registry.get_factor('alpha158_KMID')
result = factor.calculate(kline_df)  # 返回 DataFrame，列名为 alpha158_KMID
```

---

## 与现有模块的兼容性

| 模块                                | 兼容性        | 说明                                                                                             |
| ----------------------------------- | ------------- | ------------------------------------------------------------------------------------------------ |
| **FactorRegistry**            | ✅ 完全兼容   | 共享同一注册表，`get_by_library('alpha158')` 独立索引，`get_all_factors()` 包含 alpha158     |
| **compute_with_dependencies** | ✅ 完全兼容   | 自动拓扑排序 + 依赖闭包 + 每 30 因子 context.copy() 去碎片化                                     |
| **factor_pool 工具**          | ✅ 完全兼容   | `factor_names` 支持 `'alpha158'` / `'native'` / `'all'` / `'raw'` 四种语义             |
| **IC 评估**                   | ✅ 完全兼容   | 统一评 IC（无激活门控）：被计算的 alpha158 因子即评 IC，格式与 native 一致                       |
| **factor_memory**             | ✅ 完全兼容   | 被评估的 alpha158 结论按组合归档保存记忆                                                               |
| **工作流（daily_technical）** | ✅ 防御性兼容 | `data_extractor` 自动剔除 alpha158 列明细，改按 family 聚合摘要输出，避免 157 因子倾倒上下文   |
| **工作流（factor_analysis）** | ✅ 防御性兼容 | 概览统计含双库分离计数，让 LLM 感知双库存在                                                      |
| **工作流（intraday）**        | ✅ 无影响     | 日内不涉及 alpha158 计算                                                                         |

---

## 上下文治理机制

由于 alpha158 共 157 个因子，若直接输出到 LLM 上下文会造成严重膨胀。`data_extractor` 实现了双库上下文治理：

1. **列分类**：`_classify_columns_by_library()` 将 DataFrame 列分为 base / native / alpha158 三类
2. **明细剔除**：daily_technical 路径的"最后一行当前值"和"最近 30 行数据表"只输出 native + 基础列，剔除 alpha158 列
3. **family 聚合**：`_render_alpha158_family_summary()` 按 15 个 family 聚合统计（因子数/非NaN/均值/标准差/极值），压缩为 ~15 行
4. **双库计数**：factor_analysis 路径的数据概览含 native/alpha158 子库计数，LLM 可感知双库存在

---

## 常见问题

### Q1：alpha158 因子如何参与 IC 评估？

项目已取消「激活/静默」门控（2026-09-01）：所有被计算的因子统一评 IC。alpha158 因子是否评 IC 由**组合槽绑定的组合清单**决定——将其纳入某组合（`run_factor_combo`）并绑定到工作流槽（`factor_lifecycle(action='switch_combo', ...)`），运行 `run_factor_analysis` 时即会计算并评估。评估时按 |IC| 排名，用数据说话。

### Q2：为什么 VWAP0 被跳过？

VWAP0 的公式为 `(close * volume - (close * volume).rolling(20).mean()) / (close * volume)`，依赖 `close * volume` 的滚动均值。该因子在 Qlib 源码中本意是"量价偏离度"，但需要 `money`（成交额）字段。债券数据通常无 `money` 字段，也无法用 `trade_num` 合理代理，因此跳过。

### Q3：157 个因子计算会不会很慢？

`compute_with_dependencies` 采用**生长式上下文计算**：按依赖闭包 → 拓扑排序 → 逐因子计算。每 30 个因子执行一次 `context.copy()` 去碎片化，避免 `PerformanceWarning`。157 个因子约需 2-5 秒（取决于数据行数）。建议在 `factor_pool` 工具中按需计算（而非每个工作流触发）。

### Q4：新增一个 alpha158 风格的因子怎么做？

参考 `expr_factors.py` 的 `_expr()` 辅助函数：

```python
from bond_quant_agent.factors.expr_factory import make_expr_factor

make_expr_factor(
    name='alpha158_NEWFACTOR',
    category='new_category',
    expr='Ref(close, 5) / Mean(close, 10)',
    description='自定义新因子说明',
    required_columns=('close',),
    library='alpha158',
)
```

### Q5：alpha158 因子和 native 因子可以混用吗？

可以。两库共享同一 `FactorRegistry` 和 `compute_with_dependencies` 引擎。因子名通过 `alpha158_` 前缀隔离，无命名冲突。依赖关系也支持跨库——例如 native 因子可以声明依赖 alpha158 因子列（反之亦然），但需注意计算顺序。

---

## 设计决策记录

| 决策                      | 理由                                                       |
| ------------------------- | ---------------------------------------------------------- |
| 不翻译 Qlib 公式字符串    | 算子注入 eval 命名空间，Excel 公式可直接执行，降低维护成本 |
| 双轨制实现                | 简单因子一行声明，复杂因子类封装，与原生库设计一致         |
| 统一评 IC（无激活门控）   | 评估范围由组合清单决定，避免双重口径（2026-09-01 起）      |
| VWAP0 跳过                | 债券数据无 money 字段，无法合理代理                        |
| trade_num → volume 映射  | 债券数据成交笔数代理成交量，使体积类因子可计算             |
| data_extractor 上下文治理 | 157 因子按 family 聚合压缩，避免 LLM 上下文膨胀            |
