# SessionStore 缓存资源架构（会话要素）

> 核心实现：[session_store.py](../../bond_quant_agent/tools/session_store.py)
> LLM 工具入口：`session_store`（[session_store_tool.py](../../bond_quant_agent/tools/data/session_store_tool.py)）
> 注入与分发：[subsystems.py](../../bond_quant_agent/llm_engine/subsystems.py)
> 会话要素管理：[session/manager.py](../../bond_quant_agent/session/manager.py) · 落盘 [session/element_store.py](../../bond_quant_agent/session/element_store.py)

## 一、定位与角色

SessionStore 是**会话级内存数据仓库**，也是 Agent 的**数据面**；定位为**会话要素·缓存资源**（运行缓存，不属数据库）。它与 LangGraph 原生 state（`AnalysisState`）的**控制面**分工协作，构成"tag 引用 + 实体数据分离"的核心架构决策。

| 维度 | SessionStore（数据面） | AnalysisState（控制面） |
|------|----------------------|------------------------|
| 数据类型 | 重量级 `pd.DataFrame`（行情/清洗/因子） | 轻量上下文（字符串、小字典、消息） |
| 数据量级 | MB 级（数百行×多列×多频率） | KB 级 |
| 生命周期 | 整个会话级，跨工具/跨多次运行共享 | 单次图运行内，节点间传递 |
| 职责 | 会话级数据共享总线 | 节点链路的控制流与上下文 |
| 刷新策略 | `use_cache` 可复用同会话数据 | 每次运行独立 |

**角色总结：**
1. **会话级数据总线**：数据在工具、工作流、LLM 之间横向共享，摆脱单次图运行限制；
2. **重数据与轻控制的解耦层**：大 DataFrame 不进 LangGraph state，state 只持有 tag 引用；
3. **LLM 的中转台账**：工具执行结果统一落库并返回 data_tag，LLM 用 `session_store` 工具按需查看；
4. **缓存与复用入口**：支撑 `use_cache` 策略，实现同会话数据复用、减少外部 API 调用。

## 二、内部结构

### 2.1 数据结构

```python
class SessionStore:
    _data: Dict[str, pd.DataFrame]        # tag → DataFrame（零拷贝内存引用）
    _meta: Dict[str, Dict[str, Any]]      # tag → 元数据
```

- **`_data`**：按 tag 存实际数据，`get()` 返回内存引用，零拷贝。
- **`_meta`**：`put()` 时自动补充 `rows / columns / created_at`，可追加 `source`（来源工具）等标记。

### 2.2 Tag 命名约定

```
{bond_code}:{frequency}:{data_type}
```

| 示例 tag | 含义 |
|----------|------|
| `2600002:daily:bond_kline` | 日K线原始数据 |
| `2600002:30min:bond_kline` | 30分钟K线原始数据 |
| `2600002:daily:factors` | 日K线因子计算结果 |
| `spread:2600002_260205:daily` | 利差数据 |

> 工作流中 fetch_kline 使用**带日期范围后缀**的 tag（`build_tag(..., date_range=(dt_start, dt_end))`），不同日期范围不命中同一缓存，保证 `use_cache` 复用语义正确。

### 2.3 方法清单

| 方法 | 说明 |
|------|------|
| `put(tag, df, **metadata)` | 存储 DataFrame，自动补元数据，返回 tag |
| `get(tag)` | 按 tag 取 DataFrame（不存在抛 KeyError） |
| `exists(tag)` | 判断 tag 是否存在 |
| `list()` | 列出所有缓存及元数据 |
| `remove(tag)` | 移除指定缓存 |
| `save(tag, path)` | 持久化存档（可选，写 CSV） |
| `clear()` | 会话结束时清理全部数据（含脏标记） |
| `dirty_tags()` / `mark_clean(tags=None)` | 脏标记读取与清账（会话要素按需落盘） |
| `replace_all(data, meta)` | 整体替换缓存内容（切换会话时原地覆盖） |
| `summary()` | 生成摘要文本（启动时展示） |

### 2.4 生命周期

```
Agent 启动 ──► SessionStore() 创建空仓库
新建会话空间 ──► clear()（新会话缓存为空）
工具执行 ──► put/get 读写数据（自动记入脏标记）
每轮结束 / 切换 / 新建前 ──► 会话管理模块落盘脏 tag 到 Sessionbase/cache/<sid>/
切换历史会话 ──► load_cache() 原地覆盖 _data/_meta（外部引用继续有效）
删除会话 ──► 删除 Sessionbase/cache/<sid>/
用户要求保存 ──► save() 写单 tag CSV 存档（可选，独立于会话要素落盘）
```

### 2.5 会话空间隔离与落盘

SessionStore 不再跨会话共享，而是**属于当前会话空间的缓存资源**：

| 机制 | 说明 |
|------|------|
| 脏标记 | `_dirty` 集合：`put` / `remove` 时记入；`dirty_tags()` 供保存、`mark_clean()` 清账；每轮只落盘变更 tag |
| 原地覆盖 | 切换会话调用 `replace_all(data, meta)`——不重建 SessionStore 实例，保证装配期注入的闭包工厂 / 模块级 setter / 工具 / NodeFactory 引用继续有效 |
| 落盘格式 | `Sessionbase/cache/<sid>/manifest.json`（版本 / 保存时间 / tag 清单 / 跳过与淘汰记录）+ 每 tag 一份 `<sha1>.parquet`（tag 含 `:` 与日期范围，用哈希命名） |
| 容量治理 | 单 tag 100 MB、单会话 512 MB；超限按 `meta.created_at` 最旧优先淘汰并在 manifest 记录；parquet 序列化失败跳过该 tag，不阻断整会话保存 |
| 原子性 | 每个 parquet 先写 `.tmp` 再 `os.replace`；manifest 最后写 |
| 删除联动 | 删除会话 → 会话管理模块同时删档案 JSON、缓存目录与 checkpointer 线程 |

> 会话要素库 `Sessionbase/` 是**运行缓存域**，与 `Database/`（分析结果沉淀）、`Factorsbase/`（因子库）平级，不计入 2 库。详见 [运行架构说明.md](运行架构说明.md)。

## 三、架构图

### 3.1 类结构与注入

```
┌───────────────────────────────────────────────────────────────┐
│                     composition_root.py                       │
│   ┌─────────────────────────────────────────────────────────┐ │
│   │  subsystems.init_tool_system(registry)                  │ │
│   │  1. session_store = SessionStore()                      │ │
│   │  2. discover_all_tools(registry, session_store)         │ │
│   │  3. 遍历 registry：给所有 BaseTool 注入 session_store   │ │
│   └───────────────┬─────────────────────────────────────────┘ │
└───────────────────┼───────────────────────────────────────────┘
                    │ 注入
   ┌────────────────▼────────────────┐
   │         SessionStore            │
   │  ┌────────────────────────────┐ │
   │  │  _data: Dict<tag, DataFrame>│ │
   │  │  _meta: Dict<tag, meta>    │ │
   │  └────────────────────────────┘ │
   └───────────────┬────────────────┘
                   │ 持有引用
   ┌───────────────▼───────────────────────────────┐
   │  BaseTool.session_store（所有工具）            │
   │  Agent._session_store                          │
   │  NodeFactory.session_store                     │
   │  data_extractor / csv_writer（闭包捕获）       │
   └────────────────────────────────────────────────┘
```

### 3.2 数据流全景

```
┌────────────┐   put    ┌────────────────────────┐   put   ┌─────────────┐
│  dm_api    │ ───────► │                        │ ──────► │ data_cleaner│
│ (拉取K线)  │          │       SessionStore     │         │  (清洗)     │
└────────────┘          │                        │         └──────┬──────┘
                        │  tag → DataFrame       │                │ put
┌────────────┐   get    │                        │         ┌──────▼──────┐
│  nodes.py  │ ◄─────── │  (会话级共享数据总线)   │         │  factor_pool│
│ (图节点取数│          │                        │         │   (算因子)  │
│  /IC评估)  │          │                        │         └──────┬──────┘
└────────────┘          │                        │                │ put
                        └───────────┬────────────┘                │
                                    │                            │
        ┌───────────────────────────▼───────────────────────────┼──────┐
        │  LLM 可观测：session_store 工具                         │      │
        │  inspect / list / get / remove / summary               │      │
        └─────────────────────────────────────────────────────────┘
```

### 3.3 数据流水线（读写分段）

```
 拉取         清洗         因子          消费/评估       持久化
 dm_api ──► data_cleaner ──► factor_pool ──► nodes.py ──► database/csv_writer
   │ put          │ put          │ put          │ get          │ get
   └──────────────┴──────────────┴──────────────┴──────────────┘
                              SessionStore（tag 寻址）
```

## 四、应用场景

### 4.1 工具间零拷贝数据传递
各工具用 tag 在内存共享 DataFrame，避免 CSV 序列化/反序列化开销。CSV 仅在需要存档时才写盘。

### 4.2 工作流数据源
StateGraph 节点通过 tag 取真实数据，`AnalysisState` 只存 tag 字符串（如 `data_tags["30min"] = "2600002:30min:bond_kline"`），节点内再 `session_store.get(tag)` 取实体。

### 4.3 LLM 可观测（session_store 工具）
| action | 说明 |
|--------|------|
| `inspect(tag)` | 查看完整 DataFrame（>500 行时返回统计摘要+等间隔采样） |
| `list()` | 列出所有缓存条目及元数据 |
| `get(tag, rows)` | 查看前 N 行（默认 20） |
| `remove(tag)` | 移除指定缓存 |
| `summary()` | 整体摘要 |

### 4.4 缓存复用（use_cache）
`use_cache=True` 且 SS 命中带日期范围的 tag → 复用缓存，跳过 API 调用；`use_cache=False`（默认）→ 总是调 `dm_api` 拉最新数据（安全优先）。

**三层统一收权**：`use_cache` 是 LLM 全程统一的刷新开关，由 fetch_kline / clean_data / compute_factors 三个节点共同读取：
- `use_cache=False`（默认）：三层（原始 K线 / 清洗 / 因子）全强制刷新
- `use_cache=True`：三层全复用缓存，省 API + 清洗 + 因子计算
- 该语义同时适用于技术分析 / 现券日内 / 期货日内（各自独立图） / 因子分析 / 期货技术分析等工作流（共享 NodeFactory）

## 五、与 LangGraph 原生 state 的分工

```
┌────────────────────────────────────────────────────────────┐
│                      LangGraph 图运行                      │
│  AnalysisState（控制面：字符串/小字典，节点间流转）         │
│    data_tags / cleaned_tags / factor_tags / template /     │
│    data_summary / domain_knowledge / report / error ...    │
└───────────────┬────────────────────────────────────────────┘
                │ 只存 tag 引用
┌───────────────▼────────────────────────────────────────────┐
│              SessionStore（数据面：DataFrame）              │
│    dm_api 原始 → data_cleaner 清洗 → factor_pool 因子       │
│    （会话级共享，跨工具/跨多次运行，支持 use_cache 复用）    │
└─────────────────────────────────────────────────────────────┘
```

**为什么不用 LangGraph 原生 state 管数据：**
1. LangGraph state 的节点返回值参与约简（`add_messages`、dict 合并），设计假设是 JSON 化的小型可累加数据，不适合承载大 DataFrame（内存/序列化开销）；
2. 数据需在工具边界与多次图运行间共享，而 LangGraph state 只在单次图运行的单条节点链内有效；
3. 零拷贝内存共享 + 缓存复用要求 session 级、跨工具可见的数据仓库。

## 六、关键代码位置

| 组件 | 位置 |
|------|------|
| SessionStore 核心类 | [session_store.py](../../bond_quant_agent/tools/session_store.py) |
| LLM 工具封装 | [session_store_tool.py](../../bond_quant_agent/tools/data/session_store_tool.py) |
| 创建与注入 | [subsystems.py](../../bond_quant_agent/llm_engine/subsystems.py) |
| BaseTool 注入属性 | [base.py](../../bond_quant_agent/tools/base.py) |
| 工作流节点取数 | [nodes.py](../../bond_quant_agent/workflows/nodes.py) |
| 缓存复用判定 | [nodes.py](../../bond_quant_agent/workflows/nodes.py) |
| 写入方 dm_api | [dm_api.py](../../bond_quant_agent/tools/data/dm_api.py) |
| 写入方 data_cleaner | [data_cleaner.py](../../bond_quant_agent/tools/data/data_cleaner.py) |
| 写入方 factor_pool | [factor_pool.py](../../bond_quant_agent/tools/factor/factor_pool.py) |
| 会话管理模块 | [session/manager.py](../../bond_quant_agent/session/manager.py)（新建 / 切换 / 删除 / 保存） |
| 缓存落盘与恢复 | [session/element_store.py](../../bond_quant_agent/session/element_store.py)（manifest + parquet + 容量治理） |
| 组装接线 | [composition_root.py](../../bond_quant_agent/llm_engine/composition_root.py)（SessionStore + SessionManager + 首个会话空间） |

