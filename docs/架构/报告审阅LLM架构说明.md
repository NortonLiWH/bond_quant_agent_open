# 报告审阅架构说明（大脑层·审阅分区）

> **定位**: 4 层架构中大脑层的**审阅分区**（与规划分区、决策与行动分区并列）；在 ReAct 之外统一审阅每次最终回复
> 对应文件：[review/layer.py](../../bond_quant_agent/review/layer.py)、[review/bundle.py](../../bond_quant_agent/review/bundle.py)；`tools/infra/review_tools.py` 保留审阅标尺与兼容代码
> 审阅入口：`ReviewLayer`（ReAct 之外，每次最终回复统一审阅；不再暴露 `review_report` 工具）
> 接线：[composition_root.py](../../bond_quant_agent/llm_engine/composition_root.py)（构建审阅专用实例）+ Agent 最终回复后 `_apply_review`（`chat_stream` / `chat_live`）
> 骨架定位：报告审阅机制的架构契约单一真相源

## 一、定位与设计动机：为什么审阅要有单独的提示词

### 1.1 作者—编辑分离

主 LLM（大脑层·决策与行动分区的 ReAct Agent）在对话循环里身兼数职：调度工具、解读数据、撰写报告——它的系统提示词是"通用操作手册"（行为准则 24 条 + 记忆块）。而报告审阅需要同一颗 LLM **切换成"严苛的审阅编辑"角色**：对照决策逻辑与领域知识逐条质检报告草稿、直接重写出正式报告。

同一颗 LLM 无法同时抱着两套职责说明工作，因此审阅时使用**独立的 system prompt**（`_REVIEWER_SYSTEM`）发起一次全新对话——独立的是**角色与对话**，而不是能力定位。审阅进一步使用**独立的 LLM 实例**：由 `replace(config, thinking=False)` 构建的**非思考实例**（除 thinking 外参数与主实例完全一致）。

**为什么审阅要关闭思考**：报告生成耗时慢的一部分来自"审阅等于把报告写两遍"；而思考模式下每次调用前还有一段数十秒的**静默思考期**。审阅的职责是按既定标尺核对并重写草稿（规则化质检），不需要深度推理，思考纯属重复开销——关掉它可同时砍掉审阅段的沉默等待与近乎翻倍的输出 token 开销。主 Agent 的深度推理环节（数据解读、报告撰写）思考保持开启。

类比：同一位医生写完病历后，换上质控科的白大褂复查自己的病历——**换的是岗位职责（与办公方式），不是换人**。

### 1.2 信息装配不同

| | 生成阶段（主对话） | 审阅阶段（ReviewLayer） |
|---|---|---|
| LLM 实例 | 主实例（`init_llm(config)`） | **独立实例**（`init_llm(replace(config, thinking=False))`） |
| 思考模式 | 开启（`thinking=True`，深度推理） | **关闭**（`thinking=False`，规则化质检无需思考） |
| 系统提示词 | 角色声明 + 行为准则 24 条 + 记忆块 | 审阅依据（决策逻辑 + 领域知识）+ 8 条修改范围 + 红线 + 输出格式 |
| 数据输入 | 五项初始上下文 + 工作流静态文本 + 详细知识 + GraphResult + 初稿 | **全量证据**（不裁剪、不摘要） |
| 工具 | 全部注册工具（不含 `review_report`） | **零工具**（裸调用，防递归） |
| 输出 | 报告初稿 | 终稿（仅终稿，无审阅说明） |

### 1.3 为什么必须有这道工序（动机）

- LLM 生成报告时可能犯方向映射错误（yield 模式多空颠倒）、信号推导跳步、章节缺漏、前后矛盾——**作者自查不可靠**
- 审阅定稿模式：审阅 LLM **直接输出修改后的完整报告**（意见→成品），而非输出意见清单让外层 LLM 再改一轮——彻底消除"审阅→修改→再审阅"循环
- 代价与兜底：审阅 LLM 重写可能引入变动，故用"禁止修改任何具体数据数值"红线约束（审阅员无原始数据，只做方向/逻辑/措辞/结论层修正）

## 二、组件与接线

```
composition_root（组合根）
  ├─ init_llm(config) → llm 实例（主 Agent，thinking=True）
  ├─ init_llm(replace(config, thinking=False)) → review_llm
  └─ ReviewLayer(review_llm, cost_tracker) → 注入 Agent

agent.py 每轮对话
  ├─ ReAct 循环结束，得到初稿
  ├─ build_review_bundle 从本轮 ReAct 消息全量抽取证据（不裁剪）
  └─ ReviewLayer.review(bundle)
       ├─ 装配审阅标尺（get_decision_logic + get_domain_knowledge(topic)）
       ├─ 裸调用 review_llm.invoke（SystemMessage=审阅员提示词, HumanMessage=全量证据+初稿）
       └─ 返回终稿（仅终稿，无审阅说明/前缀）
```

> `review_report` 保留为内部兼容代码，但已从主 LLM 工具清单与认知目录移除；主 LLM 不再调用审阅工具。

### 2.1 ReviewLayer 的依赖与调用（[review/layer.py](../../bond_quant_agent/review/layer.py)）

| 依赖 | 写入方 | 用途 |
|------|--------|------|
| `llm` | `ReviewLayer(review_llm, cost_tracker)`（composition_root 第 9.2 步） | 独立非思考实例；裸调用（不绑 tools） |
| `cost_tracker` | 同上 | 以 `config={"callbacks":[...]}` 传入 invoke，审阅费用并入总账 |
| `ReviewBundle` | `build_review_bundle(...)`（Agent `_apply_review` 内构建） | 全量证据：五项初始上下文 + 工作流静态文本 + 详细知识 + GraphResult + 工具轨迹 + 初稿 |
| `_REVIEWER_SYSTEM` | 复用 review_tools 常量 | 报告类（`analysis_type=bonds/futures` 且有 GraphResult）用现有审阅标尺；否则用通用审阅标准 |

> `_review_context` / `set_review_llm` 仍保留，仅服务兼容工具 `review_report`（已不暴露给主 LLM）。

### 2.2 计费与耗时打点

审阅的 `llm.invoke` 通过 config 携带 `cost_tracker`（费用并入总账）；ReviewLayer 打印审阅耗时（裸调用前后差）。审阅实例关闭思考后，这段耗时不再包含静默思考期，审阅计费的输出 token 也相应下降。兼容路径 `review_report` 仍打印「草稿生成耗时 + 审阅耗时」两行（`set_context_assembled_time()` 打点）。

## 三、ReviewLayer 执行流程（[review/layer.py](../../bond_quant_agent/review/layer.py)）

| 步骤 | 行为 | 失败降级 |
|------|------|----------|
| ① 空校验 | 审阅 LLM 未注入 / 初稿为空 → 直接返回初稿（status=failed） | 不阻断主流程 |
| ② 全量证据装配 | `build_review_bundle` 从本轮 ReAct 消息抽取：系统提示词、认知目录、历史、用户指令、任务方案、`load_workflow` 返回的静态文本、`query_*`/`knowledge_index` 的详细知识（全量）、`run_*` 的 GraphResult（全量）、全部工具调用轨迹、初稿；**不裁剪、不摘要** | 缺失项以「（无）」占位 |
| ③ 审阅提示词装配 | 报告类复用 `_REVIEWER_SYSTEM`（决策逻辑 + 领域知识 + K线词典），追加「全量审阅硬约束」；通用类用 `_GENERIC_REVIEWER_SYSTEM` | — |
| ④ 裸调用 | `[SystemMessage(审阅提示词), HumanMessage(全量证据+初稿)]` → `llm.invoke`（**不传 tools**，防递归），携带 cost_tracker | 异常 → 保留初稿 |
| ⑤ 输出 | 只取终稿正文；空内容视为失败，保留初稿 | 不阻断主流程 |

> **兼容路径**：`review_report`（review_tools.py）保留历史计数锁 → 标尺装配 → 裸调用 → 返回「✅【已审阅定稿】」指令头 + 报告全文；该工具已从主 LLM 工具清单与认知目录移除，正常链路不会触发。

### 3.1 标尺预注入机制：审阅 LLM "不调工具"也能拿到决策逻辑与领域知识

**常见疑问**：审阅 LLM 被禁止调用工具，那 `get_decision_logic()` / `get_domain_knowledge()` 是它怎么用上的？

**答案：这两个函数不是审阅 LLM 调用的，而是 ReviewLayer（以及兼容路径 review_report）的代码在发起 LLM 裸调用之前，替它提前查好、拼进提示词的。** 它们是普通 Python 函数（读记忆层常量文本），从来不在 LLM 的工具清单里——审阅 LLM 根本"不知道"它们的存在。

ReviewLayer 的实际执行顺序（[review/layer.py](../../bond_quant_agent/review/layer.py)）：

```
Agent ReAct 结束，得到初稿               ← 审阅不在 ReAct 循环内
        ↓
【ReviewLayer 代码执行阶段——与 LLM 无关的纯 Python 逻辑】
  decision_logic = get_decision_logic()           ← 函数①：取出决策逻辑文本
  domain_knowledge = get_domain_knowledge(topic)  ← 函数②：取出领域知识 + K线词典
  system_prompt = _REVIEWER_SYSTEM.format(        ← 函数③：把两段文本拼进审阅提示词
      decision_logic=…, domain_knowledge=…)
        ↓
【LLM 裸调用阶段——这时才轮到模型】
  llm.invoke([SystemMessage(已拼好标尺的提示词), HumanMessage(全量证据+初稿)])
  ※ 不传 tools 参数 → 模型在生成时无法发起任何 Function Calling
```

**三层"使用"的准确定义**：

| 层级 | 谁发起 | 审阅场景下 |
|------|--------|------------|
| ① LLM Function Calling（模型在回答中发起工具调用） | 模型 | **被禁止**（裸调用不传 tools） |
| ② 代码内的 Python 函数调用（代码执行 `get_decision_logic()` 等） | ReviewLayer 的代码 | **正常发生**——即流程②③的标尺装配 |
| ③ 预注入（把函数返回的文本拼进 prompt） | ReviewLayer 的代码 | **实际形式**——审阅 LLM 收到的 SystemMessage 里已含两份标尺全文 |

类比：审阅 LLM 是被隔离会诊的医生，不许自己跑档案室翻病历；但护士（ReviewLayer 的代码）会提前把《诊断标准》和《领域指南》摆在他桌上。"不许跑档案室"与"桌上有手册"两件事完全不矛盾。

**易混点辨析**：主对话 LLM 另有 `query_decision_logic` / `query_domain_knowledge` 两个 @tool 可按需查询同样内容（决策逻辑双入口的第二入口）——那是给**主对话 LLM** 用的；审阅员连这两个工具也没有，它的标尺是代码预注入的。

## 四、审阅员提示词结构（`_REVIEWER_SYSTEM`，[review_tools.py](../../bond_quant_agent/tools/infra/review_tools.py)）

| 段落 | 内容 | 设计意图 |
|------|------|----------|
| 角色声明 | "审阅编辑：审阅草稿，直接输出修改后的完整报告正文，不输出意见清单" | 定稿模式（意见→成品）的角色锚定 |
| 审阅依据 | `{decision_logic}`（准则层全文，含 3.4 极端信号阈值 500%）+ `{domain_knowledge}`（知识层） | 质检标尺 = 记忆层单一真相源，准则更新时审阅自动同步 |
| 修改范围（8 条） | ①方向原则映射 ②因子信号推导 ③周期原则（长定方向短定时价）④交易建议与盈亏比（每板块各算一次并独立判定，算式统一「盈利空间÷亏损空间」禁止颠倒；<1:1 改写为"观望+理由"；档位只允许模板定义的档位，禁止增设；档位名称与期限须符合决策逻辑 5.1 唯一口径；禁止引用超出数据摘要时间窗口的数据）⑤极端信号：\|信号值\|>均值 500% ⑥章节完整性（分析叙述章节保持"加粗标签 + 要点列表"分行结构；日内第二章须基于 5min 四价并对高低点分别判断；日内第三章单表 + 1 条分组结论、第四章一张横表且盈亏比算式只出现一次、第五章固定 3 条）⑦结论一致性 ⑧K线形态解读（形态名称须与数据特征相符，以 K 线词典为准） | 逐条可执行的质检项 |
| 红线 | 禁止新增/修改任何具体数据数值（无原始数据，严禁臆造）；禁止改变章节结构与表格数值（唯一例外：某板块盈亏比 <1:1 时改写为"观望"，可按报告内已有价位重算盈亏比并替换该板块建议；算式算反须纠正并标注）；只做措辞/方向/逻辑/结论层修正 | 防止审阅重写引入数据失真 |
| 输出格式 | 直接输出完整正文，无清单、无前缀、无解释 | 外层 LLM 原样转发给用户 |

## 五、防循环设计

| 机制 | 位置 | 说明 |
|------|------|------|
| ① 结构隔离 | `ReviewLayer`（ReAct 之外） | 审阅在 ReAct 结束后单次调用，不进入工具循环，天然无「审阅→修改→再审阅」闭环 |
| ② 零工具 | `llm.invoke` 不传 tools | 审阅员无法发起任何工具调用，不能反调主循环 |
| ③ 兼容计数锁 | `review_tools.py` | 历史 `review_report` 路径保留 `call_count > 1` 短路 + 每轮 `reset_review_counter()`；主 LLM 已不暴露该工具 |


## 六、触发与边界（系统统一审阅）

- **五阶段位置**：单轮运行按「输入—规划—行动—审阅—输出」推进；审阅阶段由大脑层激活审阅分区，位于行动阶段之后、输出阶段之前。
- **计算校验口径**：审阅不持有原始数据、不重算数值，红线禁止修改任何具体数据；所谓“计算校验”指核对计算口径、方向映射、盈亏比算式与结论一致性，不是重新计算行情或指标。
- **触发方式**：大脑层在每轮初稿完成后**自动激活审阅分区**（无软工序判定、无需用户指令）——`Agent.chat_stream` / `chat_live` 在 ReAct 结束、得到初稿后统一调用 `ReviewLayer.review(bundle)`；信息查询、知识检索、简单问答、概念解释、因子记忆问答、工具结果转述同样经过审阅。
- **主 LLM 职责**：只生成初稿并直接输出，禁止调用 `review_report`、禁止送审宣告；初稿完成后不再调用任何工具（行为准则第 10 / 21 条）。
- **审阅员职责边界**：只审阅/修订初稿并输出终稿；禁止逆向推导、重算原始数据、生成新分析/新章节、修改证据、调用工具、询问用户、输出审阅说明。
- **失败降级**：审阅 LLM 未注入 / 返回空 / 异常 → 保留初稿原样返回，不阻断主流程。
- **前移原则**：数据获取/校验/缺周期/空表等问题必须在生成初稿前解决，不得带入审阅。

## 七、与其他层的关系

| 层 | 关系 |
|----|------|
| 记忆层（第 2/3 层） | 审阅标尺 = `get_decision_logic()` + `get_domain_knowledge()` 单一真相源复用；准则/知识更新时审阅自动同步，无需改审阅代码。标尺经**预注入机制**进入审阅提示词（ReviewLayer 代码取好拼入，非审阅 LLM 所调，见 3.1） |
| 工作层（Graph 编排单元） | 现券/期货日内 Graph 只交付 GraphResult；其他 5 个 `run_*` 返回值指引已移除送审步骤，统一提示「审阅由系统统一执行」；`set_context_assembled_time()` 仅兼容路径使用 |
| 提示词层 | 行为准则第 10 条（生成初稿、禁止 `review_report`）/ 第 21 条（系统统一审阅）/ 第 23 条（分析存档询问，审阅输出后）接力驱动 |
| 规划分区 | 无交互（审阅不写入工作流、不进入规划产物） |
| 大脑层 | 审阅分区是大脑层的三个子分区之一；审阅阶段位于行动阶段之后、输出阶段之前，终稿返回大脑层后推送感知层 |

## 八、当前注意事项

1. **审阅 LLM 独立**：审阅用的是 `init_llm(replace(config, thinking=False))` 构建的**独立非思考实例**，与主 Agent 实例同源不同体——模型、max_tokens、采样参数、超时等完全一致，仅 thinking 关闭。若未来需要"更严的审阅模型"（如换用更强模型当审阅员），只需改 `replace(...)` 的传参或另建实例，`set_review_llm` 接线不变
2. **阈值一致性**：审阅清单第 5 条极端信号阈值与决策逻辑 3.4 统一为 500%，避免同一报告两侧判定不一致
3. **极端信号规则的量纲支配**：规则基于未标准化信号值（|IC×当前值|），恒正比值因子（如 Alpha158 的 MIN/ROC/RANK 族，当前值≈1 或恒在 (0,1)）信号符号被 IC 锁定、数值天然偏大，易触发极端——与因子投票制的"常数票"同源，标准化方案单独立项待议
4. **控制台 Observation 预览的指令剥离（兼容路径）**：仅当历史 `review_report` 被显式调用时，其返回值首行（✅【已审阅定稿】…）是指给外层 LLM 的指令，agent.py 的 Observation 预览对该前缀做剥离、改显正式报告开头；ReviewLayer 正常链路只返回终稿正文，无此前缀。
