# 债券量化分析 Agent（公开版）

> 基于 LangChain + LangGraph 的智能债券量化分析平台 · **v3.2.0**

> **说明**：本仓库为公开纯净版，包含运行所需源码、因子库代码、报告模板、入口脚本、依赖清单、使用说明与架构文档；**不含** `tests/`、发布物料、运行数据、缓存、日志、密钥与 Git 历史。首次启动会自动创建 `Database/`、`Sessionbase/` 等运行目录。

---

## 快速开始

### 1. 安装依赖

需要 Python 3.13+：

```bash
pip install -r requirements_llm.txt -c constraints_v3.2.0.txt
# DM 官方私有 SDK（PyPI 不提供）：从 DM 获取 wheel 后离线安装
pip install dm_quant_api_client-0.2.2-py3-none-any.whl
```

### 2. 配置密钥

```bash
copy .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY / DM_APP_KEY / DM_SM4_KEY
# 可选：QEUBEE_MCP_ACCESS_KEY（未配置自动降级）
```

### 3. 启动

```bash
python web_main.py                  # Web，默认 8501
python web_main.py --port 8503      # 验证端口
python agent_main.py                # CLI
```

默认模型 `deepseek-flash`，可用 `--model` / `--base-url` 切换。

---

## 仓库结构

```
bond_quant_agent/        # 核心包（感知层 / 大脑层 / 工作层 / 记忆层）
Factorsbase/             # 因子库代码（C/F 两层、评估指标）
Database/templates/      # 6 个报告模板（运行必需）
docs/架构/               # 对外架构文档（16 份）
使用说明文档.md          # 使用说明
agent_main.py            # CLI 入口
web_main.py              # Web 入口
requirements_llm.txt     # 依赖清单
constraints_v3.2.0.txt   # 已验证版本锁定
.env.example             # 环境变量模板（不含密钥）
.streamlit/config.toml   # Web 主题/服务配置
```

运行后自动创建：

- `Database/`：O 层、因子记忆、报告、模型、循环配置等运行数据
- `Sessionbase/`：会话档案、缓存资源、checkpoints
- `temporal_data/`：临时产物

---

## 架构一览

```
用户（自然语言）
  │
  ▼
① 感知层   CLI（Rich） + Web（Streamlit）双通道
  │
  ▼
② 大脑层   规划分区 → 决策与行动（ReAct Agent）→ 审阅分区
  │
  ▼
③ 工作层   工作单元（StateGraph + Tool，35 个）+ 7 条固定工作流
  │
  ▼
④ 记忆层   短期 / 长期 / 外部知识库 / 情节
```

- **2 库**：因子库 `Factorsbase/`（因子定义与计算）+ 数据库 `Database/`（分析结果、因子记忆、报告、模型）
- **运行架构**：Agent 实例 → 会话空间 → 对话单元；会话要素独立存于 `Sessionbase/`
- **研判与计算分离**：工作流只负责拉数、清洗、算因子、装素材；观点与报告由 Agent LLM 统一签发
- **工作流开发**：Skill 开发已进化为工作流开发，是超越 Skill、面向任务的工作流开发

## 主要功能

| 能力 | 说明 |
| --- | --- |
| 7 条固定工作流 | 现券日度技术、期货技术、现券日内、期货日内、因子分析、组合因子、ML 全链 |
| 175 个量化因子 | C 层 160 + F 层 15；IC / Rank IC / 多空收益 / 分布 4 类评估 |
| 因子组合与记忆 | 组合槽绑定、组合切换、因子评估结论跨会话沉淀 |
| 机器学习 | 模型组双层循环：基线 → 超参搜索 → 最优重训 → 逐模型汇总 |
| 双通道交互 | Web 与 CLI 共用同一 Agent；历史会话、新会话、删除、重启、停止生成 |
| 确认式保存 | 报告、因子快照、ML 数据包均经用户确认后落盘 |
| 循环模块 | 按周期或行情条件自动执行工作流，带冷却与单日上限 |
| MCP 扩展（可选） | 森浦 qeubee 6 个远端数据工具，未配置时自动降级 |

---

## 数据源说明

- 期货行情可直接使用 DM API。
- 现券 DM K 线需单独开通行情订阅；未订阅时可在工作流中传 `data_source='local'` + `local_kline_file`（文件放 `Database/raw/`），一次一个频率。
- 本仓库不包含任何本地数据文件与历史分析结果。

---

## 文档

- [使用说明文档](使用说明文档.md)
- [项目全局架构](docs/架构/项目全局架构.md)
- [工作层架构说明](docs/架构/工作层架构说明.md)
- [规划层架构说明](docs/架构/规划层架构说明.md)
- [记忆层架构说明](docs/架构/记忆层架构说明.md)
- [运行架构说明](docs/架构/运行架构说明.md)
- [量化因子库架构说明](docs/架构/量化因子库架构说明.md)
- [因子记忆库架构说明](docs/架构/因子记忆库架构说明.md)
- [SessionStore 缓存架构](docs/架构/SessionStore缓存架构.md)
- [报告审阅 LLM 架构说明](docs/架构/报告审阅LLM架构说明.md)
- [技术分析工作流](docs/架构/技术分析工作流流程与架构.md)
- [日内走势分析工作流](docs/架构/日内走势分析工作流流程与架构.md)
- [期货日内走势分析工作流](docs/架构/期货日内走势分析工作流流程与架构.md)
- [因子分析工作流](docs/架构/因子分析工作流流程与架构.md)
- [组合因子工作流](docs/架构/组合因子工作流流程与架构.md)
- [机器学习工作流](docs/架构/机器学习工作流流程与架构.md)
- [循环模块架构说明](docs/架构/循环模块架构说明.md)

---

## 版本

- 当前版本：**v3.2.0**
- 本仓库由内部主仓在达到稳定阶段后同步发布；版本更新以 Release 说明为准。
