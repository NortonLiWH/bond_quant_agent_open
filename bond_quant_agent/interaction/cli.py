# -*- coding: utf-8 -*-
"""
CLI 交互界面

提供命令行交互式界面，用户通过自然语言与 LLM Agent 对话。
基于 LangChain / LangGraph 架构。

v2.0.0 更新：
- 全面迁移至 bond_quant_agent 顶层包
- tools/ 通过 discover_and_load 加载

现行架构（2026-11-18）：
- 工作层 = 工作单元（StateGraph / Tool）+ 7 条固定工作流
- 启动时由 llm_engine/subsystems.py 统一装配，本文件仅负责交互
"""

import subprocess
import sys
import os
from pathlib import Path
from typing import Optional

# 添加项目根目录到路径（cli.py -> interaction/ -> bond_quant_agent/ -> 项目根）
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


class BondAgentCLI:
    """债券量化分析 Agent CLI 界面"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "deepseek-flash",
        base_url: str = "https://api.deepseek.com",
    ):
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        self.model = model
        self.base_url = base_url
        self.agent = None

    def setup(self) -> None:
        """初始化 Agent 并注册所有工具

        v2.0.0：通过 ToolRegistry + auto-discovery loader 自动发现并注册工具。
        """
        if not self.api_key:
            print("[ERROR] 未找到 DeepSeek API Key。请设置环境变量 DEEPSEEK_API_KEY 或在启动时传入。")
            sys.exit(1)

        # v2.5.0：通过 AgentCompositionRoot 组装 Agent（初始化逻辑外移到组合根）
        from bond_quant_agent.llm_engine.composition_root import AgentCompositionRoot
        from bond_quant_agent.llm_engine.config import AgentConfig

        # 使用 ToolRegistry 统一工具注册（工具发现由组合根统一处理）
        from bond_quant_agent.tools.registry import ToolRegistry

        registry = ToolRegistry()

        config = AgentConfig(
            api_key=self.api_key,
            model=self.model,
            base_url=self.base_url,
        )
        # 通过 Registry 传入工具
        self.agent = AgentCompositionRoot.build(config, registry=registry)
        # 模型名由「四层架构就绪速览」②展示，此处仅保留初始化完成状态
        print("[OK] Agent 已初始化")

        # 四层架构就绪速览（与 架构文件/项目全局架构.md 2.1 节四层总览呼应）
        # 工作层明细（Tool 工作单元分布 / StateGraph 工作单元名单）统一收进 ③
        from bond_quant_agent.llm_engine import subsystems as _subsystems
        _info = _subsystems.INIT_INFO
        _atomic = _info.get("atomic_tools", 0)
        _wf = _info.get("wf_tools", 0)
        _mcp = _info.get("mcp_tools", 0)
        _counts = registry.category_counts()
        _atomic_parts = " / ".join(
            f"{cat} {n}" for cat, n in sorted(_counts.items()) if cat not in ("工作流入口", "mcp")
        )
        _sg_names = " / ".join(_info.get("sg_names", []))
        print("-" * 60)
        print("  四层架构就绪速览")
        print("  ① 感知层  CLI（rich 渲染，流式输出）")
        print(f"  ② 大脑层  {self.model}（规划分区 / 决策与行动分区 / 审阅分区）")
        print("     · 规划分区  Planner + ReAct/CoT/ToT（同脑注入：系统提示词+认知目录）")
        print("     · 决策与行动分区  ReAct 循环 + 工作流推进")
        print("     · 审阅分区  ReviewLayer（ReAct 之外统一审阅，独立非思考实例）")
        print(f"  ③ 工作层  {_atomic} 个 Tool 工作单元 + {_mcp} MCP 工具 + {_wf} 条固定工作流（{_info.get('sg_count', 0)} 张 StateGraph 工作单元）")
        if _atomic_parts:
            print(f"     · Tool 工作单元分布：{_atomic_parts}")
        if _info.get("mcp_status"):
            print(f"     · 森浦 qeubee MCP：{_info.get('mcp_status')}")
        if _sg_names:
            print(f"     · StateGraph 工作单元：{_sg_names}")
        print(f"  ④ 记忆层  {_info.get('rules', 0)} 条规则 + {_info.get('prefs', 0)} 项偏好（4 类记忆架构）")
        print("-" * 60)

    def _save_session_elements(self) -> None:
        """保存当前会话要素（缓存资源）；CLI 无展示消息档案，故只落缓存"""
        try:
            if self.agent is not None:
                self.agent.save_session()
        except Exception as e:  # noqa: BLE001 - 保存失败不阻断退出/切换
            print(f"[WARN] 保存会话要素失败：{e}")

    @staticmethod
    def _restart(console=None) -> None:
        """进程级重启：以全新 Python 解释器重新运行 agent_main.py

        用途：修改代码后免手动终止终端，输入 restart 即可加载全部最新代码。
        新进程继承当前终端与启动参数（sys.argv），效果与手动 Ctrl+C 后
        重新 `python agent_main.py` 完全一致。

        实现原理（Windows 两个坑的最终解）：采用「占位等待链」——
        本进程 Popen 拉起新 Agent 后**原地等待它结束才退出**：
            PowerShell ──等待──> 旧Agent（占位）──等待──> 新Agent（唯一交互者）
        整条链存续期间 PowerShell 拿不到控制台前台，键盘输入只有新 Agent 一个读者。

        为什么不用其他两种方式（均已实测失败）：
        - Popen + sys.exit / os.execv：Windows 的 execv 是"假替换"（底层同为
          spawn+父进程退出），旧进程退出瞬间 PowerShell 收回控制台前台并打印
          提示符，与新 Agent 抢夺键盘输入，CLI 无法交互；
        - 命令行含空格路径由 subprocess 列表传参自动加引号处理。
        """
        msg = "[INFO] 正在重启 Agent（重新加载全部代码）..."
        if console is not None:
            console.print(f"[yellow]{msg}[/yellow]")
        else:
            print(msg)
        sys.stdout.flush()
        script = os.path.abspath(sys.argv[0])  # agent_main.py
        proc = subprocess.Popen([sys.executable, script, *sys.argv[1:]])
        while True:
            try:
                proc.wait()
                break
            except KeyboardInterrupt:
                # Ctrl+C 会广播给同控制台的所有进程；新 Agent 自行处理中断，
                # 本进程作为前台占位必须等它退出才能走，否则 shell 提前收回前台
                continue
        sys.exit(proc.returncode or 0)

    def run(self) -> None:
        """运行交互式 CLI"""
        if not self.agent:
            self.setup()

        try:
            from rich.console import Console
            from rich.markdown import Markdown
            from rich.panel import Panel
            from rich.prompt import Prompt

            console = Console()

            console.print(Panel.fit(
                "[bold cyan]债券量化分析 Agent[/bold cyan]\n"
                "[dim]Powered by LangChain / LangGraph (v3.2.0)[/dim]\n"
                "输入自然语言指令，AI 将自动调用工具完成任务。\n"
                "输入 [yellow]quit[/yellow] 或 [yellow]exit[/yellow] 退出，"
                "[yellow]clear[/yellow] 开启新会话，[yellow]restart[/yellow] 重启加载新代码。",
                title="欢迎使用",
                border_style="cyan",
            ))

            while True:
                try:
                    user_input = Prompt.ask("\n[bold green]你[/bold green]").strip()

                    if not user_input:
                        continue

                    if user_input.lower() in ("quit", "exit", "q"):
                        self._save_session_elements()      # 退出前保存会话要素（缓存）
                        console.print("[yellow]再见！[/yellow]")
                        break

                    if user_input.lower() == "clear":
                        self._save_session_elements()      # 旧会话先保存
                        self.agent.new_session()
                        console.print("[yellow]已开启新会话（历史会话记忆保留）[/yellow]")
                        continue

                    if user_input.lower() == "restart":
                        self._restart(console)

                    # 获取 Agent 回复
                    console.print("[bold blue]Agent[/bold blue] 思考中...")
                    full_response = self.agent.chat(user_input)

                    # 打印回复
                    from rich.text import Text
                    if len(full_response) > 500:
                        console.print(Panel(Text(full_response), border_style="blue"))
                    else:
                        console.print(Panel(Markdown(full_response), border_style="blue"))

                    # 显示累计费用
                    total_cost = self.agent.total_cost
                    console.print(f"[dim]💰 累计API费用: ¥{total_cost:.4f}[/dim]")

                except KeyboardInterrupt:
                    console.print("\n[yellow]中断。输入 quit 退出。[/yellow]")
                    continue
                except Exception as e:
                    console.print(f"[red]错误：{e}[/red]")

        except ImportError:
            # 如果没有 rich，使用简单输出
            print("\n债券量化分析 Agent（LangChain 简易模式 v3.2.0）")
            print("输入 quit 退出，clear 开启新会话，restart 重启加载新代码")

            while True:
                try:
                    user_input = input("\n你: ").strip()

                    if not user_input:
                        continue
                    if user_input.lower() in ("quit", "exit", "q"):
                        self._save_session_elements()
                        print("再见！")
                        break
                    if user_input.lower() == "clear":
                        self._save_session_elements()
                        self.agent.new_session()
                        print("已开启新会话（历史会话记忆保留）")
                        continue
                    if user_input.lower() == "restart":
                        self._restart()

                    print("Agent 思考中...")
                    response = self.agent.chat(user_input)
                    print(f"\nAgent: {response}")

                    # 显示累计费用
                    total_cost = self.agent.total_cost
                    print(f"\n[累计API费用] ¥{total_cost:.4f}")

                except KeyboardInterrupt:
                    print("\n中断。输入 quit 退出。")
                    continue
                except Exception as e:
                    print(f"错误：{e}")
