# -*- coding: utf-8 -*-
"""
循环模块调度引擎（LoopScheduler）
================================
循环状态开启时，按「循环周期」（时间通路）或「循环条件」（市场通路）命中触发，
经派发回调自动执行一轮 Agent 任务（执行「循环工作流」槽指定的工作流）。

心跳机制：Web 进程内后台守护线程。心跳频率即「监控频率」（合为一个变量）：监控点以
「交易时段起点 + 30 秒」（数据冗余）为锚、按监控频率步进（各时段各自锚定），
每次心跳在终端打印时间。每个监控点的判定级联：
1. 读 loop_config.json——循环状态 = 关闭 → 休眠，不做任何判定
2. 交易时段过滤——时段外休眠
3. 取数门控——先做一次轻量取数；取不到数据 → 终端报错 + 触发日志留痕，本轮不触发但**不退出循环**
4. 整点判定——数据可用且为本小时后第一个监控点 → 执行工作流（占桶延后到真正派发，闸门拦截可顺延补触发）
5. 条件判定——非整点时比较最新 close_yield 较前一根变动是否达阈值（边缘触发）→ 执行工作流
6. 闸门校验 + 派发——冷却 / 单日上限 / 防重入 / 手动任务互斥；通过则派发一轮 Agent 任务，
   写触发日志；连续失败 3 次自动关闭循环状态

判定纯函数化：check_period_hit / check_condition_hit 无副作用，可独立单测。
kline 取数与派发均可注入替身（fetch_fn / dispatch），测试不依赖真实 API 与 Agent。
日志汇 log_sink 由 Web 层注入（把循环心跳 / 触发 / 拦截 / 取数异常 / 自停 → 项目主日志），
未注入则静默；终端视图始终由 _safe_print 独立产生。
"""

import sys
import threading
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, Optional, Tuple

from bond_quant_agent.tools.infra import loop_store

# 监控点偏移（秒，数据冗余）：监控点落在「整点（或半点）后 30 秒」（HH:00:30 / HH:30:30），
# 避开 API 数据在整点边界尚未更新的时刻；同时是周期触发的「不早于」下限。
# 心跳频率 = 监控频率（合为一个变量，见 rules.monitor_interval_min）（2026-10-16 用户定标）
MONITOR_GRID_OFFSET_SEC = 30
# 单次执行未结束时的防重入：执行中触发一律跳过
# 连续失败自动停环阈值
MAX_CONSECUTIVE_FAILURES = 3


def _now() -> datetime:
    return datetime.now()


def _safe_print(text: str) -> None:
    """编码安全终端打印（调度线程 / 工具通用）

    与 web_app._console_echo 同口径：**直写 sys.__stdout__（进程启动时的真实控制台）**，
    不被 `redirect_stdout(_Tee)` 吞进页面过程收集器——终端镜像必须落到真终端。
    输出被重定向到文件 / 管道等场景编码可能降级为 GBK 等，emoji / 部分中文不可编码会抛
    UnicodeEncodeError——降级为 replace 兜底；任何控制台异常都不得让调度线程死亡。
    """
    out = sys.__stdout__ or sys.stdout
    if out is None:
        return
    try:
        print(text, file=out, flush=True)
    except UnicodeEncodeError:
        enc = (getattr(out, "encoding", None) or "utf-8")
        try:
            print(text.encode(enc, "replace").decode(enc), file=out, flush=True)
        except Exception:  # noqa: BLE001 - 控制台不可用时静默
            pass
    except Exception:  # noqa: BLE001 - 控制台不可用时静默
        pass


# ---------------- 判定纯函数（无副作用，供单测） ----------------

def parse_session_window(text: str) -> Optional[Tuple[int, int]]:
    """'HH:MM-HH:MM' → (起始分钟, 结束分钟)；解析失败返回 None"""
    try:
        a, b = text.split("-")
        ha, ma = a.strip().split(":")
        hb, mb = b.strip().split(":")
        return int(ha) * 60 + int(ma), int(hb) * 60 + int(mb)
    except (ValueError, AttributeError):
        return None


def in_trading_session(now: datetime, sessions: list) -> bool:
    """当前时刻是否落在任一交易时段内（时段为空视为全天放行）"""
    if not sessions:
        return True
    cur = now.hour * 60 + now.minute
    for s in sessions:
        win = parse_session_window(s)
        if win and win[0] <= cur <= win[1]:
            return True
    return False


def period_bucket_key(now: datetime, period: str) -> Optional[str]:
    """周期触发的去重桶键（同一桶只触发一次）；period=off 返回 None"""
    if period == "hourly":
        return now.strftime("%Y-%m-%d %H:00")
    if period == "half_hourly":
        half = "30" if now.minute >= 30 else "00"
        return now.strftime("%Y-%m-%d ") + f"{now.hour:02d}:{half}"
    return None  # off 或未知值：周期通路关闭


def check_period_hit(now: datetime, period: str, fired_bucket: Optional[str]) -> Tuple[bool, Optional[str]]:
    """周期通路判定：本小时后第一个监控点（不早于 HH:00:30 / HH:30:30）即命中

    - "第一个"由去重桶实现：命中后 runtime.period_bucket 记录本桶，本小时其余监控点不再命中；
    - 不设上界窗口——任何时刻只要晚于「桶起点 + MONITOR_GRID_OFFSET_SEC」且本桶未触发即命中，
      故监控频率 / 相位如何变化都不会漏掉整点（这是监控频率与心跳频率合一的前提）。
    返回 (是否命中, 桶键)。
    """
    key = period_bucket_key(now, period)
    if key is None:
        return False, None
    bucket_start = now.replace(minute=0 if (period == "hourly" or now.minute < 30) else 30,
                               second=0, microsecond=0)
    if now < bucket_start + timedelta(seconds=MONITOR_GRID_OFFSET_SEC):
        return False, key  # 不早于（数据新鲜度下限，避开 API 数据未更新）
    if key == fired_bucket:
        return False, key  # 本桶已触发（同桶去重）
    return True, key


def check_condition_hit(last_closes: Tuple[Optional[float], Optional[float]],
                        direction: str, threshold_bp: float) -> Tuple[bool, str]:
    """条件通路判定（收益率口径）：最新一根较前一根变动达到阈值 → 命中

    - last_closes = (前一根 close_yield, 最新一根 close_yield)，收益率为百分比
    - direction=down：前一根 − 最新一根 ≥ 阈值（收益率下行 = 债券价格上涨）
    - direction=up：最新一根 − 前一根 ≥ 阈值（收益率上行）
    - direction=both：|变动| ≥ 阈值（**绝对值**，任一方向波动达标即触发，2026-10-15 用户定标）
    - bp 口径与报告一致：差值 × 100 = bp（收益率以 % 计）
    返回 (是否满足, 描述文本)。任一根缺失 → 不满足。
    """
    prev, cur = last_closes
    if prev is None or cur is None:
        return False, "K线不足两根"
    # round 消除浮点尾差（如 2.1750-2.1700 = 0.0049999…×100 = 0.4999…bp，round 后 0.5bp）
    raw_bp = round((cur - prev) * 100, 6)  # 带符号：正=上行，负=下行
    if direction == "both":
        diff_bp = abs(raw_bp)
        met = diff_bp >= threshold_bp
        label = "上行" if raw_bp > 0 else ("下行" if raw_bp < 0 else "持平")
        return met, f"最新5min收盘较前一根{label} {diff_bp:.2f}bp（绝对值阈值 {threshold_bp}bp）"
    if direction == "down":
        diff_bp = round((prev - cur) * 100, 6)
        label = "下行"
    else:  # up
        diff_bp = raw_bp
        label = "上行"
    met = diff_bp >= threshold_bp
    return met, f"最新5min收盘较前一根{label} {diff_bp:.2f}bp（阈值 {threshold_bp}bp）"


def check_condition_point(last_closes: Tuple[Optional[float], Optional[float]],
                          direction: str, threshold_point: float) -> Tuple[bool, str]:
    """条件通路判定（期货价格口径）：最新一根较前一根变动达到阈值 → 命中

    - last_closes = (前一根 close_price, 最新一根 close_price)，单位为元/点
    - direction=down：前一根 − 最新一根 ≥ 阈值（价格下行）
    - direction=up：最新一根 − 前一根 ≥ 阈值（价格上行）
    - direction=both：|变动| ≥ 阈值（绝对值，任一方向波动达标即触发）
    返回 (是否满足, 描述文本)。任一根缺失 → 不满足。
    """
    prev, cur = last_closes
    if prev is None or cur is None:
        return False, "K线不足两根"
    raw = round(cur - prev, 6)  # 带符号：正=上行，负=下行
    if direction == "both":
        diff = abs(raw)
        met = diff >= threshold_point
        label = "上行" if raw > 0 else ("下行" if raw < 0 else "持平")
        return met, f"最新5min收盘价格较前一根{label} {diff:.3f}点（绝对值阈值 {threshold_point}点）"
    if direction == "down":
        diff = round(prev - cur, 6)
        label = "下行"
    else:  # up
        diff = raw
        label = "上行"
    met = diff >= threshold_point
    return met, f"最新5min收盘价格较前一根{label} {diff:.3f}点（阈值 {threshold_point}点）"


def closed_closes_series(df, now: Optional[datetime] = None):
    """取「**已收盘** K 线」的收盘值序列（时间升序、数值化后去 NaN）

    收盘列按标的回退：现券 `close_yield` → 期货 `close_price` → 通用 `close`。
    时间口径：DM API 返回**时间降序**且**含未收盘那根**（`issue_time` 为该根窗口的**结束边界**），
    故 ① 按 issue_date + issue_time **升序**排序；② 剔除 `issue_time > now` 的未收盘那根。
    无可用收盘列 / 全部无效时返回空 Series（调用方可据长度区分"开盘初期不足"与"取数失败"）。
    """
    import pandas as pd
    if df is None or len(df) == 0:
        return pd.Series(dtype="float64")
    col = next((c for c in ("close_yield", "close_price", "close") if c in df.columns), None)
    if col is None:
        return pd.Series(dtype="float64")
    d = df
    if "issue_date" in d.columns and "issue_time" in d.columns:
        d = d.copy()
        d["_bar_ts"] = pd.to_datetime(
            d["issue_date"].astype(str).str.strip() + " "
            + d["issue_time"].astype(str).str.strip(),
            errors="coerce",
        )
        d = d.sort_values("_bar_ts")
        d = d[d["_bar_ts"] <= pd.Timestamp(now if now is not None else _now())]
    return pd.to_numeric(d[col], errors="coerce").dropna()


def last2_closed_closes(df, now: Optional[datetime] = None) -> Tuple[Optional[float], Optional[float]]:
    """从 DM 返回的 K 线 DataFrame 中取「最新两根**已收盘** 5min K 线」的收盘值

    2026-10-16 修复（缺陷：条件通路整天不触发）：DM API 返回的是**时间降序**（最新在前），
    原先直接取 `series.iloc[-2]/iloc[-1]` → 等价于取"当天**最早**的两根"，与"最新两根"南辕北辙；
    且 API 会把**尚未收盘**的那根（`issue_time` 是该根窗口的**结束边界**，晚于当前时刻）一并返回。
    过滤与排序逻辑见 `closed_closes_series`。不足两根返回 (None, None)。
    """
    series = closed_closes_series(df, now)
    if len(series) < 2:
        return None, None
    return float(series.iloc[-2]), float(series.iloc[-1])


def default_fetch_last2_closes(bond_code: str) -> Tuple[Optional[float], Optional[float], str, str]:
    """轻量实时取数：拉目标标的最新两根已收盘 5min K 线的收盘值

    按代码类型分流：
    - 现券（纯数字）→ `get_bond_kline`，读 `close_yield`；
    - 国债期货（T/TF/TS/TL + 数字）→ `get_futures_kline`，读 `close_price`。

    不进 SessionStore、不写分析缓存、不产生报告（条件判定专用）。
    取数口径见 `last2_closed_closes`（时间升序 + 剔除未收盘那根）。

    返回 (前一根, 最新一根, status, note)：
    - status="ok"：两根已收盘 K 线齐备；
    - status="waiting"：接口正常但**已收盘 K 线不足两根**（开盘初期正常等待，非故障）；
    - status="error"：接口未返回数据 / 取数抛异常（真实故障）。
    """
    try:
        from bond_quant_agent.tools.data.dm_api import DM_API_Connector
        from bond_quant_agent.workflows.constants import is_futures_code

        code = str(bond_code).strip().split(".")[0]
        conn = DM_API_Connector()
        day = _now().strftime("%Y-%m-%d")
        if is_futures_code(code):
            # 国债期货：09:30 开盘；接口要求代码不带交易所后缀
            df = conn.get_futures_kline(
                security_id_list=[code.upper()],
                kline_type=2,  # 2=5分钟
                start_datetime=f"{day} 09:00:00",
                end_datetime=_now().strftime("%Y-%m-%d %H:%M:%S"),
                use_cache=False,
            )
        else:
            df = conn.get_bond_kline(
                security_id_list=[f"{code}.IB"],
                kline_type=2,  # 2=5分钟
                start_datetime=f"{day} 08:00:00",
                end_datetime=_now().strftime("%Y-%m-%d %H:%M:%S"),
                use_cache=False,
            )
        if df is None or len(df) == 0:
            return None, None, "error", "接口未返回任何 K 线数据"
        series = closed_closes_series(df)
        if len(series) < 2:
            return (None, None, "waiting",
                    f"已收盘 5min K 线仅 {len(series)} 根（开盘初期正常等待，判定需 2 根）")
        return float(series.iloc[-2]), float(series.iloc[-1]), "ok", ""
    except Exception as e:  # noqa: BLE001 - 调度线程兜底：取数失败不中断心跳
        return None, None, "error", f"取数失败：{e}"


# ---------------- 调度器 ----------------

class LoopScheduler:
    """循环调度引擎：守护线程心跳 + 周期/条件双通路判定 + 防护闸门 + 派发回调

    dispatch(dispatch_info) -> bool：由 Web 层注入的派发回调（拉起一轮 Agent 任务），
    返回是否成功；失败计数达阈值自动关闭循环状态。
    fetch_last2_closes(bond_code)：条件监测取数（可注入替身；默认走 DM API 轻量取数）。
        默认实现返回 (前一根, 最新一根, status, note)；替身可只返回 (前一根, 最新一根)。
    log_sink(type_, fields)：由 Web 层注入的日志汇（把循环事件写入项目主日志），
    未注入则静默——调度器自身只保证终端视图（_safe_print），文件侧并轨由 Web 层负责。
    """

    def __init__(self,
                 dispatch: Callable[[Dict[str, Any]], bool],
                 fetch_last2_closes: Callable[[str], Any] = None,
                 now_fn: Callable[[], datetime] = None,
                 log_sink: Callable[[str, Dict[str, Any]], None] = None):
        self.dispatch = dispatch
        self.fetch_last2_closes = fetch_last2_closes or default_fetch_last2_closes
        self.now_fn = now_fn or _now
        self.log_sink = log_sink
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._busy = threading.Event()  # 防重入：循环执行中置位
        self._lock = threading.Lock()
        # 用户手动任务执行中（Web 层设置）：与循环触发互斥，避免同一 Agent 并发对话
        self.manual_busy = False

    # ---- 日志汇（文件侧并轨：循环事件 → 项目主日志） ----

    def _emit(self, type_: str, **fields: Any) -> None:
        """把一条循环事件交给 Web 层注入的 log_sink（写入项目主日志）

        终端视图由 `_safe_print` 独立产生（Web 层 log_sink 以「不镜像终端」口径配对），
        故此处只负责文件侧并轨。日志属旁路，任何异常都不得影响调度线程。
        """
        if self.log_sink is None:
            return
        try:
            self.log_sink(type_, fields)
        except Exception:  # noqa: BLE001 - 日志旁路，不得影响调度
            pass

    # ---- 生命周期 ----

    def start(self) -> bool:
        """启动心跳线程（幂等：已在运行返回 False）"""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._run_loop, name="LoopScheduler", daemon=True,
            )
            self._thread.start()
            # 启动 ≠ 开始循环：心跳线程只是"到岗待命"，是否判定由循环状态决定
            try:
                state = loop_store.get_loop_params().get("status", "inactive")
            except Exception:  # noqa: BLE001 - 展示兜底
                state = "inactive"
            state_text = "开启（将按周期/条件自动触发）" if state == "active" else "关闭（待命中，不取数不执行）"
            _safe_print(f"[LOOP] 循环调度已就绪（心跳=监控频率，按交易时段起点锚定监控点）｜当前循环状态：{state_text}")
            self._emit("loop_lifecycle", event="调度心跳已就绪", status="active" if state == "active" else "inactive")
            return True

    def stop(self) -> None:
        """请求停止心跳（线程为守护线程，进程退出即消亡）"""
        self._stop.set()
        _safe_print("[LOOP] 循环调度心跳停止请求已发出")
        self._emit("loop_lifecycle", event="调度心跳停止请求已发出")

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def busy(self) -> bool:
        return self._busy.is_set()

    # ---- 心跳 ----

    def _seconds_to_next_tick(self) -> float:
        """距下一个监控点的秒数

        监控点 = 以「交易时段起点 + MONITOR_GRID_OFFSET_SEC（30 秒，数据冗余）」为锚、
        按监控频率（monitor_interval_min）步进的网格（**各时段各自锚定**）；
        网格上界放宽到「时段终点 + 30 秒」，使**时段末的整点桶**（如上午 12:00）也能触发；
        心跳频率即监控频率（合为一个变量）。开盘前 / 午休 / 收盘后自动落到下一时段（乃至次日）的首个监控点。
        """
        try:
            rules = (loop_store.get_loop_params() or {}).get("rules") or {}
            step_min = max(1, int(rules.get("monitor_interval_min", 5) or 5))
            sessions = list(rules.get("sessions") or []) or ["00:00-23:59"]
        except Exception:  # noqa: BLE001 - 调度兜底
            step_min, sessions = 5, ["00:00-23:59"]
        step = timedelta(minutes=step_min)
        offset = timedelta(seconds=MONITOR_GRID_OFFSET_SEC)
        now = self.now_fn()
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
        # 今天 + 明天：覆盖「收盘后 → 次日首点」的跨日跳跃
        candidates = []
        for day_offset in (0, 1):
            base = midnight + timedelta(days=day_offset)
            for s in sessions:
                win = parse_session_window(s)
                if not win:
                    continue
                start = base + timedelta(minutes=win[0]) + offset  # 时段起点 + 30 秒
                end = base + timedelta(minutes=win[1]) + offset     # 时段终点 + 30 秒（放宽：末点整点桶可触发）
                if start > now:
                    candidates.append(start)
                    continue
                nxt = start + (int((now - start) // step) + 1) * step
                if nxt <= end:  # 本时段内（含「终点 + 30 秒」）还有后续监控点
                    candidates.append(nxt)
        if not candidates:
            return 60.0  # 兜底（理论不可达）：退避一分钟
        return max(0.0, (min(candidates) - now).total_seconds())

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            try:
                if self._stop.wait(self._seconds_to_next_tick()):
                    break
                now = self.now_fn()
                try:
                    active = (loop_store.get_loop_params() or {}).get("status") == "active"
                except Exception:  # noqa: BLE001 - 打印兜底
                    active = False
                # 仅循环开启时打印监控点心跳行；循环关闭时保持安静——终端只保留正常思考/交互内容
                if active:
                    _safe_print(f"[LOOP] 🔔 心跳 {now:%Y-%m-%d %H:%M:%S}｜循环状态：开启")
                    self._emit("loop_heartbeat", at=f"{now:%Y-%m-%d %H:%M:%S}", status="active")
                self.tick()
            except Exception as e:  # noqa: BLE001 - 单点故障不拖垮调度线程
                _safe_print(f"[LOOP] 心跳异常（继续下一轮）：{e}")
                self._emit("loop_heartbeat_error", reason=str(e))
                if self._stop.wait(60):  # 异常退避：避免异常态下忙等空转
                    break

    def tick(self) -> Optional[Dict[str, Any]]:
        """一次心跳判定；命中且通过闸门派发时返回触发信息（派发成败见日志），否则 None"""
        now = self.now_fn()
        cfg = loop_store.load_config()
        lp = cfg.get("loop_params") or {}
        rules = lp.get("rules") or loop_store.DEFAULT_RULES
        runtime = loop_store.get_runtime()

        # 1. 循环状态 = 关闭 → 不做任何判定
        if lp.get("status") != "active":
            return None

        # 2. 交易时段过滤
        if not in_trading_session(now, rules.get("sessions") or []):
            return None

        # 3. 数据可用性门控：每个监控点先做一次轻量取数（取不到数据 → 报错但不退出循环）
        if self._busy.is_set():  # 上一轮未结束：本轮跳过
            runtime["skip_reason"] = "跳过·上轮未结束"
            loop_store.save_runtime(runtime)
            return None
        bond = str(rules.get("bond_code", "2600004"))
        workflow = (cfg.get("slots") or {}).get("loop_workflow", "intraday_analysis")
        workflow_label = loop_store.ALLOWED_WORKFLOWS.get(workflow, workflow)
        runtime["last_fetch_ts"] = now.isoformat(sep=" ", timespec="seconds")
        res = self.fetch_last2_closes(bond) or ()
        prev = res[0] if len(res) > 0 else None
        cur = res[1] if len(res) > 1 else None
        status = res[2] if len(res) > 2 else (
            "error" if prev is None or cur is None else "ok")
        note = res[3] if len(res) > 3 else "最新 5min K 线不可用"
        if prev is None or cur is None:
            # 区分「开盘初期已收盘 K 线不足（正常等待）」与「真实取数失败」：
            # 前者不算异常，终端用 ⏳ 提示、日志记 fetch_pending，避免每天开盘被误报成故障
            if status == "waiting":
                _safe_print(f"[LOOP] ⏳ 监控点数据未就绪（{bond}）：{note}，本轮不触发")
                log_result, event = "fetch_pending", "loop_fetch_pending"
            else:
                _safe_print(f"[LOOP] ⚠️ 监控点取数异常（{bond}）：{note}，本轮不触发")
                log_result, event = "fetch_error", "loop_fetch_error"
            # 数据不可用：留痕但不中断调度循环
            loop_store.append_log({"channel": "系统", "bond_code": bond, "workflow": workflow,
                                   "workflow_label": workflow_label, "result": log_result,
                                   "detail": note})
            self._emit(event, bond_code=bond, workflow=workflow,
                       workflow_label=workflow_label, reason=note)
            runtime["cond_satisfied"] = False
            loop_store.save_runtime(runtime)
            return None

        # 4. 数据可用 → 判整点；是整点则执行工作流，否则判条件（现券收益率 bp / 期货价格点）
        period = rules.get("period", "hourly")
        hit_period, bucket = check_period_hit(now, period, runtime.get("period_bucket"))
        reason, cond_desc = "", ""
        if hit_period:
            reason = "周期通路"
        else:
            cond_type = rules.get("cond_type", "close_change_bp")
            if cond_type != "off":
                instrument = loop_store.WORKFLOW_INSTRUMENT.get(workflow, "bond")
                direction = rules.get("cond_direction", "down")
                if instrument == "futures":
                    met, desc = check_condition_point(
                        (prev, cur),
                        direction,
                        float(rules.get("cond_threshold_point", 0.005) or 0.005),
                    )
                else:
                    met, desc = check_condition_hit(
                        (prev, cur),
                        direction,
                        float(rules.get("cond_threshold_bp", 0.5) or 0.5),
                    )
                cond_desc = desc
                # 边缘触发：仅「不满足 → 满足」瞬间触发；缺数据视为不满足（复位）
                if met and not runtime.get("cond_satisfied"):
                    reason = "条件通路"
                runtime["cond_satisfied"] = bool(met)

        # 5. 闸门校验（冷却 / 单日上限 / 防重入 / 手动任务互斥）
        if not reason:
            loop_store.save_runtime(runtime)
            return None

        gate = self._check_gates(now, rules, runtime)
        if gate is not None:
            runtime["skip_reason"] = gate
            loop_store.save_runtime(runtime)
            _safe_print(f"[LOOP] 触发受闸门拦截：{gate}")
            # 拦截留痕（2026-10-16）：写触发日志（result=skipped + 原因 + 时刻），
            # 避免以后只能靠"粘性 skip_reason"去猜"何时被何原因拦下"
            loop_store.append_log({
                "triggered_at": now.strftime("%Y-%m-%d %H:%M:%S"),
                "channel": reason, "cond_desc": cond_desc, "bond_code": bond,
                "workflow": workflow, "workflow_label": workflow_label,
                "result": "skipped", "skip_reason": gate,
            })
            self._emit("loop_skipped", triggered_at=now.strftime("%Y-%m-%d %H:%M:%S"),
                       channel=reason, cond_desc=cond_desc, bond_code=bond,
                       workflow=workflow, workflow_label=workflow_label, skip_reason=gate)
            return None

        # 6. 派发执行
        # 占桶延后到此：仅当闸门放行、真正派发时才记录本桶，避免闸门拦截（冷却中 /
        # 用户任务执行中）把整点桶提前吞掉，导致本小时后续监控点被去重、整点分析丢失。
        if hit_period and bucket is not None:
            runtime["period_bucket"] = bucket
        info = {
            "triggered_at": now.strftime("%Y-%m-%d %H:%M:%S"),
            "channel": reason,
            "cond_desc": cond_desc,
            "bond_code": bond,
            "workflow": workflow,
            "workflow_label": workflow_label,
        }
        prompt = self._build_prompt(info)
        _safe_print(f"[LOOP] 循环触发（{reason}）→ {workflow_label} {bond}，派发 Agent 任务…")
        self._busy.set()
        ok = False
        try:
            ok = bool(self.dispatch({**info, "prompt": prompt}))
        except Exception as e:  # noqa: BLE001 - 派发异常记失败，不中断心跳
            _safe_print(f"[LOOP] 派发异常：{e}")
            ok = False
        finally:
            self._busy.clear()

        # 触发记录 + 计数 + 失败自停
        day = now.strftime("%Y-%m-%d")
        if runtime.get("day") != day:
            runtime["day"] = day
            runtime["day_count"] = 0
        runtime["day_count"] = int(runtime.get("day_count", 0)) + 1
        runtime["last_exec_ts"] = now.isoformat(sep=" ", timespec="seconds")
        if ok:
            runtime["consec_failures"] = 0
        else:
            runtime["consec_failures"] = int(runtime.get("consec_failures", 0)) + 1
        loop_store.save_runtime(runtime)
        loop_store.append_log({**info, "result": "ok" if ok else "failed"})
        self._emit("loop_trigger", **{**info, "result": "ok" if ok else "failed"})

        if not ok and runtime["consec_failures"] >= MAX_CONSECUTIVE_FAILURES:
            loop_store.set_loop_state(False)
            loop_store.append_log({
                "channel": "系统", "bond_code": bond, "workflow": workflow,
                "result": f"auto_stopped（连续失败 {runtime['consec_failures']} 次）",
            })
            _safe_print(f"[LOOP] 连续失败 {runtime['consec_failures']} 次，已自动关闭循环状态")
            self._emit("loop_auto_stopped", bond_code=bond, workflow=workflow,
                       workflow_label=workflow_label, failures=runtime["consec_failures"])
        return info

    # ---- 闸门 ----

    def _check_gates(self, now: datetime, rules: Dict[str, Any],
                     runtime: Dict[str, Any]) -> Optional[str]:
        """防护闸门：返回拦截原因文本；放行返回 None"""
        # 防重入：上一轮循环执行未结束
        if self._busy.is_set():
            return "跳过·上轮未结束"
        # 用户手动任务执行中（与循环触发互斥，避免同一 Agent 并发对话）
        if self.manual_busy:
            return "跳过·用户任务执行中"
        # 触发冷却
        cooldown = float(rules.get("cooldown_min", 30) or 0)
        last_exec = runtime.get("last_exec_ts")
        if cooldown > 0 and last_exec:
            elapsed = (now - datetime.fromisoformat(last_exec)).total_seconds() / 60
            if elapsed < cooldown:
                return f"跳过·冷却中（距上次执行 {elapsed:.0f} 分钟 < {cooldown:.0f} 分钟）"
        # 单日触发上限（费用护栏）
        day = now.strftime("%Y-%m-%d")
        count = int(runtime.get("day_count", 0)) if runtime.get("day") == day else 0
        limit = int(rules.get("daily_limit", 20) or 20)
        if count >= limit:
            return f"跳过·单日上限（今日已触发 {count} 次，上限 {limit} 次）"
        return None

    # ---- 派发指令 ----

    @staticmethod
    def _build_prompt(info: Dict[str, Any]) -> str:
        """预置指令模板（自动轮次拉起 Agent 的用户输入）

        2026-10-19 用户定标：循环轮的报告必须**独立成篇**——**保留上下文**（LLM 仍能
        通过上下文窗口看到此前的报告），但**不得续写上一版**（实测缺陷：多轮累积下报告
        逐轮膨胀、连续两篇相似比高达 0.57~0.70，模型把新一轮当成"更新上一版"在写）；
        须在通读上次报告观点的基础上**重新独立撰写**，并在「核心结论」处**着重说明本轮
        观点较上一次是延续还是变化**（当日首轮则注明系首次分析）。
        """
        base = (
            f"对 {info['bond_code']} 执行{info['workflow_label']}"
            f"（🔁 循环触发·{info['channel']}，use_cache=False 拉新数据）"
        )
        if info.get("cond_desc"):
            base += f"。触发原因：{info['cond_desc']}"
        base += (
            "。要求：本轮是一篇**独立完整的报告**——请严格按模板重新完整撰写本篇，"
            "不要续写上一版、不要把上一版的段落或表格当作本文的底稿（每篇按本轮拉取的数据独立成文）。"
            "你已经能在上下文中看到此前各轮的报告：请在通读其观点的基础上独立研判，"
            "并在「核心结论」中明确写出本轮观点相较上一次是**延续还是发生了变化**（并给出依据）；"
            "若本日为首次分析、此前无可比报告，则注明系首次分析。"
        )
        return base
