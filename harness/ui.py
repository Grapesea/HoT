"""HoT Harness 终端前端：输入题目、切换路由并展示执行结果。"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from . import datasets, layout
from .contracts import Question
from .datasets.aqua import normalise_options
from .policy import Policy
from .runner import HarnessResult, Runner, build_context

try:  # Rich 只影响展示；缺失时自动退回基础终端输出。
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
except ImportError:  # pragma: no cover - 当前开发环境已安装 Rich。
    Console = None
    Panel = Table = Text = None


@dataclass(frozen=True)
class Route:
    number: int
    key: str
    label: str
    mode: str
    policy: str
    description: str


ROUTES = (
    Route(1, "agent", "单 Agent + 思维链", "live",
          "harness/configs/p14_agent_live.json", "一次 Qwen3 调用，展示 reasoning 和最终答案"),
    Route(2, "sc", "Self-Consistency ×3", "live",
          "harness/configs/p15_sc_live.json", "三路独立作答并多数投票"),
    Route(3, "cascade", "SC → Debate 自适应", "live",
          "harness/configs/p16_sc_debate_live.json", "三路无共识时升级为三角色辩论"),
    Route(4, "debate", "Multi-Agent Debate", "live",
          "harness/configs/p17_debate_live.json", "三个角色、两轮交叉质证"),
    Route(5, "greedy", "Greedy 回放", "replay",
          "harness/configs/p0_greedy.json", "AQuA 单路径基线"),
    Route(6, "sc10", "SC@10 回放", "replay",
          "harness/configs/p1_sc10.json", "十路采样多数投票"),
    Route(7, "verify", "SC + ThinkPRM 回放", "replay",
          "harness/configs/p2_verify_real.json", "用真实评分产物重排路径"),
    Route(8, "cascade_real", "真实自适应级联回放", "replay",
          "harness/configs/p3_cascade_real.json", "SC@10、验证与辩论门控"),
    Route(9, "debate_replay", "Debate 2048 回放", "replay",
          "harness/configs/p4_debate_2048.json", "预生成三角色两轮辩论"),
    Route(10, "ircot", "IRCoT 回放", "replay",
          "harness/configs/p6_ircot.json", "交错检索推理的 AQuA 预测"),
    Route(11, "fusion", "多来源融合回放", "replay",
          "harness/configs/p13_hetero_light.json", "SC、IRCoT 与 Debate 路径级融合"),
)


def get_route(selector: str | int) -> Route:
    value = str(selector).strip().lower()
    for route in ROUTES:
        if value in (str(route.number), route.key):
            return route
    choices = ", ".join(f"{route.number}={route.key}" for route in ROUTES)
    raise ValueError(f"未知路由 {selector!r}；可用：{choices}")


def build_live_question(text: str, options: list[str] | None, number: int) -> Question:
    normalised = normalise_options(options or [])
    return Question(
        id=f"ui_{number:04d}",
        text=text.strip(),
        options=normalised or None,
    )


def _load_questions(policy: Policy) -> list[Question]:
    split = str(policy.dataset.get("split", "test"))
    path = policy.dataset.get("path")
    if path:
        return datasets.aqua.load(layout.resolve(path), split=split)
    return datasets.aqua.load_repo(split)


def _fmt_metric(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, dict):
        return ", ".join(f"{key}:{count}" for key, count in value.items())
    return str(value)


def _stage_metrics(stage: dict[str, Any]) -> str:
    confidence = stage.get("confidence") or {}
    parts = [
        f"{key}={_fmt_metric(confidence[key])}"
        for key in ("counts", "top1_share", "margin", "max_path_score")
        if key in confidence
    ]
    if not parts and stage.get("errors"):
        parts.append(str(stage["errors"][0]))
    return "  ".join(parts) or "-"


def _route_table(console: Any, current: Route | None = None) -> None:
    table = Table(title="路由列表", title_style="bold bright_cyan", box=None,
                  header_style="bold white", padding=(0, 1))
    table.add_column("#", justify="right", style="bold bright_cyan", width=3)
    table.add_column("模式", width=8)
    table.add_column("路由", style="bold")
    table.add_column("说明", style="dim")
    for route in ROUTES:
        mode = "[bold green]在线[/]" if route.mode == "live" else "[bold yellow]回放[/]"
        label = f"● {route.label}" if current and route == current else route.label
        table.add_row(str(route.number), mode, label, route.description)
    console.print(table)


def _banner(console: Any, route: Route) -> None:
    title = Text("HoT Harness Console", style="bold white")
    subtitle = Text(
        f"{route.number:02d}  {route.label}  |  "
        f"{'任意 prompt' if route.mode == 'live' else 'AQuA 题号回放'}",
        style="bright_cyan",
    )
    console.print(Panel.fit(Text.assemble(title, "\n", subtitle), border_style="bright_cyan",
                            padding=(0, 2)))


def _show_help(console: Any) -> None:
    console.print(Panel(
        "[bold]/route N[/]  切换路由，例如 [cyan]/route 3[/]\n"
        "[bold]/routes[/]   显示全部路由\n"
        "[bold]/clear[/]    清屏并重绘当前路由\n"
        "[bold]/quit[/]     退出\n\n"
        "在线路由输入任意问题，选项可留空。回放路由输入 AQuA test 题号。",
        title="命令", border_style="blue", padding=(0, 1),
    ))


def _show_result(console: Any, route: Route, question: Question,
                 result: HarnessResult) -> None:
    console.print()
    summary = Table.grid(padding=(0, 2))
    summary.add_column(style="bold bright_cyan")
    summary.add_column()
    summary.add_row("路由", route.label)
    summary.add_row("输入", question.id)
    summary.add_row("来源", result.source)
    summary.add_row("成本", f"{result.total_tokens:,} token / {result.total_calls} calls")
    console.print(Panel(summary, title="运行摘要", border_style="cyan", padding=(0, 1)))

    stages = Table(title="执行轨迹", title_style="bold", header_style="bold white",
                   border_style="bright_black", show_lines=False)
    stages.add_column("阶段", style="bold")
    stages.add_column("状态")
    stages.add_column("答案", justify="center")
    stages.add_column("关键指标")
    stages.add_column("Token", justify="right")
    stages.add_column("调用", justify="right")
    for stage in result.stages:
        status = str(stage.get("status", ""))
        status_text = (f"[green]{status}[/]" if status == "ok" else
                       f"[yellow]{status}[/]" if status == "skipped" else
                       f"[red]{status}[/]")
        tokens = int((stage.get("tokens") or {}).get("total", 0) or 0)
        stages.add_row(
            str(stage.get("stage", "")), status_text,
            str(stage.get("answer") if stage.get("answer") is not None else "-"),
            _stage_metrics(stage), f"{tokens:,}", str(stage.get("calls", 0)),
        )
    console.print(stages)

    for stage in result.stages:
        extra = stage.get("extra") or {}
        reasoning = str(extra.get("reasoning") or "").strip()
        content = str(extra.get("content") or "").strip()
        if reasoning:
            console.print(Panel(Text(reasoning), title="模型思维链", border_style="blue",
                                padding=(0, 1)))
        if content and reasoning:
            console.print(Panel(Text(content), title="模型最终回复", border_style="magenta",
                                padding=(0, 1)))

    for stage in result.stages:
        path_rows = stage.get("paths") or []
        if not path_rows:
            continue
        paths = Table(title=f"候选路径 · {stage.get('stage', '')}", title_style="bold",
                      header_style="bold white", border_style="bright_black")
        paths.add_column("路径")
        paths.add_column("答案", justify="center")
        paths.add_column("分数", justify="right")
        paths.add_column("字符", justify="right")
        paths.add_column("Token", justify="right")
        for path in path_rows:
            paths.add_row(
                str(path.get("path_id", "")),
                str(path.get("answer") if path.get("answer") is not None else "-"),
                "-" if path.get("score") is None else f"{float(path['score']):.4f}",
                str(path.get("chars", 0)), str(path.get("tokens") or "-"),
            )
        console.print(paths)

    answer = result.answer if result.answer is not None else "未形成有效答案"
    verdict = ""
    if question.gold:
        verdict = "  [green]✓ 正确[/]" if result.correct else "  [red]✗ 错误[/]"
    console.print(Panel(
        f"[bold bright_green]{answer}[/]{verdict}\n"
        f"[dim]来源：{result.source}  |  gold：{question.gold or '未提供'}  |  "
        f"耗时：{result.elapsed_ms} ms[/]",
        title="最终结果", border_style="green" if result.answer is not None else "red",
        padding=(0, 2),
    ))
    if result.fallbacks:
        console.print(Panel("\n".join(result.fallbacks), title="回退记录",
                            border_style="yellow", padding=(0, 1)))


def _execute(console: Any, route: Route, text: str, options: list[str] | None,
             number: int) -> HarnessResult:
    if route.key in {"sc", "cascade", "debate"} and len(options or []) < 2:
        raise ValueError("该在线路由只支持 A-E 选择题，请至少输入两个选项")
    policy = Policy.load(route.policy)
    ctx = build_context(policy)
    try:
        if route.mode == "replay":
            try:
                row = int(text.strip())
            except ValueError as exc:
                raise ValueError("回放路由需要输入 AQuA test 题号，例如 114") from exc
            question = next((item for item in _load_questions(policy) if item.row == row), None)
            if question is None:
                raise ValueError(f"找不到 AQuA test 第 {row} 题")
        else:
            question = build_live_question(text, options, number)

        runner = Runner(policy, ctx)
        with console.status(f"[bold bright_cyan]{route.label}[/] 正在运行……", spinner="dots"):
            result = runner.run_question(question)
        _show_result(console, route, question, result)
        return result
    finally:
        ctx.close()


def _interactive(console: Any, route: Route) -> int:
    _banner(console, route)
    _route_table(console, route)
    console.print("[dim]输入 /help 查看命令；每题结束后可继续输入。[/]\n")
    number = 1
    while True:
        try:
            prompt_label = "Prompt / 题目" if route.mode == "live" else "AQuA 题号"
            console.print(f"[bold bright_cyan]{route.label}[/]  [dim]路由 {route.number}[/]")
            text = console.input(f"[bold cyan]{prompt_label} › [/]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]已退出。[/]")
            return 0

        lowered = text.lower()
        if lowered in {"/quit", "/exit", "quit", "exit"}:
            return 0
        if lowered in {"/help", "help", "?"}:
            _show_help(console)
            continue
        if lowered == "/routes":
            _route_table(console, route)
            continue
        if lowered == "/clear":
            console.clear()
            _banner(console, route)
            continue
        if lowered.startswith("/route ") or re.fullmatch(r"/\d+", lowered):
            selector = text[7:].strip() if lowered.startswith("/route ") else text[1:]
            try:
                route = get_route(selector)
                console.print(f"[green]已切换：[/][bold]{route.number}. {route.label}[/]")
                console.print(f"[dim]{route.description}[/]\n")
            except ValueError as exc:
                console.print(f"[red]{exc}[/]")
            continue
        if not text:
            continue

        options: list[str] = []
        if route.mode == "live":
            option_hint = ("至少输入两个选项，直接回车开始"
                           if route.key in {"sc", "cascade", "debate"}
                           else "可选，直接回车开始")
            for index in range(5):
                letter = chr(ord("A") + index)
                try:
                    option = console.input(
                        f"[bright_magenta]选项 {letter}[/] [dim]({option_hint})[/] › "
                    ).strip()
                except (EOFError, KeyboardInterrupt):
                    option = ""
                if not option:
                    break
                options.append(option)

        try:
            _execute(console, route, text, options, number)
            number += 1
        except Exception as exc:
            console.print(Panel(f"[red]{type(exc).__name__}: {exc}[/]", title="运行失败",
                                border_style="red"))
        console.print()


def _plain_execute(route: Route, value: str, options: list[str], number: int) -> None:
    from .cli import format_agent_result, format_result

    policy = Policy.load(route.policy)
    ctx = build_context(policy)
    try:
        if route.mode == "replay":
            question = next((q for q in _load_questions(policy) if q.row == int(value)), None)
            if question is None:
                raise ValueError(f"找不到 AQuA test 第 {value} 题")
        else:
            question = build_live_question(value, options, number)
        result = Runner(policy, ctx).run_question(question)
        if any((stage.get("extra") or {}).get("reasoning") for stage in result.stages):
            print(format_agent_result(result))
        else:
            print(format_result(question, result))
    finally:
        ctx.close()


def _plain_ui(args: Any, route: Route) -> int:
    """Rich 不可用时的最小回退界面。"""

    print(f"HoT Harness Console | 当前路由 {route.number}. {route.label}")
    print("可用路由：" + ", ".join(f"{item.number}={item.key}" for item in ROUTES))
    if args.question is not None or args.ask:
        value = str(args.question if route.mode == "replay" else args.ask or "")
        try:
            _plain_execute(route, value, list(args.option or []), 1)
            return 0
        except Exception as exc:
            print(f"{type(exc).__name__}: {exc}")
            return 1
    current = route
    number = 1
    while True:
        try:
            value = input(f"[{current.key}] {'题目' if current.mode == 'live' else 'AQuA 题号'}> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if value.lower() in {"/quit", "quit", "exit"}:
            break
        if value.lower().startswith("/route "):
            try:
                current = get_route(value[7:].strip())
                print(f"已切换到 {current.number}. {current.label}")
            except ValueError as exc:
                print(exc)
            continue

        try:
            options = []
            if current.mode == "live":
                for index in range(5):
                    option = input(f"选项 {chr(ord('A') + index)}> ").strip()
                    if not option:
                        break
                    options.append(option)
            _plain_execute(current, value, options, number)
            number += 1
        except Exception as exc:
            print(f"{type(exc).__name__}: {exc}")
    return 0


def run_ui(args: Any) -> int:
    try:
        route = get_route(args.route)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    if Console is None:
        return _plain_ui(args, route)

    console = Console()
    if args.question is not None or args.ask:
        text = str(args.question if route.mode == "replay" else args.ask or "")
        if not text:
            raise SystemExit("在线路由需要通过 --ask 输入问题")
        try:
            _execute(console, route, text, list(args.option or []), 1)
        except Exception as exc:
            console.print(Panel(f"[red]{type(exc).__name__}: {exc}[/]", title="运行失败",
                                border_style="red"))
            return 1
        return 0
    return _interactive(console, route)
