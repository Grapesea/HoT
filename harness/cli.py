"""命令行入口：``python -m harness --help``。"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from . import datasets, layout
from .contracts import Question
from .datasets.aqua import normalise_options
from .policy import Policy
from .runner import Runner, build_context, run_dataset

DEFAULT_RUNS = layout.ROOT / "harness" / "runs"
DEFAULT_AGENT_POLICY = layout.ROOT / "harness" / "configs" / "p14_agent_live.json"


def _load_questions(policy: Policy, split: str | None):
    split = split or policy.dataset.get("split", "test")
    path = policy.dataset.get("path")
    questions = (datasets.aqua.load(layout.resolve(path), split=split)
                 if path else datasets.aqua.load_repo(split))
    return questions


def command_run(args) -> int:
    policy = Policy.load(args.policy)
    questions = _load_questions(policy, args.split)
    if args.out:
        out_dir = Path(args.out)
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_dir = DEFAULT_RUNS / f"{policy.name}_{stamp}"
    try:
        summary = run_dataset(policy, questions, out_dir, limit=args.limit,
                              resume=not args.no_resume, verbose=not args.quiet)
    except FileNotFoundError as exc:
        raise SystemExit(f"缺少数据产物：{exc}") from exc
    payload = {k: v for k, v in summary.items()
               if k in ("name", "questions", "correct", "accuracy", "sources",
                        "tokens", "calls", "fallback_events", "cost_known")}
    payload["out"] = str(out_dir)
    payload["mock_components"] = summary.get("manifest", {}).get("mock_components", [])
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def command_demo(args) -> int:
    policy = Policy.load(args.policy)
    questions = _load_questions(policy, args.split)
    target = next((q for q in questions if q.row == args.question), None)
    if target is None:
        raise SystemExit(f"找不到第 {args.question} 题")
    ctx = build_context(policy)
    try:
        result = Runner(policy, ctx).run_question(target)
    finally:
        ctx.close()
    print(format_result(target, result))
    return 0


def format_result(question, result) -> str:
    lines = [f"题号 {question.id}    gold={question.gold}", ""]
    lines.append(f"{'阶段':<11}{'状态':<15}{'答案':<7}{'关键指标':<40}{'token':>8}{'调用':>6}")
    lines.append("-" * 88)
    for stage in result.stages:
        metrics = stage.get("confidence") or {}
        keys = [k for k in ("counts", "top1_share", "margin", "max_path_score") if k in metrics]
        brief = " ".join(f"{k}={_fmt(metrics[k])}" for k in keys)
        if not brief and stage.get("errors"):
            brief = "!" + str(stage["errors"][0])
        lines.append(
            f"{stage['stage']:<11}{stage.get('status', ''):<15}"
            f"{str(stage.get('answer')):<7}{brief[:38]:<40}"
            f"{_num((stage.get('tokens') or {}).get('total', 0)):>8}"
            f"{stage.get('calls', 0):>6}"
        )
    lines.append("-" * 88)
    verdict = "✓ 正确" if result.correct else "✗ 错误"
    lines.append(f"最终答案 {result.answer}（来自 {result.source}）   gold={result.gold}   {verdict}")
    if result.fallbacks:
        lines.append("回退记录：" + "；".join(result.fallbacks))
    return "\n".join(lines)


def format_agent_result(result) -> str:
    """展示交互 Agent 的模型推理轨迹、最终回复与结构化答案。"""
    stage = result.stages[-1] if result.stages else {}
    extra = stage.get("extra") or {}
    reasoning = str(extra.get("reasoning") or "").strip()
    content = str(extra.get("content") or "").strip()
    lines = ["", "=" * 80, "Agent 推理", "=" * 80]
    if reasoning:
        lines.extend(["", "【模型思维链】", reasoning])
    else:
        lines.extend(["", "【模型未返回独立思维链；以下为最终生成内容】", content or "（空）"])
    if reasoning and content:
        lines.extend(["", "【模型最终回复】", content])
    lines.extend([
        "",
        "-" * 80,
        f"最终答案：{result.answer if result.answer is not None else '未提取到有效答案'}",
        f"阶段状态：{stage.get('status', 'none')}    模型：{extra.get('model') or 'unknown'}",
        f"token：{result.total_tokens:,}    调用：{result.total_calls}    耗时：{result.elapsed_ms} ms",
    ])
    if stage.get("errors"):
        lines.append("错误：" + "；".join(str(item) for item in stage["errors"]))
    return "\n".join(lines)


def _make_question(text: str, options: list[str] | None, number: int) -> Question:
    normalised = normalise_options(options or [])
    return Question(
        id=f"interactive_{number:04d}",
        text=text.strip(),
        options=normalised or None,
    )


def command_agent(args) -> int:
    policy = Policy.load(args.policy)
    try:
        ctx = build_context(policy)
    except Exception as exc:
        raise SystemExit(f"Agent 初始化失败：{type(exc).__name__}: {exc}") from exc
    runner = Runner(policy, ctx)
    number = 1
    try:
        if args.ask:
            question = _make_question(args.ask, args.option, number)
            print("Agent 正在推理，请稍候……", flush=True)
            print(format_agent_result(runner.run_question(question)))
            return 0

        print("交互式 Agent 已启动。输入 /quit 退出。")
        print("输入一个问题；随后逐个输入选项（如 A) 21），直接回车开始推理。\n")
        while True:
            try:
                text = input("问题> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if text.lower() in {"/quit", "/exit", "quit", "exit"}:
                break
            if not text:
                continue

            options: list[str] = []
            while True:
                try:
                    option = input(f"选项 {chr(ord('A') + len(options))}> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    option = ""
                if not option:
                    break
                options.append(option)
                if len(options) == 5:
                    break

            question = _make_question(text, options, number)
            number += 1
            print("Agent 正在推理，请稍候……", flush=True)
            try:
                print(format_agent_result(runner.run_question(question)), flush=True)
            except Exception as exc:
                print(f"本轮运行失败：{type(exc).__name__}: {exc}", flush=True)
            print()
    finally:
        ctx.close()
    return 0


def command_ui(args) -> int:
    from .ui import run_ui

    return run_ui(args)


def _fmt(value):
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, dict):
        items = list(value.items())[:3]
        return "{" + ",".join(f"{k}:{v}" for k, v in items) + "}"
    return str(value)


def _num(value):
    return f"{value:,}" if isinstance(value, int) else str(value)


def command_eval(args) -> int:
    path = Path(args.run) / "summary.json"
    if not path.exists():
        raise SystemExit(f"{path} 不存在")
    print(path.read_text(encoding="utf-8"))
    return 0


def command_compare(args) -> int:
    from .eval import compare_runs

    print(json.dumps(compare_runs(args.a, args.b), ensure_ascii=False, indent=2))
    return 0


def command_policies(args) -> int:
    root = layout.ROOT / "harness" / "configs"
    for path in sorted(root.glob("*.json")):
        policy = Policy.load(path)
        steps = " → ".join(step.id for step in policy.steps)
        print(f"{path.name:<22} {policy.name:<16} {steps}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m harness", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="按策略跑一个数据集")
    run.add_argument("--policy", required=True)
    run.add_argument("--split", default=None)
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--out", default=None)
    run.add_argument("--no-resume", action="store_true")
    run.add_argument("--quiet", action="store_true")
    run.set_defaults(func=command_run)

    demo = sub.add_parser("demo", help="单题演示，打印完整决策轨迹")
    demo.add_argument("--policy", required=True)
    demo.add_argument("--question", type=int, required=True)
    demo.add_argument("--split", default=None)
    demo.set_defaults(func=command_demo)

    agent = sub.add_parser("agent", help="交互式输入问题，展示模型推理轨迹")
    agent.add_argument("--policy", default=str(DEFAULT_AGENT_POLICY))
    agent.add_argument("--ask", help="一次性输入问题，不进入交互循环")
    agent.add_argument("--option", action="append", default=[],
                       help="选择题选项，可重复，例如 --option 'A) 21'")
    agent.set_defaults(func=command_agent)

    ui = sub.add_parser("ui", help="终端交互前端：输入题目并切换执行路由")
    ui.add_argument("--route", default="1",
                    help="初始路由编号或名称，默认 1=agent")
    ui.add_argument("--ask", help="单次输入在线问题，不进入交互循环")
    ui.add_argument("--option", action="append", default=[],
                    help="选择题选项，可重复，例如 --option 'A) 21'")
    ui.add_argument("--question", type=int,
                    help="回放路由使用的 AQuA test 题号")
    ui.set_defaults(func=command_ui)

    show = sub.add_parser("eval", help="打印一次运行的 summary")
    show.add_argument("--run", required=True)
    show.set_defaults(func=command_eval)

    compare = sub.add_parser("compare", help="两次运行的配对比较（McNemar）")
    compare.add_argument("--a", required=True)
    compare.add_argument("--b", required=True)
    compare.set_defaults(func=command_compare)

    listing = sub.add_parser("policies", help="列出内置策略")
    listing.set_defaults(func=command_policies)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
