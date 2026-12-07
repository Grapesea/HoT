"""命令行入口：``python -m harness --help``。"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from . import datasets, layout
from .policy import Policy
from .runner import Runner, build_context, run_dataset

DEFAULT_RUNS = layout.ROOT / "harness" / "runs"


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
