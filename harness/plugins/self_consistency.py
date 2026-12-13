"""Self-Consistency 插件：多条推理路径 + 多数投票。

两种数据来源，对上层完全等价：

- ``archive``：回放已存档的 ``runs/paper_aqua_test254_seed42/summary.json``。
  存档里只有**答案**没有原文（``paths_gpu*.jsonl`` 被 .gitignore 排除），
  因此回放得到的是"答案级"路径，足够复现准确率，但无法送 verifier 打分。
- ``live``：真机生成。提示词、示例、采样参数全部复用 SC 模块的实现
  （``self_consistency.generate.make_prompt`` + ``parser.TargetChoiceParser``），保证可比。
"""
from __future__ import annotations

import json
import re
import sys
from typing import Any

from .. import layout
from ..contracts import Path, Question, StageOutcome, vote

SC_DIR = "self-consistency"
PROMPT_ID = "sc_4shot_t14"
# 与 self-consistency/runs/paper_aqua_test254_seed42/config.json 一致
SAMPLED = {"temperature": 0.7, "top_p": 1.0, "top_k": 40, "max_tokens": 32768}
EXAMPLE_FILE = "self-consistency/data/aqua_paper_table14.json"
_FINAL_INSTRUCTION = (
    "Solve the target question step by step. End with a separate line exactly: "
    "The answer is (x)."
)
_LIVE_CHOICE = re.compile(
    r"(?:最终答案|正确答案|答案|应选|选择|选)\s*(?:是|为|:|：)?\s*[\(（]?\s*([A-E])"
    r"|\bFINAL\s*:\s*[\(（]?\s*([A-E])",
    re.I,
)


def _ensure_import_path() -> None:
    root = str(layout.resolve(SC_DIR))
    if root not in sys.path:
        sys.path.insert(0, root)


def _parser(prompt: str):
    _ensure_import_path()
    from self_consistency.parser import TargetChoiceParser

    return TargetChoiceParser(prompt)


def _live_choice(text: str, options: dict[str, str], finish_reason: str = "stop"):
    """解析交互模型常见的中英文结论，同时保留原 AQuA parser 作为首选。"""
    _ensure_import_path()
    from self_consistency.parser import Decision, clean, parse_end

    if finish_reason == "length":
        return Decision(None, "length_limit")
    cleaned = clean(text)
    decision = parse_end(cleaned, options)
    if decision.answer:
        return decision
    matches = list(_LIVE_CHOICE.finditer(cleaned))
    if matches:
        answer = next(value for value in matches[-1].groups() if value).upper()
        if answer in options:
            return Decision(answer, "explicit_choice", cleaned[-180:])
    return decision


class ScArchive:
    """回放存档答案。"""

    kind = "archive"

    def __init__(self, path: str):
        self.path = layout.resolve(path)
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.cases = {int(case["index"]): case for case in payload["cases"]}
        self.reference_metrics = payload.get("metrics", {})
        self.fingerprint = layout.sha256_file(self.path)

    def run(self, question: Question, params: dict[str, Any]) -> StageOutcome:
        case = self.cases.get(question.row)
        if case is None:
            return StageOutcome(stage="self_consistency", kind="reasoner", ok=False,
                                status="error", errors=[f"存档里没有第 {question.row} 题"])
        greedy = params.get("mode") == "greedy"
        if greedy:
            answers = [case["greedy"]]
        else:
            n = int(params.get("n", 0))
            answers = list(case["samples"][:n])
        if not answers:
            return StageOutcome(stage="self_consistency", kind="reasoner", ok=False,
                                status="error", errors=["n 必须 >= 1"])
        paths = [
            Path(path_id=f"sc_{index:02d}", reasoning="", answer=answer,
                 prompt_id=PROMPT_ID, stage="self_consistency")
            for index, answer in enumerate(answers)
        ]
        stats = vote(paths)
        return StageOutcome(
            stage="self_consistency", kind="reasoner", ok=True,
            paths=paths, answer=stats["answer"], confidence=stats,
            tokens={}, calls=len(paths), cost_known=False,
            extra={"source": "archive", "answers": answers,
                   "n": len(answers), "greedy": greedy},
        )


class ScCandidates:
    """读取导出的候选文件（每题含完整推理原文）。

    格式（见 harness/README.md §13 任务卡 A）：

        {"id": "aqua_test_0163", "question": "...", "options": {...},
         "paths": [{"path_id": "sc_00", "prompt_id": "sc_4shot_t14",
                    "reasoning": "<原文>", "answer": "D", "output_tokens": 812}, ...]}

    与 ``ScArchive`` 的区别：这个有推理原文，所以可以送 verifier、可以预演切分、
    可以算逐题成本；存档那边只有答案字母。
    """

    kind = "candidates"

    def __init__(self, path: str, split: str = "test"):
        self.path = layout.resolve(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"找不到候选文件：{self.path}（先按任务卡 A 导出）")
        self.items: dict[str, dict] = {}
        self.by_row: dict[int, dict] = {}
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            question_id = row.get("id")
            if not question_id:
                row_number = int(row.get("row", -1))
                question_id = f"aqua_{split}_{row_number:04d}"
            self.items[question_id] = row
            tail = question_id.rsplit("_", 1)[-1]
            if tail.isdigit():
                self.by_row[int(tail)] = row
        self.fingerprint = layout.sha256_file(self.path)

    def _row(self, question: Question) -> dict | None:
        return self.items.get(question.id) or self.by_row.get(question.row)

    def run(self, question: Question, params: dict[str, Any]) -> StageOutcome:
        row = self._row(question)
        if row is None:
            return StageOutcome(stage="self_consistency", kind="reasoner", ok=False,
                                status="error",
                                errors=[f"候选文件里没有 {question.id}"])
        raw_paths = list(row.get("paths") or [])
        limit = params.get("n")
        if limit:
            raw_paths = raw_paths[: int(limit)]
        if not raw_paths:
            return StageOutcome(stage="self_consistency", kind="reasoner", ok=False,
                                status="error", errors=["候选为空"])
        paths: list[Path] = []
        completion_tokens = 0
        for index, item in enumerate(raw_paths):
            text = item.get("reasoning") or item.get("text") or ""
            tokens = item.get("output_tokens") or item.get("tokens") or 0
            completion_tokens += int(tokens or 0)
            paths.append(Path(
                path_id=item.get("path_id") or f"sc_{index:02d}",
                reasoning=text,
                answer=_normalise_answer(item.get("answer")),
                prompt_id=item.get("prompt_id") or PROMPT_ID,
                stage="self_consistency",
                meta={"tokens": tokens or None},
            ))
        stats = vote(paths)
        tokens: dict[str, int] = {}
        if completion_tokens:
            # 候选文件只有输出 token；输入 token 未导出，因此 total 只做下界估计
            tokens = {"completion": completion_tokens}
        return StageOutcome(
            stage="self_consistency", kind="reasoner", ok=True, status="ok",
            paths=paths, answer=stats["answer"], confidence=stats,
            tokens=tokens, calls=len(paths),
            cost_known=bool(completion_tokens),
            extra={"source": "candidates", "n": len(paths),
                   "has_reasoning": all(p.reasoning.strip() for p in paths)},
        )


def _normalise_answer(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().upper()
    return text[0] if text else None


class ScLive:
    """真机生成：提示词与解析都复用 SC 模块。"""

    kind = "live"

    def __init__(self, backend, examples_path: str = EXAMPLE_FILE):
        if backend is None:
            raise ValueError("live 模式需要配置后端")
        self.backend = backend
        examples = json.loads(layout.resolve(examples_path).read_text(encoding="utf-8"))["examples"]
        if len(examples) != 8:
            raise ValueError("示例文件应包含 4 组问答（8 行）")
        self.examples = examples

    def _prompt(self, question: Question, context: list | None) -> str:
        _ensure_import_path()
        from self_consistency.generate import make_prompt

        options = sorted((question.options or {}).items())
        if len(options) == 5:
            item = {
                "question": question.text,
                "options": [f"{key}) {value}" for key, value in options],
            }
            prompt = make_prompt(self.examples, item)
        else:
            # 原论文的目标题固定为 A-E 五项；交互输入允许 2-5 项，使用同一 4-shot 格式。
            pairs = ["\n".join(self.examples[j:j + 2])
                     for j in range(0, len(self.examples), 2)]
            choices = " ".join(
                f"({key.lower()}) {value}" for key, value in options
            )
            target = f"Q: {question.text.strip()} Answer Choices: {choices}\nA:"
            prompt = "\n\n".join([*pairs, target])
        before_answer, separator, after_answer = prompt.rpartition("\nA:")
        if separator:
            prompt = (f"{before_answer}\n\n{_FINAL_INSTRUCTION}\nA:"
                      f"{after_answer}")
        if context:
            # 第 4 个模块（检索增强）在这里注入外部知识；空列表即原始 4-shot 提示
            block = "\n".join(f"[{i + 1}] {p.text if hasattr(p, 'text') else p}"
                              for i, p in enumerate(context))
            prompt = f"Reference notes:\n{block}\n\n{prompt}"
        return prompt

    def run(self, question: Question, params: dict[str, Any]) -> StageOutcome:
        prompt = self._prompt(question, params.get("context"))
        parser = _parser(prompt) if len(question.options or {}) == 5 else None
        n = int(params.get("n", 10))
        paths: list[Path] = []
        tokens = {"prompt": 0, "completion": 0, "total": 0}
        errors: list[str] = []
        for index in range(n):
            seed = params.get("seed")
            seed = None if seed is None else int(seed) + index
            reply = self.backend.chat(
                [{"role": "user", "content": prompt}],
                temperature=float(params.get("temperature", SAMPLED["temperature"])),
                top_p=float(params.get("top_p", SAMPLED["top_p"])),
                max_tokens=int(params.get("max_tokens", SAMPLED["max_tokens"])),
                seed=seed, stop=["\nQ:"], enable_thinking=False,
            )
            usage = reply.get("usage") or {}
            for key, source in (("prompt", "prompt_tokens"), ("completion", "completion_tokens"),
                                ("total", "total_tokens")):
                tokens[key] += int(usage.get(source) or 0)
            decision = (parser.parse(reply["text"], reply.get("finish_reason", "stop"))
                        if parser is not None else
                        _live_choice(reply["text"], question.options or {},
                                     reply.get("finish_reason", "stop")))
            if parser is not None and decision.answer is None:
                decision = _live_choice(reply["text"], question.options or {},
                                        reply.get("finish_reason", "stop"))
            if decision.answer is None:
                errors.append(f"sample {index}: {decision.reason}")
            paths.append(Path(
                path_id=f"sc_{index:02d}", reasoning=reply["text"], answer=decision.answer,
                prompt_id=PROMPT_ID, stage="self_consistency",
                meta={"tokens": usage.get("completion_tokens"),
                      "finish_reason": reply.get("finish_reason")},
            ))
        stats = vote(paths)
        return StageOutcome(
            stage="self_consistency", kind="reasoner", ok=True, status="ok",
            paths=paths, answer=stats["answer"], confidence=stats,
            tokens=tokens, calls=n, errors=errors,
            extra={"source": "live", "n": n},
        )


class SelfConsistencyPlugin:
    """对 Runner 暴露的统一入口。"""

    name = "self_consistency"
    kind = "reasoner"

    def __init__(self, cfg: dict, ctx):
        self.cfg = cfg
        self.ctx = ctx
        source = cfg.get("source") or {}
        kind = source.get("kind", "archive")
        if kind == "archive":
            self.impl = ScArchive(source.get("path") or layout.SC_ARCHIVE)
        elif kind == "candidates":
            self.impl = ScCandidates(source.get("path"),
                                     split=str(source.get("split", "test")))
        elif kind == "live":
            self.impl = ScLive(ctx.backend, source.get("examples") or EXAMPLE_FILE)
        else:
            raise ValueError(f"未知 source.kind：{kind}")

    def run(self, question: Question, params: dict[str, Any], ctx) -> StageOutcome:
        outcome = self.impl.run(question, params)
        outcome.stage = params.get("stage_id", "self_consistency")
        return outcome
