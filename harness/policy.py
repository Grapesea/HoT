"""策略：把「什么情况走哪条路」写成配置，代码只负责解释。

一个 policy 由四部分组成：

- ``steps``：阶段顺序，``when`` 指向一个门控；
- ``gates``：门控条件，全部是「指标 + 阈值」的声明式比较；
- ``budget``：每题 token / 调用上限；
- ``fallback``：最终没有答案时的兜底方式。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import layout

_OPERATORS = ("_lt", "_lte", "_gt", "_gte", "_is", "_in")


@dataclass
class Step:
    id: str
    use: str
    when: str | None = None
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class Policy:
    name: str
    steps: list[Step]
    gates: dict[str, dict[str, Any]] = field(default_factory=dict)
    budget: dict[str, int] = field(default_factory=dict)
    fallback: str = "last_non_null"
    sources: dict[str, dict[str, Any]] = field(default_factory=dict)
    dataset: dict[str, Any] = field(default_factory=dict)
    backend: dict[str, Any] | None = None
    description: str = ""
    path: Path | None = None

    @classmethod
    def load(cls, path: str | Path) -> "Policy":
        file = layout.resolve(path)
        raw = json.loads(file.read_text(encoding="utf-8"))
        steps = [
            Step(id=item["id"], use=item["use"], when=item.get("when"),
                 params=dict(item.get("params") or {}))
            for item in raw.get("steps") or []
        ]
        if not steps:
            raise ValueError(f"{file} 里没有 steps")
        policy = cls(
            name=raw.get("name") or file.stem,
            steps=steps,
            gates=dict(raw.get("gates") or {}),
            budget=dict(raw.get("budget") or {}),
            fallback=raw.get("fallback", "last_non_null"),
            sources=dict(raw.get("sources") or {}),
            dataset=dict(raw.get("dataset") or {}),
            backend=raw.get("backend"),
            description=raw.get("description", ""),
            path=file,
        )
        policy.validate()
        return policy

    def validate(self) -> None:
        for step in self.steps:
            if step.when and step.when not in self.gates:
                raise KeyError(f"阶段 {step.id} 引用了未定义的门控 {step.when!r}")
            if step.use not in self.sources:
                raise KeyError(f"阶段 {step.id} 使用了未配置的插件 {step.use!r}")
        for name, spec in self.gates.items():
            _check_spec(name, spec)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "steps": [{"id": s.id, "use": s.use, "when": s.when, "params": s.params}
                      for s in self.steps],
            "gates": self.gates,
            "budget": self.budget,
            "fallback": self.fallback,
            "sources": self.sources,
            "dataset": self.dataset,
            "backend": self.backend,
        }


def _check_spec(name: str, spec: dict[str, Any]) -> None:
    if not isinstance(spec, dict):
        raise TypeError(f"门控 {name} 必须是对象")
    for key in spec:
        if not any(key.endswith(op) for op in _OPERATORS):
            raise ValueError(f"门控 {name} 的条件 {key!r} 缺少比较后缀 {_OPERATORS}")


def gate_ok(spec: dict[str, Any] | None, metrics: dict[str, Any]) -> bool:
    """评估门控。任一指标缺失即视为不成立（保守：不乱升级、不提前收敛）。"""
    if spec is None:
        return True
    for key, expected in spec.items():
        operator = next((op for op in _OPERATORS if key.endswith(op)), None)
        if operator is None:
            raise ValueError(f"未知比较符：{key}")
        metric = key[: -len(operator)]
        if metric not in metrics:
            return False
        actual = metrics[metric]
        if operator == "_lt" and not actual < expected:
            return False
        if operator == "_lte" and not actual <= expected:
            return False
        if operator == "_gt" and not actual > expected:
            return False
        if operator == "_gte" and not actual >= expected:
            return False
        if operator == "_is" and actual != expected:
            return False
        if operator == "_in" and actual not in expected:
            return False
    return True
