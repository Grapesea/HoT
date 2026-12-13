"""轨迹与清单：一次运行留下可复现的证据。"""
from __future__ import annotations

import json
import platform
from datetime import datetime
from pathlib import Path
from typing import Any

from . import layout
from .policy import Policy


def build_manifest(policy: Policy, ctx) -> dict[str, Any]:
    dataset_path = policy.dataset.get("path")
    return {
        "policy": policy.to_dict(),
        "policy_sha256": layout.sha256_file(policy.path) if policy.path else None,
        "dataset": dataset_path,
        "dataset_sha256": layout.sha256_file(dataset_path) if dataset_path else None,
        "git_commit": layout.git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "mock_components": list(getattr(ctx, "mock_components", [])),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


class TraceWriter:
    def __init__(self, out_dir: Path, manifest: dict[str, Any]):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.traces = self.out_dir / "traces.jsonl"
        self.summary = self.out_dir / "summary.json"
        self.manifest_path = self.out_dir / "manifest.json"
        self.manifest = manifest
        self._write_manifest()

    def _write_manifest(self) -> None:
        if self.manifest_path.exists():
            existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            a = {k: v for k, v in existing.items() if k != "created_at"}
            b = {k: v for k, v in self.manifest.items() if k != "created_at"}
            if a != b:
                raise ValueError(f"{self.out_dir} 已有不同的实验配置，请换一个输出目录")
            return
        self.manifest_path.write_text(
            json.dumps(self.manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def load_done(self) -> set[str]:
        return {record["id"] for record in self.load_records()}

    def load_records(self) -> list[dict[str, Any]]:
        if not self.traces.exists():
            return []
        return [json.loads(line) for line in
                self.traces.read_text(encoding="utf-8").splitlines() if line.strip()]

    def append(self, record: dict[str, Any]) -> None:
        with self.traces.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    def finish(self, summary: dict[str, Any]) -> None:
        payload = dict(summary)
        payload["policy"] = self.manifest["policy"]["name"]
        payload["manifest"] = self.manifest
        self.summary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
