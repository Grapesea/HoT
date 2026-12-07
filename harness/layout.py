"""仓库路径与常用文件位置。所有配置里的相对路径都以仓库根目录为基准。"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

AQUA_TEST = "self-consistency/data/aqua-test-26b64ed.json"
AQUA_DEV = "self-consistency/data/aqua-dev-26b64ed.json"
SC_ARCHIVE = "self-consistency/runs/paper_aqua_test254_seed42/summary.json"
DEBATE_ARCHIVE = "Multi-Agent-Debate/runs/test_both"


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (ROOT / p).resolve()


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(resolve(path).read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or None if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None
