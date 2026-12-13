"""测试辅助：把临时目录放在工作区内（系统 TEMP 在沙箱里清理会失败）。"""
from __future__ import annotations

import contextlib
import shutil
import uuid
from pathlib import Path

from harness import layout


@contextlib.contextmanager
def run_tmp():
    root = layout.ROOT / "harness" / "runs" / "_tests"
    root.mkdir(parents=True, exist_ok=True)
    path = root / uuid.uuid4().hex[:8]
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
