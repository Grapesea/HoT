"""外部模块适配：让第 4 个模块（检索增强 / IRCoT）不改 harness 代码就能接入。

配置示例：

```json
"ircot": {
  "kind": "external",
  "path": "ircot",                    // 加入 sys.path 的目录（相对仓库根）
  "module": "ircot.plugin",           // 模块名
  "class": "IrcotReasoner",           // 类名
  "config": {"max_steps": 3, "k": 4}  // 透传给插件构造函数的配置
}
```

被加载的类需要满足与其他插件一样的契约：

- ``__init__(config: dict, ctx)``
- ``run(question, params, ctx) -> StageOutcome``

这样组员交付什么形状的实现（一次性检索、还是 IRCoT 那种多轮循环），
只要包一层 ``run()``，policy / runner / eval 都不用改。
"""
from __future__ import annotations

import importlib
import sys
from typing import Any

from .. import layout


def load_external(use: str, cfg: dict, ctx) -> Any:
    module_name = cfg.get("module")
    class_name = cfg.get("class")
    if not module_name or not class_name:
        raise ValueError(f"sources.{use} 使用 external 时必须给 module 与 class")

    path = cfg.get("path")
    if path:
        resolved = str(layout.resolve(path))
        if resolved not in sys.path:
            sys.path.insert(0, resolved)

    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            f"无法导入外部插件模块 {module_name!r}（sys.path 是否包含 {path!r}？）") from exc

    plugin_class = getattr(module, class_name, None)
    if plugin_class is None:
        raise AttributeError(f"模块 {module_name!r} 里没有类 {class_name!r}")

    plugin = plugin_class(dict(cfg.get("config") or {}), ctx)
    if not hasattr(plugin, "run"):
        raise TypeError(f"{class_name} 缺少 run(question, params, ctx) 方法")
    return plugin
