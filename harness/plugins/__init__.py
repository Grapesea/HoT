"""插件注册表。Runner 只认识 ``step.use``，具体的类在这里决定。"""
from __future__ import annotations

from .debate import DebatePlugin
from .agent import AgentPlugin
from .ircot import IrcotPlugin
from .retrieval import NullRetriever
from .self_consistency import SelfConsistencyPlugin
from .verifier import VerifierPlugin
from .vote import VotePlugin

REGISTRY = {
    "agent": AgentPlugin,
    "self_consistency": SelfConsistencyPlugin,
    "debate": DebatePlugin,
    "verifier": VerifierPlugin,
    "retrieval": NullRetriever,
    "ircot": IrcotPlugin,
    "vote": VotePlugin,
}


def build(use: str, cfg: dict, ctx):
    if cfg.get("kind") == "external":
        from .external import load_external

        return load_external(use, cfg, ctx)
    if use not in REGISTRY:
        raise KeyError(f"未知插件 {use!r}，可用：{sorted(REGISTRY)}")
    return REGISTRY[use](cfg, ctx)


__all__ = ["REGISTRY", "build", "AgentPlugin", "SelfConsistencyPlugin", "DebatePlugin",
           "VerifierPlugin", "NullRetriever", "IrcotPlugin", "VotePlugin"]
