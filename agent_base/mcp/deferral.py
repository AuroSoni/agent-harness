"""Which MCP tools wait for the model's tool search: the host's deferral settings.

The host keeps its own settings (Nova keeps them in a table an operator changes with a script) and hands them to the
library on each server's spec (``McpServerSpec.deferral``). The library turns them into each compiled tool's
``ToolSchema.defer_loading``, which both model transports read. A setting is made at one of four levels, and the
narrowest level that has one wins, in either direction:

1. one tool of one server, by the server's key and the server's own name for the tool (as ``include_tools``,
   ``exclude_tools`` and a host's pins name it);
2. one server, by its key;
3. a provider: the group the server's spec names (``McpServerSpec.provider``), such as every Google server;
4. all MCP servers.

With no setting at any level a tool is loaded. The library defers nothing by itself and assumes nothing about which
servers a host connects. SDK-free, like ``spec``: importable without the ``mcp`` extra.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping

#: The level that decided a tool's flag; ``default`` when no setting applied and the tool stays loaded.
DeferralLevel = Literal["tool", "server", "provider", "all", "default"]


@dataclass(frozen=True)
class ToolDeferral:
    """A host's deferral settings. ``True`` defers (the tool waits for a search), ``False`` loads; a level with no
    entry leaves the decision to the next, wider one."""

    all_servers: bool | None = None
    providers: Mapping[str, bool] = field(default_factory=dict)
    servers: Mapping[str, bool] = field(default_factory=dict)
    #: ``(server_key, the server's own tool name)`` -> deferred
    tools: Mapping[tuple[str, str], bool] = field(default_factory=dict)

    def decide(self, server_key: str, tool_name: str, provider: str | None = None) -> tuple[bool, DeferralLevel]:
        """Whether ``tool_name`` of ``server_key`` is deferred, and which level said so."""
        key = (server_key, tool_name)
        if key in self.tools:
            return bool(self.tools[key]), "tool"
        if server_key in self.servers:
            return bool(self.servers[server_key]), "server"
        if provider is not None and provider in self.providers:
            return bool(self.providers[provider]), "provider"
        if self.all_servers is not None:
            return bool(self.all_servers), "all"
        return False, "default"

    def defers(self, server_key: str, tool_name: str, provider: str | None = None) -> bool:
        """Whether ``tool_name`` of ``server_key`` waits for a tool search."""
        return self.decide(server_key, tool_name, provider)[0]
