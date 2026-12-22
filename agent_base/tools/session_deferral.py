"""What an agent session keeps of its tools' deferral, across runs, cold loads, forks and resets.

Kept in ``AgentConfig.extras[EXTRAS_KEY]``, so it travels with the stored config and every checkpoint:

- ``flags``: each tool's ``defer_loading`` as it was when the tool was first stamped in this session. A later stamp
  keeps it, whatever the host's settings say by then; only a tool new to the session takes its current flag. Under
  preserved thinking, turning ``defer_loading`` on or off counts as changing the tools, which voids the session's
  earlier thinking. It is also the record of every tool the session was given, so the servers it had and no longer
  has are read from it (:func:`gone_servers`), however and whenever they went.
- ``found``: the definition (``ToolSchema.stored()``) of each tool a search in the history found, as it was last
  stamped. Once a found tool is no longer registered (its server detached, or the host left it out), a request still
  sends it from this copy, unchanged and deferred: the API refuses a reference to a tool the request doesn't define,
  and a changed definition is a change of tools too. A call to it is refused: the registry no longer has it. Each is
  kept as JSON text: a store may keep ``extras`` and a checkpoint's config in ``jsonb``, which re-sorts an object's
  keys but leaves a string alone.

Every stamp goes through :func:`stamp_tool_schemas`, which reads the outgoing stamp before it is replaced, so a tool
about to drop out of the registry, or one a cold load no longer finds, keeps its copy. Every save goes through
:func:`save_found_tools`, so what the last run's searches found is saved with it.
"""
from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Iterable

from agent_base.core.types import ServerToolResultContent, ToolResultContent
from agent_base.tools.tool_types import ToolSchema

#: The key of this state in ``AgentConfig.extras``.
EXTRAS_KEY = "tool_deferral"


def referenced_tool_names(messages: Iterable[Any]) -> list[str]:
    """Every tool a search in ``messages`` found, in order, each once: the ``tool_reference`` entries of the API's
    ``tool_search_tool_result`` blocks, and those a client tool returned in a ``tool_result``."""
    names: dict[str, None] = {}
    for msg in messages:
        for block in getattr(msg, "content", None) or []:
            if isinstance(block, ServerToolResultContent) and block.tool_name == "tool_search_tool_result":
                result = block.tool_result
                refs = result.get("tool_references") if isinstance(result, dict) else None
            elif isinstance(block, ToolResultContent) and isinstance(block.tool_result, list):
                refs = block.tool_result
            else:
                continue
            for ref in refs or []:
                if not isinstance(ref, dict) and hasattr(ref, "to_dict"):
                    ref = ref.to_dict()
                if isinstance(ref, dict) and ref.get("type") == "tool_reference" and ref.get("tool_name"):
                    names[str(ref["tool_name"])] = None
    return list(names)


def mcp_server_of(tool_name: str) -> str | None:
    """The server key in an MCP tool's registered name (``mcp__<server key>__<tool>``); ``None`` for any other."""
    if not tool_name.startswith("mcp__"):
        return None
    key, _, tool = tool_name[len("mcp__"):].partition("__")
    return key if key and tool else None


def _state(config: Any) -> tuple[dict[str, bool], dict[str, dict[str, Any]]]:
    raw = (getattr(config, "extras", None) or {}).get(EXTRAS_KEY)
    raw = raw if isinstance(raw, dict) else {}
    flags = {str(k): bool(v) for k, v in (raw.get("flags") or {}).items()}
    # A definition saved before they were kept as text is an object.
    found = {str(k): json.loads(v) if isinstance(v, str) else dict(v)
             for k, v in (raw.get("found") or {}).items() if isinstance(v, (str, dict))}
    return flags, found


def _keep(config: Any, flags: dict[str, bool], found: dict[str, dict[str, Any]]) -> None:
    if flags or found or EXTRAS_KEY in (getattr(config, "extras", None) or {}):
        if config.extras is None:
            config.extras = {}
        config.extras[EXTRAS_KEY] = {"flags": flags, "found": {name: json.dumps(d) for name, d in found.items()}}


def _found_in(config: Any, found: dict[str, dict[str, Any]]) -> tuple[set[str], dict[str, dict[str, Any]]]:
    """The tools the history's searches found, and their definitions: the saved ones, brought up to date from the
    session's stamp. A saved one with the same content stays as it is: a stamp read back from a checkpoint may have
    its keys in another order."""
    referenced = set(referenced_tool_names(getattr(config, "context_messages", None) or []))
    found = {name: d for name, d in found.items() if name in referenced}
    for ts in getattr(config, "tool_schemas", None) or []:
        if ts.name in referenced and found.get(ts.name) != ts.stored():
            found[ts.name] = ts.stored()
    return referenced, found


def save_found_tools(config: Any) -> None:
    """Record the definition of every tool the history's searches have found by now, before ``config`` is stored:
    the stamp was made before the run's own searches."""
    flags, found = _state(config)
    _keep(config, flags, _found_in(config, found)[1])


def stamp_tool_schemas(config: Any, schemas: list[ToolSchema],
                       outgoing: list[ToolSchema] | None = None) -> list[ToolSchema]:
    """``schemas`` (the registry's, as of now) as this session sends them, recording what the session keeps.

    A tool the session has stamped before keeps the flag it had then; one stamped before flags were kept was loaded.
    Each tool the history's searches found has
    its definition saved, from the outgoing stamp and ``outgoing`` (the tools leaving the registry) first and then
    from ``schemas``, so a tool still registered keeps its latest definition and one about to go keeps the last it
    had. Copies of tools the history no longer refers to (after a compaction, say) are dropped. ``schemas`` itself
    is never changed.
    """
    flags, found = _state(config)
    referenced, found = _found_in(config, found)
    for ts in [*(outgoing or []), *schemas]:
        if ts.name in referenced:
            found[ts.name] = ts.stored()
    for ts in getattr(config, "tool_schemas", None) or []:
        flags.setdefault(ts.name, bool(ts.defer_loading))
    stamped: list[ToolSchema] = []
    for ts in schemas:
        kept = flags.get(ts.name)
        if kept is None:
            flags[ts.name] = bool(ts.defer_loading)
        elif kept != bool(ts.defer_loading):
            ts = replace(ts, defer_loading=kept)
        stamped.append(ts)
    _keep(config, flags, found)
    return stamped


def found_tool_schemas(config: Any) -> list[ToolSchema]:
    """The saved definitions of the found tools the session's current stamp no longer has, deferred, as a request
    sends them (the API transport adds them before each request; see ``AnthropicProvider``)."""
    _, found = _state(config)
    current = {ts.name for ts in getattr(config, "tool_schemas", None) or []}
    return [ToolSchema(**{**d, "defer_loading": True}) for name, d in found.items() if name not in current]


def gone_servers(config: Any) -> list[str]:
    """The MCP servers the session was given tools of and whose tools its current stamp no longer has, by key."""
    flags, _ = _state(config)
    current = {mcp_server_of(ts.name) for ts in getattr(config, "tool_schemas", None) or []}
    return sorted({key for key in map(mcp_server_of, flags) if key} - current)


def render_gone_servers(keys: list[str]) -> str:
    """What each run's message tells the model while ``keys`` are gone: the history still shows their tools, and a
    request may still define the found ones."""
    return (f"MCP servers this conversation had that are not connected now: {', '.join(keys)}. Their tools are "
            "unavailable, including any found or used earlier; do not claim access to them.")
