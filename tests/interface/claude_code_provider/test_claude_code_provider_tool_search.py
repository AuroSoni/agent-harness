"""Interface spec: deferred tools on the Claude Code transport (``ClaudeCodeProvider``).

The provider reads the same ``ToolSchema.defer_loading`` as the API transport and defers through Claude Code's own
tool search.

- A process with no deferred tool runs as before: ``ENABLE_TOOL_SEARCH=false``, no ``ToolSearch``, and no tool
  listed with the always-load hint.
- A process with a deferred tool gets ``ENABLE_TOOL_SEARCH=true``, ``ToolSearch`` among its tools and allowed by its
  permission policy, and every tool that is not deferred listed with ``_meta["anthropic/alwaysLoad"]``. A deferred
  tool is listed without it. (Claude Code then defers its own web tools too; the always-load hint reaches MCP tools
  only.)
- A ``ToolSearch`` call is one Claude Code answers itself: it folds into the step as a server-tool call and result,
  never reaches the turn loop, and its result names each tool it found by the library's name for it.
- Deferring or loading a tool changes what the process was started with, so the next step starts a new process.
"""

from __future__ import annotations

import asyncio

import mcp.types as mcp_types
from claude_agent_sdk import PermissionResultAllow, PermissionResultDeny

from agent_base.core.messages import Message
from agent_base.core.types import ServerToolResultContent, ServerToolUseContent, ToolResultContent, ToolUseContent
from agent_base.providers.anthropic import AnthropicLLMConfig
from agent_base.providers.claude_code import ALWAYS_LOAD_META, CC_TOOL_SEARCH

from ._fakes import MODEL, SCHEMAS, Harness, Sink, call, text, tool_search, wait_until


def _deferring(*names: str) -> list:
    """The spec's tools with ``names`` deferred."""
    import copy

    out = []
    for s in SCHEMAS:
        s = copy.copy(s)
        s.defer_loading = s.name in names
        out.append(s)
    return out


async def _step(provider, history, schemas):
    return await asyncio.wait_for(provider.generate_stream(
        system_prompt="Be terse.", messages=history, tool_schemas=schemas,
        llm_config=AnthropicLLMConfig(max_tokens=8000), model=MODEL, sink=Sink(), agent_uuid="agent-1"), 5)


async def _meta(proc) -> dict:
    server = next(iter(proc.opts.mcp_servers.values()))["instance"]
    listed = await server.request_handlers[mcp_types.ListToolsRequest](mcp_types.ListToolsRequest(method="tools/list"))
    return {t.name: (t.meta or {}) for t in listed.root.tools}


async def test_nothing_deferred_runs_as_before(tmp_path):
    h = Harness(tmp_path, [[text("Done.")]])
    await _step(h.provider, [Message.user("Go.")], SCHEMAS)
    opts = h.last.opts
    assert opts.env["ENABLE_TOOL_SEARCH"] == "false"
    assert CC_TOOL_SEARCH not in (opts.tools or []) and CC_TOOL_SEARCH not in opts.allowed_tools
    assert all(ALWAYS_LOAD_META not in m for m in (await _meta(h.last)).values())
    assert isinstance(await opts.can_use_tool(CC_TOOL_SEARCH, {}, None), PermissionResultDeny)


async def test_a_deferred_tool_turns_the_search_on_and_keeps_the_rest_loaded(tmp_path):
    h = Harness(tmp_path, [[text("Done.")]])
    await _step(h.provider, [Message.user("Go.")], _deferring("multiply"))
    opts = h.last.opts
    assert opts.env["ENABLE_TOOL_SEARCH"] == "true"
    assert CC_TOOL_SEARCH in opts.tools and CC_TOOL_SEARCH in opts.allowed_tools
    assert isinstance(await opts.can_use_tool(CC_TOOL_SEARCH, {}, None), PermissionResultAllow)
    meta = await _meta(h.last)
    assert meta["add"].get(ALWAYS_LOAD_META) is True
    assert ALWAYS_LOAD_META not in meta["multiply"]
    assert meta["multiply"].get("anthropic/maxResultSizeChars")  # the SDK's own hint is kept


async def test_a_search_folds_into_the_step_and_names_what_it_found(tmp_path):
    h = Harness(tmp_path, [[tool_search(["multiply"], query="select:multiply"), call("multiply", a=2, b=3)],
                           [text("6.")]])
    history = [Message.user("2 * 3?")]
    turn = await _step(h.provider, history, _deferring("multiply"))

    blocks = turn.message.content
    use = next(b for b in blocks if isinstance(b, ServerToolUseContent))
    result = next(b for b in blocks if isinstance(b, ServerToolResultContent))
    assert use.tool_name == CC_TOOL_SEARCH and use.tool_input == {"query": "select:multiply"}
    assert result.tool_result == "Found tool: multiply" and not result.is_error
    # Only the library's own call is the turn loop's to run.
    assert [b.tool_name for b in blocks if isinstance(b, ToolUseContent)] == ["multiply"]

    await wait_until(lambda: h.last.tool_calls)
    history += [turn.message, Message.user([ToolResultContent(tool_name="multiply", tool_id=b.tool_id,
                                                              tool_result="6")
                                            for b in blocks if isinstance(b, ToolUseContent)])]
    final = await _step(h.provider, history, _deferring("multiply"))
    assert final.message.content[-1].text == "6."
    assert h.provider.processes_started == 1


async def test_deferring_a_tool_starts_a_new_process(tmp_path):
    h = Harness(tmp_path, [[call("add", a=1, b=2)], [text("3.")]], [[text("Still 3.")]])
    history = [Message.user("1 + 2?")]
    turn = await _step(h.provider, history, SCHEMAS)
    await wait_until(lambda: h.last.tool_calls)
    history += [turn.message, Message.user([ToolResultContent(tool_name="add", tool_id=b.tool_id, tool_result="3")
                                            for b in turn.message.content if isinstance(b, ToolUseContent)])]
    await _step(h.provider, history, _deferring("multiply"))
    assert h.provider.processes_started == 2
    assert h.made[0].opts.env["ENABLE_TOOL_SEARCH"] == "false"
    assert h.made[1].opts.env["ENABLE_TOOL_SEARCH"] == "true"
