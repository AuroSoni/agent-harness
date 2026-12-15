"""Interface spec: the model is given the names Claude Code holds its tools under
(mental_model/subsystems/claude-code-provider.md › How a step works).

Claude Code lists the library's tools as ``mcp__<server>__<tool>``, while a host's system prompt and tool descriptions
name them bare (``set_cell_range``). A model that calls a tool by its bare name gets Claude Code's "No such tool
available" and spends a model call on its retry. So the process is given the tools by their full names: in the
host's prompt and in its tools' descriptions, a code span that is exactly a tool's name becomes its full name, and a
note before the prompt says the tools carry the server's prefix, with one of the tools as the example.

- The note comes first, then the host's prompt. Its example is a tool the host's prompt names (the first by name),
  else the first tool by name. It names the host's server.
- Only a code span that is exactly one of the process's tool names is rewritten. A name inside a longer span, part
  of a path, inside a fenced block, in a double-backtick span or in plain text is left as it is, and so is a span
  naming something that isn't one of the tools.
- A tool's description, and every ``description`` in its input schema, get the same rule. Property names don't.
- It depends only on the text, the server and the tool names: every process of a session, a cold load, and the
  tools in another order get the same bytes, and the steps of a run share one process.
- A process with no tools (compaction's summary) gets the host's prompt as it is.
- It stays with Claude Code: the direct client, after a fallback, gets the host's prompt and tools.
- A sub-agent on Claude Code is told its own tools' names.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest
from claude_agent_sdk import RateLimitEvent
from claude_agent_sdk.types import RateLimitInfo

from agent_base.common_tools import SubAgentSpec
from agent_base.core.messages import Message
from agent_base.providers.anthropic import AnthropicAgent, AnthropicLLMConfig

import mcp.types as mcp_types

from agent_base.tools import ToolRegistry, tool

from ._fakes import MODEL, SCHEMAS, Harness, Sink, add, call, multiply, text, wait_until

HOST = "You are terse. Use `multiply` for products."
HELD = "You are terse. Use `mcp__agent_base__multiply` for products."


def _note(example: str, server: str = "agent_base") -> str:
    prefix = f"mcp__{server}__"
    return (f"The tools these instructions describe are held by the MCP server `{server}`, so each one's name "
            f"starts with `{prefix}`. Where the instructions or a tool's result name one of them without that "
            f"prefix, such as `{example}`, call it by its full name, `{prefix}{example}`.")


def _given(prompt: str, example: str, server: str = "agent_base") -> str:
    """What the process is given for a host prompt: the note, then the prompt with its tools' spans in full."""
    return f"{_note(example, server)}\n\n{prompt}"


async def _step(provider, history, *, system_prompt=HOST, schemas=None):
    return await asyncio.wait_for(provider.generate_stream(
        system_prompt=system_prompt, messages=history, tool_schemas=SCHEMAS if schemas is None else schemas,
        llm_config=AnthropicLLMConfig(max_tokens=8000), model=MODEL, sink=Sink(), agent_uuid="agent-1"), 5)


async def test_the_note_comes_before_the_hosts_prompt(tmp_path):
    h = Harness(tmp_path, [[call("multiply", a=2, b=3)], [text("6.")]])
    history = [Message.user("2 * 3?")]
    turn = await _step(h.provider, history)
    await wait_until(lambda: h.last.tool_calls)
    history += [turn.message, Message.user(_result_of(turn, "6"))]
    await _step(h.provider, history)

    assert h.last.system_prompt == _given(HELD, "multiply")
    assert h.last.opts.allowed_tools == ["mcp__agent_base__add", "mcp__agent_base__multiply"]
    assert h.provider.processes_started == 1  # the run's two steps on one process


@pytest.mark.parametrize("prompt, example", [
    ("Use multiply for products.", "multiply"),
    ("Use add, then multiply.", "add"),  # the first by name of those the prompt names
    ("Answer briefly.", "add"),  # none named: the first by name
    ("Look up the address, then multiply.", "multiply"),  # "address" doesn't name add
])
async def test_the_example_is_a_tool_the_prompt_names(tmp_path, prompt, example):
    h = Harness(tmp_path, [[text("Done.")]])
    await _step(h.provider, [Message.user("Go.")], system_prompt=prompt)
    assert h.last.system_prompt == _given(prompt, example)


async def test_the_note_names_the_hosts_server(tmp_path):
    h = Harness(tmp_path, [[text("Done.")]], server_name="nova")
    await _step(h.provider, [Message.user("Go.")])
    assert h.last.system_prompt == _given(HOST.replace("`multiply`", "`mcp__nova__multiply`"), "multiply", "nova")
    assert h.last.opts.allowed_tools == ["mcp__nova__add", "mcp__nova__multiply"]


async def test_every_process_of_a_session_gets_the_same_bytes(tmp_path):
    """Claude Code caches the request's prefix, system prompt included. A run's process, the next run's (which
    resumes the transcript), and a cold load's, with the tools in another order, are all given the same prompt."""
    h = Harness(tmp_path, [[text("5.")]], [[text("6.")]], [[text("7.")]])
    history = [Message.user("2 + 3?")]
    history += [(await _step(h.provider, history)).message, Message.user("3 + 3?")]
    await h.provider.end_run()
    history += [(await _step(h.provider, history)).message, Message.user("3 + 4?")]
    await h.provider.end_run()
    cold = h.make_provider()
    await _step(cold, history, schemas=list(reversed(SCHEMAS)))

    first, second, third = h.made
    assert second.opts.resume == first.session_id and third.opts.resume == first.session_id
    assert first.system_prompt == second.system_prompt == third.system_prompt == _given(HELD, "multiply")
    assert await _described(first) == await _described(third)


async def test_a_process_with_no_tools_gets_the_hosts_prompt_as_it_is(tmp_path):
    h = Harness(tmp_path, [[text("Hello.")]], [[text("A summary.")]])
    await _step(h.provider, [Message.user("Hi.")], schemas=[])
    assert h.last.system_prompt == HOST
    await h.provider.end_run()

    # Compaction's summary call: a one-shot session, no system prompt, no tools.
    await asyncio.wait_for(h.provider.side_calls().generate(
        system_prompt=None, messages=[Message.user("Summarize.")], tool_schemas=[],
        llm_config=AnthropicLLMConfig(max_tokens=8000), model=MODEL, agent_uuid="agent-1"), 5)
    assert h.last.system_prompt == ""


async def test_the_direct_client_gets_the_hosts_prompt(tmp_path):
    h = Harness(tmp_path)
    h.provider.inner.generate_stream = AsyncMock(return_value="direct-turn")
    task = asyncio.create_task(_step(h.provider, [Message.user("Hi.")]))
    await wait_until(lambda: h.made and h.last.system_prompt)
    assert h.last.system_prompt == _given(HELD, "multiply")
    h.last.push(RateLimitEvent(rate_limit_info=RateLimitInfo(status="rejected", rate_limit_type="five_hour"),
                               uuid="r1", session_id="cc-x"))  # the plan's limit: the step runs direct
    assert await task == "direct-turn" and h.provider.fallen_back
    assert h.provider.inner.generate_stream.call_args.kwargs["system_prompt"] == HOST
    assert h.provider.inner.generate_stream.call_args.kwargs["tool_schemas"] == SCHEMAS


async def test_a_sub_agent_on_claude_code_is_told_its_own_tools(tmp_path):
    h = Harness(tmp_path,
                [[call("spawn_subagent", agent_name="helper", task="What is 6 * 7?")], [text("It is 42.")]],
                [[call("multiply", a=6, b=7)], [text("42.")]], fallback="off")
    helper = SubAgentSpec(name="helper", description="Multiplies.", system_prompt="Use multiply.", model=MODEL,
                          tools=[multiply])
    agent = AnthropicAgent(system_prompt="Ask the helper through spawn_subagent.", model=MODEL,
                           config=AnthropicLLMConfig(max_tokens=8000), tools=[add], subagents={"helper": helper},
                           provider_value=h.provider)
    result = await asyncio.wait_for(agent.run("Ask the helper."), 10)

    assert result.final_answer == "It is 42."
    parent, child = h.made
    assert parent.system_prompt == _given("Ask the helper through spawn_subagent.", "spawn_subagent")
    assert child.system_prompt == _given("Use multiply.", "multiply")
    assert {n.removeprefix("mcp__agent_base__") for n in child.opts.allowed_tools} == {"multiply"}


@pytest.mark.parametrize("prompt, given", [
    ("Use `multiply`.", "Use `mcp__agent_base__multiply`."),
    ("`add`, then `multiply`: `add` first.",
     "`mcp__agent_base__add`, then `mcp__agent_base__multiply`: `mcp__agent_base__add` first."),
    ("Call `multiply(2, 3)`.", "Call `multiply(2, 3)`."),  # a longer span: a call's form, not a name
    ("Saved under `tool_results/multiply/`.", "Saved under `tool_results/multiply/`."),  # a path
    ("Use multiply.", "Use multiply."),  # plain text: a tool may be named by a word
    ("Use ``multiply``.", "Use ``multiply``."),  # a double-backtick span
    ("Use `subtract`.", "Use `subtract`."),  # not one of the tools
    ("Use `mcp__agent_base__add`.", "Use `mcp__agent_base__add`."),  # already in full
    ("Run:\n```\n`multiply`\n```\nthen `add`.", "Run:\n```\n`multiply`\n```\nthen `mcp__agent_base__add`."),
    ("~~~~\n`add`\n~~~\n`add`\n~~~~\n`add`", "~~~~\n`add`\n~~~\n`add`\n~~~~\n`mcp__agent_base__add`"),
])
async def test_only_a_span_that_is_exactly_a_tools_name_is_given_in_full(tmp_path, prompt, given):
    h = Harness(tmp_path, [[text("Done.")]])
    await _step(h.provider, [Message.user("Go.")], system_prompt=prompt)
    assert h.last.system_prompt.endswith(f"\n\n{given}")


@tool
def total(values: list[int], scale: int = 1) -> str:
    """Sum the values. For a product use `multiply`; see multiply in plain words, or `multiply(a, b)`.

    Args:
        values: The numbers. For a product, call `multiply` instead.
        scale: Multiplies the sum; `add` takes two numbers only.
    """
    return str(sum(values) * scale)


async def test_the_tools_descriptions_name_the_tools_in_full(tmp_path):
    registry = ToolRegistry()
    registry.register_tools([add, multiply, total])
    schemas = registry.get_schemas()
    h = Harness(tmp_path, [[text("Done.")]])
    await _step(h.provider, [Message.user("Go.")], schemas=schemas)

    listed = {t.name: t for t in await _listed(h.last)}
    assert listed["total"].description.startswith(
        "Sum the values. For a product use `mcp__agent_base__multiply`; see multiply in plain words, or "
        "`multiply(a, b)`.")
    props = listed["total"].inputSchema["properties"]
    assert set(props) == {"values", "scale"}  # property names kept
    assert props["values"]["description"] == "The numbers. For a product, call `mcp__agent_base__multiply` instead."
    assert props["scale"]["description"] == "Multiplies the sum; `mcp__agent_base__add` takes two numbers only."
    # The host's schemas themselves are not changed.
    host_total = next(s for s in schemas if s.name == "total")
    assert "`multiply`" in host_total.description
    assert host_total.input_schema["properties"]["values"]["description"].endswith("call `multiply` instead.")


async def _listed(proc) -> list:
    server = next(iter(proc.opts.mcp_servers.values()))["instance"]
    listed = await server.request_handlers[mcp_types.ListToolsRequest](mcp_types.ListToolsRequest(method="tools/list"))
    return listed.root.tools


async def _described(proc) -> list:
    return sorted((t.name, t.description, t.inputSchema) for t in await _listed(proc))


def _result_of(turn, value: str) -> list:
    from agent_base.core.types import ToolResultContent, ToolUseContent

    return [ToolResultContent(tool_name=b.tool_name, tool_id=b.tool_id, tool_result=value)
            for b in turn.message.content if isinstance(b, ToolUseContent)]
