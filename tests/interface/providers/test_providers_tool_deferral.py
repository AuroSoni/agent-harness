"""Interface spec: deferred tools on the API transport (``AnthropicProvider``).

A tool whose ``ToolSchema.defer_loading`` is set stays out of the model's context until a search finds it.

- The wire form of a deferred tool carries ``defer_loading: true``; a loaded tool's has no such key, so a request
  with nothing deferred is byte-for-byte as before.
- While any tool is deferred the request carries a tool search: BM25 (``tool_search_tool_bm25_20251119``) unless the
  request's server tools already name one. With nothing deferred it carries none. The search tool itself is never
  deferred, so a request always has a loaded tool.
- A search's results stay in the history as the API returned them, and round-trip through the parser and the
  stored message form. Every tool a search in the history found must be defined in the request: one the request no
  longer carries (a connector detached since) is sent from the definition the session saved (``found_tools``),
  unchanged and deferred. Only one with no saved definition comes back as a stand-in whose description says it is
  gone. The history itself is never rewritten.
- A call to a detached server's tool is refused with a result that says its server is not connected.
- Compaction's summary call sends no tools: its copy of the history has each tool search as a text note.
- A stored agent config keeps its tool schemas without ``defer_loading``: a run re-stamps them from the registry.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest
from anthropic.types.beta import (BetaServerToolUseBlock, BetaToolReferenceBlock, BetaToolSearchToolResultBlock,
                                  BetaToolSearchToolSearchResultBlock)

from agent_base.core.messages import Message
from agent_base.core.types import ServerToolResultContent, ServerToolUseContent, TextContent
from agent_base.providers.anthropic import AnthropicLLMConfig
from agent_base.providers.anthropic.compaction import CompactionConfig, CompactionController
from agent_base.providers.anthropic.formatters import AnthropicMessageFormatter
from agent_base.providers.anthropic.provider import (GONE_TOOL_DESCRIPTION, TOOL_SEARCH_TOOL, AnthropicProvider)
from agent_base.tools.tool_types import ToolSchema

LOADED = ToolSchema(name="read_file", description="Read a file.", input_schema={"type": "object"})
MAIL = ToolSchema(name="mcp__mail__search", description="Search mail.", input_schema={"type": "object"},
                  defer_loading=True)
SEND = ToolSchema(name="mcp__mail__send", description="Send a draft.", input_schema={"type": "object"},
                  defer_loading=True)


def _provider() -> AnthropicProvider:
    return AnthropicProvider(client=object())  # request building never touches the client


def _request(schemas: list[ToolSchema], messages: list[Message] | None = None,
             llm_config: AnthropicLLMConfig | None = None, found: list[ToolSchema] | None = None) -> dict:
    provider = _provider()
    msgs = messages or [Message.user("hi")]
    wire = [{"role": m.role.value, "content": provider.formatter.format_blocks_to_wire(m.content)} for m in msgs]
    return provider._build_request_params(wire_messages=wire, system_prompt=None, model="claude-opus-5-5",
                                          llm_config=llm_config or AnthropicLLMConfig(),
                                          tool_schemas=provider.formatter.format_tool_schemas(schemas),
                                          found_tools=provider.formatter.format_tool_schemas(found or []))


def _searched(found: list[str], query: str = "mail") -> Message:
    """An assistant turn whose search found ``found``, as the parser stores it."""
    raw = [
        BetaServerToolUseBlock(type="server_tool_use", id="srvtoolu_1", name="tool_search_tool_bm25",
                               input={"query": query}),
        BetaToolSearchToolResultBlock(
            type="tool_search_tool_result", tool_use_id="srvtoolu_1",
            content=BetaToolSearchToolSearchResultBlock(
                type="tool_search_tool_search_result",
                tool_references=[BetaToolReferenceBlock(type="tool_reference", tool_name=n) for n in found])),
    ]
    return Message.assistant(AnthropicMessageFormatter().parse_wire_to_blocks(raw))


def _names(params: dict) -> list[str]:
    return [t.get("name") for t in params.get("tools", [])]


def test_a_deferred_tool_says_so_on_the_wire_and_a_loaded_one_is_as_before():
    wire = AnthropicMessageFormatter().format_tool_schemas([LOADED, MAIL])
    assert wire[0] == {"name": "read_file", "description": "Read a file.", "input_schema": {"type": "object"}}
    assert wire[1]["defer_loading"] is True


def test_nothing_deferred_means_no_tool_search():
    params = _request([LOADED])
    assert _names(params) == ["read_file"]
    assert all("defer_loading" not in t for t in params["tools"])


def test_a_deferred_tool_brings_the_bm25_tool_search_which_is_never_deferred():
    params = _request([LOADED, MAIL])
    search = [t for t in params["tools"] if str(t.get("type", "")).startswith("tool_search_tool")]
    assert search == [TOOL_SEARCH_TOOL]
    assert "defer_loading" not in search[0]


def test_every_tool_deferred_still_leaves_the_search_loaded():
    params = _request([MAIL, SEND])
    loaded = [t for t in params["tools"] if not t.get("defer_loading")]
    assert loaded == [TOOL_SEARCH_TOOL]


def test_a_tool_search_the_server_tools_name_is_kept_and_none_added():
    regex = {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}
    params = _request([MAIL], llm_config=AnthropicLLMConfig(server_tools=[regex]))
    assert [t for t in params["tools"] if str(t.get("type", "")).startswith("tool_search_tool")] == [regex]


def test_a_search_result_round_trips_through_the_stored_message_form():
    msg = _searched(["mcp__mail__search"])
    again = Message.from_dict(msg.to_dict())
    wire = AnthropicMessageFormatter().format_blocks_to_wire(again.content)
    assert wire[0] == {"type": "server_tool_use", "id": "srvtoolu_1", "name": "tool_search_tool_bm25",
                       "input": {"query": "mail"}}
    assert wire[1]["type"] == "tool_search_tool_result"
    assert wire[1]["content"]["tool_references"] == [{"type": "tool_reference", "tool_name": "mcp__mail__search"}]


@pytest.mark.parametrize("tools", [[LOADED, MAIL], [LOADED, replace(MAIL, defer_loading=False)]],
                         ids=["a tool deferred", "none deferred any more"])
def test_a_search_that_found_the_search_tool_itself_sends_it_once(tools):
    # As the API answered on 22 Dec 2026: its search listed itself among the tools it found.
    history = [Message.user("find mail"), _searched([MAIL.name, "tool_search_tool_bm25"]), Message.user("go")]
    sent = _request(tools, history)["tools"]
    assert [t for t in sent if t["name"] == "tool_search_tool_bm25"] == [TOOL_SEARCH_TOOL]
    assert len({t["name"] for t in sent}) == len(sent)


def test_a_found_tool_still_sent_is_not_duplicated():
    params = _request([LOADED, MAIL], [Message.user("find mail"), _searched(["mcp__mail__search"]),
                                       Message.user("thanks")])
    assert _names(params).count("mcp__mail__search") == 1


def test_a_found_tool_no_longer_sent_goes_from_its_saved_definition_unchanged_and_deferred():
    # The mail connector was detached after the search: its tools are gone from the registry, and the session
    # saved their definitions when the search found them.
    history = [Message.user("find mail"), _searched(["mcp__mail__search", "mcp__mail__send"]),
               Message.user("and now?")]
    before = {t["name"]: t for t in AnthropicMessageFormatter().format_tool_schemas([MAIL, SEND])}
    params = _request([LOADED], history, found=[MAIL, SEND])
    sent = {t["name"]: t for t in params["tools"] if t.get("name", "").startswith("mcp__mail__")}
    assert sent == before                                   # byte for byte as sent while connected
    assert all(t["defer_loading"] is True for t in sent.values())
    assert not any(t.get("description") == GONE_TOOL_DESCRIPTION for t in params["tools"])
    # They are deferred, so the request carries a search too, and the history is sent as it was.
    assert TOOL_SEARCH_TOOL in params["tools"]
    assert params["messages"][1]["content"][1]["content"]["tool_references"][0]["tool_name"] == "mcp__mail__search"


def test_a_saved_definition_is_sent_deferred_even_if_it_was_saved_loaded():
    loaded_once = ToolSchema(name="mcp__mail__search", description="Search mail.", input_schema={"type": "object"})
    params = _request([LOADED], [Message.user("find"), _searched(["mcp__mail__search"]), Message.user("again")],
                      found=[loaded_once])
    assert [t for t in params["tools"] if t.get("name") == "mcp__mail__search"][0]["defer_loading"] is True


def test_a_saved_definition_the_history_never_found_is_not_sent():
    params = _request([LOADED], found=[MAIL])
    assert "mcp__mail__search" not in _names(params)


def test_a_found_tool_with_no_saved_definition_comes_back_as_a_deferred_stand_in():
    # A search older than saved definitions: the session kept no copy.
    history = [Message.user("find mail"), _searched(["mcp__mail__search"]), Message.user("and now?")]
    params = _request([LOADED], history)
    stand_ins = [t for t in params["tools"] if t.get("description") == GONE_TOOL_DESCRIPTION]
    assert [t["name"] for t in stand_ins] == ["mcp__mail__search"]
    assert stand_ins[0]["defer_loading"] is True


def test_a_call_to_a_detached_servers_tool_says_its_server_is_not_connected():
    from agent_base.tools.registry import ToolRegistry

    envelope = asyncio.run(ToolRegistry().execute("mcp__mail__search", "toolu_1", {}))
    assert envelope.is_error
    assert "MCP server 'mail' is not connected" in envelope.error_message
    other = asyncio.run(ToolRegistry().execute("read_file", "toolu_2", {}))
    assert other.error_message == "Unknown tool 'read_file'"


def test_a_reference_a_client_tool_returned_counts_too():
    wire = [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1",
                                          "content": [{"type": "tool_reference", "tool_name": "find_me"}]}]}]
    provider = _provider()
    params = provider._build_request_params(wire_messages=wire, system_prompt=None, model="claude-opus-5-5",
                                            llm_config=AnthropicLLMConfig(), tool_schemas=[])
    assert "find_me" in _names(params)


def test_the_summary_call_reads_each_tool_search_as_a_note():
    controller = CompactionController(config=CompactionConfig(), provider=_provider(), token_estimator=None)
    prepared = controller.prepare_summary_messages([Message.user("find mail"),
                                                    _searched(["mcp__mail__search"], query="unread mail")])
    blocks = prepared[1].content
    assert not any(isinstance(b, (ServerToolUseContent, ServerToolResultContent)) for b in blocks)
    assert [b.text for b in blocks if isinstance(b, TextContent)] == [
        "[Searched for tools: unread mail]", "[Tools found: mcp__mail__search]"]


def test_a_stored_config_keeps_its_schemas_without_the_flag():
    assert MAIL.stored() == {"name": "mcp__mail__search", "description": "Search mail.",
                             "input_schema": {"type": "object"}}
    assert ToolSchema(**MAIL.stored()).defer_loading is False
